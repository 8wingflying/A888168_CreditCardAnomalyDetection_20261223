"""
Credit Card Fraud / Anomaly Detection — 30 Models Benchmark Web App (Gradio)
===========================================================================
Run:
    python app.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import gradio as gr

BASE_DIR = Path(__file__).resolve().parent
CSV_RESULTS = BASE_DIR / "results_30models.csv"
DATA_CSV = BASE_DIR / "creditcard.csv"
CHARTS_DIR = BASE_DIR / "charts"
MODELS_30_DIR = BASE_DIR / "models_30"
REPORT_MD = BASE_DIR / "AnomalyDetection_Report.md"
PPTX_FILE = BASE_DIR / "AnomalyDetection_30Models.pptx"

# Load benchmark results
RESULTS_DF = pd.read_csv(CSV_RESULTS)
RESULTS_DF["PR_AUC_Rank"] = RESULTS_DF["PR_AUC"].rank(ascending=False, method="min").astype(int)

SAMPLING_OPTIONS = ["Original", "SMOTE", "ADASYN"]
ALGO_OPTIONS = list(dict.fromkeys(RESULTS_DF["Algorithm"].tolist()))
METRIC_OPTIONS = ["PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "MCC", "Accuracy", "Train_Time_Sec"]

CHART_ITEMS = {
    "1. 30 個模型 PR-AUC 分組比較": (
        CHARTS_DIR / "01_pr_auc_comparison.png",
        "樹模型集成（CatBoost / ExtraTrees / RandomForest / XGBoost）全面領先；LightGBM 在 SMOTE 下由 0.174 躍升至 0.773（+0.599）。",
    ),
    "2. 30 個模型全指標熱力圖": (
        CHARTS_DIR / "02_metrics_heatmap.png",
        "依 PR-AUC 排序檢視 6 大指標：Original 模型在 F1 / Precision / MCC 表現最深最穩，線性模型過採樣則落入高召回低精準區。",
    ),
    "3. Original vs SMOTE vs ADASYN 取樣效應": (
        CHARTS_DIR / "03_sampling_impact.png",
        "SMOTE 與 ADASYN 皆把平均 Recall 由 0.741 拉高至 ~0.859，但同時導致平均 Precision 由 0.748 降至 0.421 / 0.263。",
    ),
    "4. Top 5 模型 Precision-Recall 與 ROC 曲線": (
        CHARTS_DIR / "04_top5_pr_roc_curves.png",
        "Top 3 Original 模型在 Recall ≤ 0.80 區間維持近 95%–100% Precision；ExtraTrees (SMOTE) 創下全場最高 ROC-AUC（0.9869）。",
    ),
}

# Lazy cache for live inference demo
_LIVE_STATE = {
    "loaded": False,
    "model": None,
    "scaler": None,
    "feature_cols": None,
    "sample_normal": None,
    "sample_fraud": None,
    "error": None,
}


def filter_leaderboard(samplings, sort_metric, min_pr_auc):
    if not samplings:
        empty = pd.DataFrame(columns=["PR_AUC_Rank", "Model_ID", "Algorithm", "Sampling", "PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "MCC", "TP", "FP", "FN", "Train_Time_Sec"])
        fig = px.bar(title="請至少勾選一種取樣策略")
        return empty, fig

    sub = RESULTS_DF[
        (RESULTS_DF["Sampling"].isin(samplings)) & (RESULTS_DF["PR_AUC"] >= min_pr_auc)
    ].copy()
    ascending = (sort_metric == "Train_Time_Sec")
    sub = sub.sort_values(sort_metric, ascending=ascending).reset_index(drop=True)

    display_cols = [
        "PR_AUC_Rank", "Model_ID", "Algorithm", "Sampling",
        "PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "MCC",
        "TP", "FP", "FN", "Train_Time_Sec",
    ]
    show_df = sub[display_cols].copy()
    for col in ["PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "MCC"]:
        show_df[col] = show_df[col].map(lambda x: round(float(x), 4))
    show_df["Train_Time_Sec"] = show_df["Train_Time_Sec"].map(lambda x: round(float(x), 2))

    color_map = {"Original": "#2563EB", "SMOTE": "#059669", "ADASYN": "#D97706"}
    fig = px.bar(
        sub,
        x="Algorithm",
        y=sort_metric,
        color="Sampling",
        barmode="group",
        color_discrete_map=color_map,
        text_auto=".3f" if sort_metric != "Train_Time_Sec" else ".1f",
        title=f"模型比較：{sort_metric}（篩選後共 {len(sub)} 支模型）",
        height=430,
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="分類演算法",
        yaxis_title=sort_metric,
        legend_title="取樣策略",
        margin=dict(l=30, r=20, t=50, b=40),
    )
    return show_df, fig


def show_chart(chart_label):
    img_path, desc = CHART_ITEMS[chart_label]
    return str(img_path), f"**圖表重點解讀**：{desc}"


def inspect_model(algorithm, sampling):
    row = RESULTS_DF[(RESULTS_DF["Algorithm"] == algorithm) & (RESULTS_DF["Sampling"] == sampling)]
    if row.empty:
        return "找不到對應模型資料。", "# 無程式碼"
    r = row.iloc[0]
    mid = int(r["Model_ID"])
    rank = int(r["PR_AUC_Rank"])
    stem = f"{mid:02d}_{sampling}_{algorithm}"
    md_path = MODELS_30_DIR / f"{stem}.md"
    py_path = MODELS_30_DIR / f"{stem}.py"

    summary_md = (
        f"### 模型 #{mid:02d}：`{algorithm}` × `{sampling}`（全場 PR-AUC 第 **{rank}** 名）\n\n"
        f"| PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | Accuracy | TP / FP / FN / TN | 訓練秒數 |\n"
        f"| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |\n"
        f"| **{r['PR_AUC']:.4f}** | {r['ROC_AUC']:.4f} | {r['F1']:.4f} | {r['Precision']:.4f} | "
        f"{r['Recall']:.4f} | {r['MCC']:.4f} | {r['Accuracy']:.5f} | "
        f"{int(r['TP'])} / {int(r['FP'])} / {int(r['FN'])} / {int(r['TN'])} | {r['Train_Time_Sec']:.2f}s |\n"
    )
    if md_path.exists():
        raw_md = md_path.read_text(encoding="utf-8")
        # Show the concise explanation part above the code block
        head_part = raw_md.split("## 獨立執行方式與完整程式碼")[0].strip()
        summary_md = head_part

    py_code = py_path.read_text(encoding="utf-8") if py_path.exists() else "# 找不到對應 .py 檔案"
    return summary_md, py_code


def _ensure_live_model():
    if _LIVE_STATE["loaded"]:
        return _LIVE_STATE["error"]
    if not DATA_CSV.exists():
        _LIVE_STATE["error"] = f"找不到資料集 `{DATA_CSV}`。請將 Kaggle `creditcard.csv` 放置於專案根目錄後再試。"
        _LIVE_STATE["loaded"] = True
        return _LIVE_STATE["error"]

    from catboost import CatBoostClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(DATA_CSV)
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].values.astype(np.float32)
    y = df["Class"].values.astype(np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)

    clf = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, thread_count=-1, random_seed=42, verbose=0)
    clf.fit(X_train_sc, y_train)

    test_df = pd.DataFrame(X_test, columns=feature_cols)
    test_df["Class"] = y_test

    _LIVE_STATE["model"] = clf
    _LIVE_STATE["scaler"] = scaler
    _LIVE_STATE["feature_cols"] = feature_cols
    _LIVE_STATE["sample_normal"] = test_df[test_df["Class"] == 0].reset_index(drop=True)
    _LIVE_STATE["sample_fraud"] = test_df[test_df["Class"] == 1].reset_index(drop=True)
    _LIVE_STATE["loaded"] = True
    _LIVE_STATE["error"] = None
    return None


def sample_transaction(kind, threshold):
    err = _ensure_live_model()
    if err:
        return err, "", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    pool = _LIVE_STATE["sample_fraud"] if kind == "真實詐欺交易 (Class=1)" else _LIVE_STATE["sample_normal"]
    row = pool.sample(1).iloc[0]
    fcols = _LIVE_STATE["feature_cols"]
    x_raw = row[fcols].values.astype(np.float32).reshape(1, -1)
    x_sc = _LIVE_STATE["scaler"].transform(x_raw)
    prob = float(_LIVE_STATE["model"].predict_proba(x_sc)[0, 1])
    pred = "🚨 異常 / 詐欺交易 (Class=1)" if prob >= threshold else "✅ 正常交易 (Class=0)"
    actual = "真實詐欺 (Class=1)" if int(row["Class"]) == 1 else "真實正常 (Class=0)"

    res_md = (
        f"### 預測結果：{pred}\n\n"
        f"- **詐欺風險機率**：`{prob * 100:.2f}%`（目前閾值：`{threshold:.2f}`）\n"
        f"- **測試集真實標籤**：`{actual}`\n"
        f"- **使用模型**：`CatBoost (Original)`（PR-AUC = `0.8783`，全場第 1 名）\n"
    )
    info = f"已從獨立測試集隨機抽取 1 筆「{kind}」，可於下方微調關鍵特徵（Amount / V14 / V17 / V12 / V10 / V4）觀察風險機率變化。"
    return (
        res_md,
        info,
        round(float(row["Amount"]), 2),
        round(float(row["V14"]), 4),
        round(float(row["V17"]), 4),
        round(float(row["V12"]), 4),
        round(float(row["V10"]), 4),
        round(float(row["V4"]), 4),
    )


def predict_custom(amount, v14, v17, v12, v10, v4, threshold):
    err = _ensure_live_model()
    if err:
        return err

    fcols = _LIVE_STATE["feature_cols"]
    # Start from median normal transaction and override key risk features
    base = _LIVE_STATE["sample_normal"][fcols].median().copy()
    base["Amount"] = amount
    base["V14"] = v14
    base["V17"] = v17
    base["V12"] = v12
    base["V10"] = v10
    base["V4"] = v4

    x_raw = base.values.astype(np.float32).reshape(1, -1)
    x_sc = _LIVE_STATE["scaler"].transform(x_raw)
    prob = float(_LIVE_STATE["model"].predict_proba(x_sc)[0, 1])
    pred = "🚨 異常 / 詐欺交易 (Class=1)" if prob >= threshold else "✅ 正常交易 (Class=0)"
    return (
        f"### 自訂特徵預測結果：{pred}\n\n"
        f"- **詐欺風險機率**：`{prob * 100:.2f}%`（目前閾值：`{threshold:.2f}`）\n"
        f"- **輸入參數**：`Amount={amount:.2f}`, `V14={v14:.3f}`, `V17={v17:.3f}`, `V12={v12:.3f}`, `V10={v10:.3f}`, `V4={v4:.3f}`\n"
        f"- *註：其餘特徵以正常交易中位數帶入，使用 `CatBoost (Original)` 推論。*"
    )


def build_app():
    report_text = REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.exists() else "找不到報告檔案。"
    # Strip relative markdown image links that Gradio Markdown won't resolve directly
    report_clean = "\n".join(line for line in report_text.splitlines() if not line.strip().startswith("!["))

    init_df, init_fig = filter_leaderboard(SAMPLING_OPTIONS, "PR_AUC", 0.0)
    init_img, init_cap = show_chart(list(CHART_ITEMS.keys())[0])
    init_md, init_code = inspect_model("CatBoost", "Original")

    with gr.Blocks(title="信用卡交易異常偵測｜30 模型基準分析網站") as demo:
        gr.Markdown(
            """
            # 🛡️ 信用卡交易異常偵測模型分析平台（30 支演算法基準評測）
            **資料集**：`creditcard.csv`（284,807 筆交易｜詐欺率 `0.1727%`） ｜ **模型矩陣**：10 種分類演算法 × 3 種取樣策略（`Original` / `SMOTE` / `ADASYN`）＝ **30 模型**  
            **🏆 最佳 PR-AUC**：`CatBoost (Original)` = **0.8783** ｜ **🥇 最佳 F1**：`ExtraTrees (Original)` = **0.8852** ｜ **🔎 最高 Recall**：`LogisticRegression (SMOTE)` = **91.84%**
            """
        )

        with gr.Tabs():
            # -----------------------------------------------------------------
            # Tab 1: Interactive Leaderboard
            # -----------------------------------------------------------------
            with gr.Tab("📊 30 模型互動排行榜"):
                with gr.Row():
                    cb_sampling = gr.CheckboxGroup(
                        choices=SAMPLING_OPTIONS,
                        value=SAMPLING_OPTIONS,
                        label="取樣策略篩選",
                    )
                    dd_metric = gr.Dropdown(
                        choices=METRIC_OPTIONS,
                        value="PR_AUC",
                        label="排序與繪圖指標",
                    )
                    sl_min_pr = gr.Slider(
                        minimum=0.0, maximum=0.90, step=0.05, value=0.0,
                        label="最低 PR-AUC 門檻",
                    )

                plot_cmp = gr.Plot(value=init_fig, label="互動比較圖表")
                tbl_board = gr.Dataframe(value=init_df, interactive=False, label="30 支模型完整數據表")

                for ctrl in (cb_sampling, dd_metric, sl_min_pr):
                    ctrl.change(
                        fn=filter_leaderboard,
                        inputs=[cb_sampling, dd_metric, sl_min_pr],
                        outputs=[tbl_board, plot_cmp],
                    )

            # -----------------------------------------------------------------
            # Tab 2: Charts Gallery
            # -----------------------------------------------------------------
            with gr.Tab("📈 視覺化分析圖表"):
                dd_chart = gr.Dropdown(
                    choices=list(CHART_ITEMS.keys()),
                    value=list(CHART_ITEMS.keys())[0],
                    label="選擇分析圖表",
                )
                md_chart_cap = gr.Markdown(value=init_cap)
                img_chart = gr.Image(value=init_img, label="高解析分析圖表", interactive=False, height=560)
                dd_chart.change(fn=show_chart, inputs=[dd_chart], outputs=[img_chart, md_chart_cap])

            # -----------------------------------------------------------------
            # Tab 3: 30 Models Docs & Code Explorer
            # -----------------------------------------------------------------
            with gr.Tab("💻 30 支演算法說明與程式碼"):
                with gr.Row():
                    dd_algo = gr.Dropdown(choices=ALGO_OPTIONS, value="CatBoost", label="選擇分類演算法（10 種）")
                    dd_samp = gr.Dropdown(choices=SAMPLING_OPTIONS, value="Original", label="選擇取樣策略（3 種）")

                md_model_doc = gr.Markdown(value=init_md)
                code_model = gr.Code(value=init_code, language="python", label="獨立可執行 Python 程式碼", lines=24, interactive=False)

                dd_algo.change(fn=inspect_model, inputs=[dd_algo, dd_samp], outputs=[md_model_doc, code_model])
                dd_samp.change(fn=inspect_model, inputs=[dd_algo, dd_samp], outputs=[md_model_doc, code_model])

            # -----------------------------------------------------------------
            # Tab 4: Live Fraud Detection Demo (CatBoost Original)
            # -----------------------------------------------------------------
            with gr.Tab("🔎 即時異常偵測 Demo"):
                gr.Markdown(
                    "使用全場 PR-AUC 冠軍模型 **`CatBoost (Original)`** 進行即時推論（首次點擊按鈕約需 5 秒完成模型訓練並快取於記憶體）。"
                )
                with gr.Row():
                    rb_sample = gr.Radio(
                        choices=["真實正常交易 (Class=0)", "真實詐欺交易 (Class=1)"],
                        value="真實詐欺交易 (Class=1)",
                        label="從獨立測試集隨機抽樣",
                    )
                    sl_thresh = gr.Slider(0.05, 0.95, value=0.50, step=0.05, label="分類決策閾值（Threshold）")
                    btn_sample = gr.Button("🎲 隨機抽樣並預測", variant="primary")

                md_live_res = gr.Markdown("點擊上方按鈕開始體驗即時異常偵測。")
                md_live_info = gr.Markdown("")

                gr.Markdown("#### 自訂關鍵異常特徵測試（可自由調整數值並點擊預測）")
                with gr.Row():
                    in_amt = gr.Number(value=120.0, label="Amount (交易金額)")
                    in_v14 = gr.Number(value=-8.0, label="V14 (最關鍵異常特徵)")
                    in_v17 = gr.Number(value=-6.0, label="V17")
                with gr.Row():
                    in_v12 = gr.Number(value=-5.0, label="V12")
                    in_v10 = gr.Number(value=-4.0, label="V10")
                    in_v4 = gr.Number(value=3.5, label="V4")

                btn_custom = gr.Button("⚡ 依自訂數值預測風險", variant="secondary")

                btn_sample.click(
                    fn=sample_transaction,
                    inputs=[rb_sample, sl_thresh],
                    outputs=[md_live_res, md_live_info, in_amt, in_v14, in_v17, in_v12, in_v10, in_v4],
                )
                btn_custom.click(
                    fn=predict_custom,
                    inputs=[in_amt, in_v14, in_v17, in_v12, in_v10, in_v4, sl_thresh],
                    outputs=[md_live_res],
                )

            # -----------------------------------------------------------------
            # Tab 5: Full Report & File Downloads
            # -----------------------------------------------------------------
            with gr.Tab("📄 完整報告與檔案下載"):
                download_files = [str(p) for p in [CSV_RESULTS, REPORT_MD, PPTX_FILE] if p.exists()]
                gr.File(value=download_files, label="專案成果檔案下載（CSV / Markdown / PPTX）", interactive=False)
                gr.Markdown(value=report_clean)

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(),
        allowed_paths=[str(CHARTS_DIR), str(BASE_DIR)],
    )
