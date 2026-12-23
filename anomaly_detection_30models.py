"""
Credit Card Fraud / Anomaly Detection Benchmark — 30 Models
===========================================================
10 Classification Algorithms x 3 Sampling Strategies (Original, SMOTE, ADASYN) = 30 Models

Anti-leakage pipeline:
1. Stratified 80/20 Train/Test split on D:\\A888168_AGY\\creditcard.csv
2. StandardScaler fit strictly on X_train, applied to X_train and X_test
3. SMOTE & ADASYN applied strictly on (X_train_scaled, y_train)
4. All 30 models evaluated on the untouched original imbalanced X_test
"""

import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import ADASYN, SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Paths
BASE_DIR = Path(r"D:\A888168_AGY")
DATA_PATH = BASE_DIR / "creditcard.csv"
CHARTS_DIR = BASE_DIR / "charts"
RESULTS_CSV = BASE_DIR / "results_30models.csv"
REPORT_MD = BASE_DIR / "AnomalyDetection_Report.md"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def get_models():
    """Return 10 diverse classification algorithms."""
    return [
        ("LogisticRegression", lambda: LogisticRegression(max_iter=500, random_state=RANDOM_STATE)),
        ("LinearSVC", lambda: LinearSVC(dual="auto", max_iter=2000, random_state=RANDOM_STATE)),
        ("GaussianNB", lambda: GaussianNB()),
        ("DecisionTree", lambda: DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE)),
        ("RandomForest", lambda: RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1, random_state=RANDOM_STATE)),
        ("ExtraTrees", lambda: ExtraTreesClassifier(n_estimators=100, max_depth=16, n_jobs=-1, random_state=RANDOM_STATE)),
        ("XGBoost", lambda: XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE, eval_metric="logloss")),
        ("LightGBM", lambda: LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)),
        ("CatBoost", lambda: CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, thread_count=-1, random_seed=RANDOM_STATE, verbose=0)),
        ("MLPClassifier", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=30, early_stopping=True, batch_size=512, random_state=RANDOM_STATE)),
    ]


def setup_matplotlib():
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def generate_charts(df: pd.DataFrame, y_test: np.ndarray, top_scores: dict):
    setup_matplotlib()
    algos = [name for name, _ in get_models()]
    samplings = ["Original", "SMOTE", "ADASYN"]
    colors = {"Original": "#2563EB", "SMOTE": "#059669", "ADASYN": "#D97706"}

    # ------------------------------------------------------------------
    # Chart 1: PR-AUC Grouped Bar Chart (10 Algorithms x 3 Samplings)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=200)
    x = np.arange(len(algos))
    w = 0.26
    for i, samp in enumerate(samplings):
        sub = df[df["Sampling"] == samp].set_index("Algorithm").reindex(algos)
        bars = ax.bar(x + (i - 1) * w, sub["PR_AUC"], width=w, label=samp, color=colors[samp], alpha=0.92)
        for b, v in zip(bars, sub["PR_AUC"]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90, color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels(algos, rotation=22, ha="right", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("PR-AUC (Average Precision)", fontsize=11, fontweight="bold")
    ax.set_title("30 個異常偵測模型 PR-AUC 比較（10 演算法 × 原始 / SMOTE / ADASYN）", fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="取樣策略", frameon=True, loc="upper left")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_pr_auc_comparison.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Metrics Heatmap across all 30 models (sorted by PR-AUC)
    # ------------------------------------------------------------------
    df_sorted = df.sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    metric_cols = ["PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "MCC"]
    mat = df_sorted[metric_cols].values
    row_labels = [f"{r['Algorithm']} ({r['Sampling']})" for _, r in df_sorted.iterrows()]

    fig, ax = plt.subplots(figsize=(9.5, 11.5), dpi=200)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(metric_cols)))
    ax.set_xticklabels(metric_cols, fontsize=10.5, fontweight="bold")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val > 0.62 else "#0F172A"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=8, color=txt_color, fontweight="bold" if j == 0 else "normal")
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Score (0 – 1)", fontsize=9.5)
    ax.set_title("30 個異常偵測模型完整評估指標熱力圖（依 PR-AUC 排序）", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_metrics_heatmap.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: Sampling Strategy Impact (Precision vs Recall & Avg Metrics)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=200)

    # Left: Precision vs Recall scatter colored by sampling
    for samp in samplings:
        sub = df[df["Sampling"] == samp]
        ax1.scatter(sub["Recall"], sub["Precision"], s=95, label=samp, color=colors[samp], alpha=0.88, edgecolors="white", linewidth=0.8)
    # Annotate top 5 by F1
    for _, r in df.sort_values("F1", ascending=False).head(5).iterrows():
        ax1.annotate(f"{r['Algorithm']}\n({r['Sampling']})", (r["Recall"], r["Precision"]),
                     textcoords="offset points", xytext=(-45, -18), fontsize=7.5, color="#0F172A",
                     arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.7))
    ax1.set_xlabel("Recall（詐欺檢出率）", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Precision（詐欺精確率）", fontsize=10.5, fontweight="bold")
    ax1.set_title("Precision vs Recall 權衡分布（30 模型）", fontsize=12, fontweight="bold")
    ax1.set_xlim(0.55, 1.0)
    ax1.set_ylim(-0.03, 1.05)
    ax1.grid(linestyle="--", alpha=0.4)
    ax1.legend(title="取樣策略")

    # Right: Average metrics by sampling strategy
    summary = df.groupby("Sampling")[["PR_AUC", "ROC_AUC", "F1", "Precision", "Recall"]].mean().reindex(samplings)
    metrics_bar = ["PR_AUC", "ROC_AUC", "F1", "Precision", "Recall"]
    x2 = np.arange(len(metrics_bar))
    w2 = 0.25
    for i, samp in enumerate(samplings):
        vals = [summary.loc[samp, m] for m in metrics_bar]
        bars = ax2.bar(x2 + (i - 1) * w2, vals, width=w2, label=samp, color=colors[samp], alpha=0.92)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_bar, fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("平均分數（10 演算法平均）", fontsize=10.5, fontweight="bold")
    ax2.set_title("三種取樣策略之平均指標對比", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(title="取樣策略")

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_sampling_impact.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 4: Top 5 Models PR Curve & ROC Curve
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=200)
    palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626"]
    top5 = df.sort_values("PR_AUC", ascending=False).head(5)

    for idx, (_, r) in enumerate(top5.iterrows()):
        key = f"{r['Algorithm']}__{r['Sampling']}"
        y_score = top_scores[key]
        label = f"#{idx+1} {r['Algorithm']} ({r['Sampling']})"
        prec, rec, _ = precision_recall_curve(y_test, y_score)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        ax1.plot(rec, prec, lw=2.0, color=palette[idx], label=f"{label} [PR={r['PR_AUC']:.4f}]")
        ax2.plot(fpr, tpr, lw=2.0, color=palette[idx], label=f"{label} [ROC={r['ROC_AUC']:.4f}]")

    ax1.set_xlabel("Recall", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Precision", fontsize=10.5, fontweight="bold")
    ax1.set_title("Top 5 模型 Precision-Recall 曲線", fontsize=12, fontweight="bold")
    ax1.grid(linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax2.set_xlabel("False Positive Rate", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("True Positive Rate (Recall)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Top 5 模型 ROC 曲線", fontsize=12, fontweight="bold")
    ax2.grid(linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_top5_pr_roc_curves.png", dpi=200)
    plt.close(fig)


def write_report(df: pd.DataFrame, data_meta: dict):
    df_sorted = df.sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    best_pr = df_sorted.iloc[0]
    best_f1 = df.sort_values("F1", ascending=False).iloc[0]
    best_rec = df.sort_values("Recall", ascending=False).iloc[0]
    samp_summary = df.groupby("Sampling")[["PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "MCC", "Train_Time_Sec"]].mean().reindex(["Original", "SMOTE", "ADASYN"])

    lines = [
        "# 信用卡交易異常偵測模型分析報告（30 支演算法比較）",
        "",
        "> **資料集**：`D:\\A888168_AGY\\creditcard.csv`  ",
        "> **實驗設計**：10 種分類演算法 × 3 種取樣策略（Original / SMOTE / ADASYN）= **30 個模型**  ",
        "> **評估原則**：嚴格防止資料洩漏（先分層切分 Train/Test，僅於訓練集擬合 StandardScaler 與執行 SMOTE/ADASYN，測試集維持真實極端不平衡分布）",
        "",
        "---",
        "",
        "## 一、資料集與取樣統計",
        "",
        "| 項目 | 總筆數 | 正常交易 (`Class=0`) | 異常/詐欺交易 (`Class=1`) | 異常比例 |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| 原始完整資料集 | {data_meta['total']:,} | {data_meta['total_neg']:,} | {data_meta['total_pos']:,} | {data_meta['pos_rate']:.4f}% |",
        f"| 訓練集（Original，80%） | {data_meta['train_orig']:,} | {data_meta['train_orig_neg']:,} | {data_meta['train_orig_pos']:,} | {data_meta['train_orig_pos']/data_meta['train_orig']*100:.4f}% |",
        f"| 訓練集（SMOTE 過採樣） | {data_meta['train_smote']:,} | {data_meta['train_smote_neg']:,} | {data_meta['train_smote_pos']:,} | {data_meta['train_smote_pos']/data_meta['train_smote']*100:.2f}% |",
        f"| 訓練集（ADASYN 過採樣） | {data_meta['train_adasyn']:,} | {data_meta['train_adasyn_neg']:,} | {data_meta['train_adasyn_pos']:,} | {data_meta['train_adasyn_pos']/data_meta['train_adasyn']*100:.2f}% |",
        f"| 測試集（獨立保留，20%） | {data_meta['test']:,} | {data_meta['test_neg']:,} | {data_meta['test_pos']:,} | {data_meta['test_pos']/data_meta['test']*100:.4f}% |",
        "",
        "---",
        "",
        "## 二、核心亮點摘要",
        "",
        f"- **最高 PR-AUC（不平衡異常偵測核心指標）**：**`{best_pr['Algorithm']} ({best_pr['Sampling']})`** — PR-AUC = **`{best_pr['PR_AUC']:.4f}`**、ROC-AUC = `{best_pr['ROC_AUC']:.4f}`、F1 = `{best_pr['F1']:.4f}`（Precision = `{best_pr['Precision']:.4f}`, Recall = `{best_pr['Recall']:.4f}`，TP={int(best_pr['TP'])}, FP={int(best_pr['FP'])}, FN={int(best_pr['FN'])}）",
        f"- **最高 F1-Score**：**`{best_f1['Algorithm']} ({best_f1['Sampling']})`** — F1 = **`{best_f1['F1']:.4f}`**（Precision = `{best_f1['Precision']:.4f}`, Recall = `{best_f1['Recall']:.4f}`, PR-AUC = `{best_f1['PR_AUC']:.4f}`）",
        f"- **最高 Recall（詐欺檢出率）**：**`{best_rec['Algorithm']} ({best_rec['Sampling']})`** — Recall = **`{best_rec['Recall']:.4f}`**（檢出 {int(best_rec['TP'])}/{data_meta['test_pos']} 筆詐欺，但 Precision = `{best_rec['Precision']:.4f}`、誤報 FP = `{int(best_rec['FP']):,}` 筆）",
        "",
        "---",
        "",
        "## 三、三種取樣策略平均表現比較（10 演算法平均）",
        "",
        "| 取樣策略 | 平均 PR-AUC | 平均 ROC-AUC | 平均 F1 | 平均 Precision | 平均 Recall | 平均 MCC | 平均訓練時間 (秒) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for samp, row in samp_summary.iterrows():
        lines.append(
            f"| **{samp}** | `{row['PR_AUC']:.4f}` | `{row['ROC_AUC']:.4f}` | `{row['F1']:.4f}` | "
            f"`{row['Precision']:.4f}` | `{row['Recall']:.4f}` | `{row['MCC']:.4f}` | {row['Train_Time_Sec']:.2f} |"
        )

    lines.extend([
        "",
        "### 取樣策略關鍵洞察",
        "1. **Recall 顯著提升、Precision 大幅下降**：SMOTE 與 ADASYN 皆能讓多數模型（特別是線性模型與決策樹）顯著提高詐欺檢出率（Recall），但同時因為決策邊界偏向少數類別，導致測試集上誤報（FP）暴增，進而拉低 Precision 與 F1。",
        "2. **SMOTE vs ADASYN**：ADASYN 專注在難分類邊界樣本生成合成點，因此在極端不平衡資料上更容易引入雜訊邊界，平均 Precision 與 F1 通常略低於 SMOTE；而樹模型集成（CatBoost / XGBoost / RandomForest / ExtraTrees）在**原始資料或 SMOTE** 下表現最為穩定強健。",
        "3. **實務建議**：在金融異常偵測中，若直接以預設閾值 0.5 評估，**原始資料搭配梯度提升樹 / 隨機森林**通常具有最佳 PR-AUC 與 F1（低誤報率）；若業務要求極高召回率，建議優先使用 **PR-AUC 最高的模型並調整分類閾值（Threshold Tuning）**，而非盲目全比例 1:1 過採樣。",
        "",
        "---",
        "",
        "## 四、30 支演算法完整排行榜（依 PR-AUC 由高至低排序）",
        "",
        "| 排名 | 演算法 | 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | Accuracy | TP | FP | FN | TN | 訓練秒數 |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rank, (_, r) in enumerate(df_sorted.iterrows(), start=1):
        lines.append(
            f"| {rank} | `{r['Algorithm']}` | `{r['Sampling']}` | **{r['PR_AUC']:.4f}** | {r['ROC_AUC']:.4f} | "
            f"{r['F1']:.4f} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['MCC']:.4f} | {r['Accuracy']:.5f} | "
            f"{int(r['TP'])} | {int(r['FP'])} | {int(r['FN'])} | {int(r['TN'])} | {r['Train_Time_Sec']:.2f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 五、視覺化分析圖表",
        "",
        "### 1. 30 個模型 PR-AUC 分組比較",
        "![PR-AUC Comparison](charts/01_pr_auc_comparison.png)",
        "",
        "### 2. 30 個模型完整評估指標熱力圖",
        "![Metrics Heatmap](charts/02_metrics_heatmap.png)",
        "",
        "### 3. 取樣策略（Original / SMOTE / ADASYN）對 Precision–Recall 影響",
        "![Sampling Impact](charts/03_sampling_impact.png)",
        "",
        "### 4. Top 5 模型 Precision-Recall 與 ROC 曲線",
        "![Top 5 Curves](charts/04_top5_pr_roc_curves.png)",
        "",
        "---",
        "",
        "## 六、相關產出檔案",
        "- 完整訓練腳本：`D:\\A888168_AGY\\anomaly_detection_30models.py`",
        "- 30 模型原始數據表：`D:\\A888168_AGY\\results_30models.csv`",
        "- 分析圖表目錄：`D:\\A888168_AGY\\charts\\`",
    ])

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    t_total = time.perf_counter()
    print(f"[1/5] Loading dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Class"]).values.astype(np.float32)
    y = df["Class"].values.astype(np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Fit scaler strictly on training set to prevent data leakage
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
    X_test_sc = scaler.transform(X_test).astype(np.float32)

    print("[2/5] Applying SMOTE and ADASYN strictly on training set...")
    t0 = time.perf_counter()
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_sc, y_train)
    print(f"  SMOTE done in {time.perf_counter()-t0:.2f}s -> shape={X_train_smote.shape}, pos={int(y_train_smote.sum())}")

    t0 = time.perf_counter()
    adasyn = ADASYN(random_state=RANDOM_STATE)
    X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train_sc, y_train)
    print(f"  ADASYN done in {time.perf_counter()-t0:.2f}s -> shape={X_train_adasyn.shape}, pos={int(y_train_adasyn.sum())}")

    datasets = {
        "Original": (X_train_sc, y_train),
        "SMOTE": (X_train_smote.astype(np.float32), y_train_smote),
        "ADASYN": (X_train_adasyn.astype(np.float32), y_train_adasyn),
    }

    data_meta = {
        "total": len(y),
        "total_neg": int((y == 0).sum()),
        "total_pos": int((y == 1).sum()),
        "pos_rate": float(y.mean() * 100),
        "train_orig": len(y_train),
        "train_orig_neg": int((y_train == 0).sum()),
        "train_orig_pos": int((y_train == 1).sum()),
        "train_smote": len(y_train_smote),
        "train_smote_neg": int((y_train_smote == 0).sum()),
        "train_smote_pos": int((y_train_smote == 1).sum()),
        "train_adasyn": len(y_train_adasyn),
        "train_adasyn_neg": int((y_train_adasyn == 0).sum()),
        "train_adasyn_pos": int((y_train_adasyn == 1).sum()),
        "test": len(y_test),
        "test_neg": int((y_test == 0).sum()),
        "test_pos": int((y_test == 1).sum()),
    }

    print("[3/5] Training & evaluating 30 models (10 algorithms x 3 samplings)...")
    results = []
    score_cache = {}
    model_id = 0

    for samp_name, (X_tr, y_tr) in datasets.items():
        print(f"\n--- Sampling Strategy: {samp_name} (n={len(y_tr):,}) ---")
        for algo_name, factory in get_models():
            model_id += 1
            clf = factory()
            t_start = time.perf_counter()
            clf.fit(X_tr, y_tr)
            train_sec = time.perf_counter() - t_start

            y_pred = clf.predict(X_test_sc)
            if hasattr(clf, "predict_proba"):
                y_score = clf.predict_proba(X_test_sc)[:, 1]
            else:
                y_score = clf.decision_function(X_test_sc)

            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            pr_auc = average_precision_score(y_test, y_score)
            roc_auc = roc_auc_score(y_test, y_score)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            mcc = matthews_corrcoef(y_test, y_pred)
            acc = accuracy_score(y_test, y_pred)

            score_cache[f"{algo_name}__{samp_name}"] = y_score
            results.append({
                "Model_ID": model_id,
                "Sampling": samp_name,
                "Algorithm": algo_name,
                "PR_AUC": pr_auc,
                "ROC_AUC": roc_auc,
                "F1": f1,
                "Precision": prec,
                "Recall": rec,
                "MCC": mcc,
                "Accuracy": acc,
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
                "Train_Time_Sec": round(train_sec, 3),
            })
            print(
                f"  [{model_id:02d}/30] {algo_name:18s} | PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} "
                f"| F1={f1:.4f} | P={prec:.4f} | R={rec:.4f} | TP={tp:2d} FP={fp:5d} FN={fn:2d} | {train_sec:.2f}s",
                flush=True,
            )

    res_df = pd.DataFrame(results)
    res_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")
    print(f"\n[4/5] Saved raw results to {RESULTS_CSV}")

    print("[5/5] Generating charts and Markdown report...")
    generate_charts(res_df, y_test, score_cache)
    write_report(res_df, data_meta)

    print(f"\nALL DONE in {time.perf_counter() - t_total:.1f}s!")
    print("Top 5 models by PR-AUC:")
    print(res_df.sort_values("PR_AUC", ascending=False)[["Algorithm", "Sampling", "PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "TP", "FP", "FN"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
