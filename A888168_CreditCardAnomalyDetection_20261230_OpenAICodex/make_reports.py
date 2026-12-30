"""Generate a 4:3 result deck and a Word report from the benchmark outputs."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
NAME = "A888168_CreditCardAnomalyDetection_20261230_OpenAICodex"
FONT = "Microsoft JhengHei"
PALETTE = {"base": "071423", "panel": "13263B", "text": "EDF5FE",
           "muted": "B8CDE2", "accent": "52ECDA", "edge": "345475"}

NOTES = {
    "Logistic Regression": "學習標準化特徵與異常對數勝算的線性關係。",
    "LDA": "估計各類平均與共用共變異數，再進行線性判別。",
    "Gaussian Naive Bayes": "以類別條件高斯分布估計各欄位，並採條件獨立假設。",
    "KNN": "在標準化空間中，使用 11 個鄰居的距離加權投票。",
    "Decision Tree": "最大深度 9，每個葉節點至少 8 個樣本。",
    "Random Forest": "結合 100 棵隨機化樹，將各樹的異常分數平均。",
    "Extra Trees": "結合 100 棵樹，並隨機化各候選切點。",
    "HistGradientBoosting": "先將特徵分箱，再以最多 100 次梯度提升建立分類器。",
    "AdaBoost": "以 60 個弱分類器逐步提高難分樣本的權重。",
    "MLP": "以 32 單元的隱藏層建模，並採提前停止。",
}
REDUCERS = {
    "PCA": ("12 維線性投影，主成分於訓練集擬合。",
            "降維後沿用同一個重抽樣配方及分類器。"),
    "t-SNE": ("用 2,500 個訓練錨點擬合 2 維表示。",
              "以距離加權 KNN 外推新資料，結果包含外推誤差。"),
    "UMAP": ("用 4,000 個訓練錨點產生 8 維表示。",
             "本次以 LandmarkUMAP 計算模糊近鄰圖、最佳化嵌入，再用加權座標外推。"),
}

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"


def fmt(value):
    return f"{value:.4f}"


def percent(value):
    return f"{value:.2%}"


def color(name):
    return RGBColor.from_string(PALETTE[name])


def label(slide, text, x, y, width, height, size, tone="text", bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = frame.margin_right = Pt(0)
    frame.margin_top = frame.margin_bottom = Pt(0)
    run = frame.paragraphs[0].add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color(tone)
    return shape


def rectangle(slide, x, y, width, height, tone):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                   Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(tone)
    shape.line.fill.background()


def slide_frame(deck, title, section):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color("base")
    rectangle(slide, .55, .48, .62, .06, "accent")
    label(slide, section, .55, .64, 8.85, .43, 22, "accent", True)
    label(slide, title, .55, 1.15, 8.90, .72, 28, bold=True)
    rectangle(slide, .55, 6.89, 8.9, .015, "edge")
    label(slide, f"A888168 · 2026-12-30    |    {len(deck.slides):02d}", .55, 7.00, 8.9, .33, 18, "muted")
    return slide


def prose_slide(deck, title, section, points):
    slide = slide_frame(deck, title, section)
    for index, line in enumerate(points):
        top = 2.05 + index * 1.07
        rectangle(slide, .55, top, 8.9, .92, "panel")
        rectangle(slide, .55, top, .05, .92, "accent")
        label(slide, line, .76, top + .07, 8.47, .78, 18)
    return slide


def table_slide(deck, title, section, explanation, headers, rows, widths):
    slide = slide_frame(deck, title, section)
    label(slide, explanation, .55, 1.98, 8.9, .87, 18, "muted")
    for i, row in enumerate([headers, *rows]):
        y = 2.98 + i * .56
        rectangle(slide, .55, y, 8.90, .52, "edge" if i == 0 else "panel")
        x = .68
        for value, width in zip(row, widths, strict=True):
            label(slide, str(value), x, y + .025, width - .09, .46, 18,
                  "accent" if i == 0 else "text", i == 0)
            x += width
    return slide


def chart(stats, winner):
    fig, axes = plt.subplots(figsize=(8.8, 3.8), facecolor="#13263B", layout="constrained")
    axes.set_facecolor("#13263B")
    curve = stats["winner_pr"]
    axes.step(curve["recall"], curve["precision"], where="post", color="#52ECDA", linewidth=2.6)
    axes.scatter(winner.test_recall, winner.test_precision, color="#FFCE7D", zorder=5, s=75)
    axes.annotate("Selected threshold", (winner.test_recall, winner.test_precision),
                  xytext=(-96, -35), textcoords="offset points", color="#FFCE7D", fontsize=13,
                  arrowprops={"color": "#FFCE7D", "arrowstyle": "-"})
    axes.set(xlim=(0, 1.01), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision")
    axes.xaxis.label.set(color="#EDF5FE", fontsize=15)
    axes.yaxis.label.set(color="#EDF5FE", fontsize=15)
    axes.tick_params(colors="#B8CDE2", labelsize=13)
    axes.grid(alpha=.25)
    for spine in axes.spines.values():
        spine.set_color("#345475")
    path = REPORTS / "precision-recall.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def presentation(stats, data, winner):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(10), Inches(7.5)
    deck.core_properties.title = "信用卡異常偵測專案成果"
    deck.core_properties.author = "A888168"
    basics = [
        ("信用卡異常偵測", "專案成果",
         ["A888168 ｜ 2026-12-30 ｜ OpenAI Codex",
          "30 組基準與 6 組進階模型，搭配 Gradio 介面及 FastAPI 服務。"]),
        ("摘要", "專案成果",
         [f"驗證 AP 最高配方為 {winner.classifier} ＋ {winner.sampler}。",
          f"測試 AP {fmt(winner.test_ap)}，Precision {percent(winner.test_precision)}，Recall {percent(winner.test_recall)}。",
          f"正確標記 {winner.test_tp} 筆異常，漏判 {winner.test_fn} 筆，誤報 {winner.test_fp} 筆。"]),
        ("研究問題", "實驗設計",
         ["重抽樣能否在極度不平衡的資料上改善異常排序？",
          "降維後，最佳基準配方能否保持或提升辨識能力？",
          "選定同一個門檻後，實際異常、漏判與誤報各有多少？"]),
        ("資料集與類別比例", "實驗設計",
         [f"原始資料 {stats['dataset']['rows']:,} 筆，含 {stats['dataset']['fraud']:,} 筆異常。",
          f"異常率 {stats['dataset']['rate']:.4%}。整體準確率容易被正常交易主導。",
          "Class 是訓練標籤。0 表示正常交易，1 表示異常交易。"]),
        ("輸入特徵", "實驗設計",
         ["輸入順序為 Time、V1 至 V28，再接 Amount。",
          "模型使用資料集提供的 30 個數值欄位，Class 不列入輸入。",
          "CSV 讀取時驗證欄位集合、有限數值與二元標籤。"]),
        ("資料分割", "實驗設計",
         [f"訓練 {stats['training']['rows']:,} 筆，其中 {stats['training']['fraud']} 筆異常。",
          f"驗證 {stats['validation']['rows']:,} 筆，其中 {stats['validation']['fraud']} 筆異常。",
          f"測試 {stats['test']['rows']:,} 筆，其中 {stats['test']['fraud']} 筆異常。"]),
        ("重複交易特徵", "實驗設計",
         [f"有 {stats['duplicate_feature_rows']:,} 筆交易與其他交易具相同特徵。",
          "以完整特徵向量分組，讓同組樣本只出現在一個分割。",
          "先依群組是否含異常分層，再展開成交易資料列。"]),
        ("訓練標準化", "實驗設計",
         [f"保留訓練分割的 {stats['fit']['fraud']} 筆異常，再抽 35,000 筆正常。",
          "以訓練樣本估計平均與標準差，轉換驗證集及測試集。",
          "距離式降維與重抽樣使用同一尺度的特徵。"]),
        ("三種抽樣條件", "基準比較",
         ["Original 採共用訓練樣本與標準化。",
          "SMOTE 在異常樣本與其異常近鄰間做線性內插。",
          "ADASYN 將較多合成樣本分配到難以分類的近鄰。"]),
        ("實驗矩陣", "基準比較",
         ["10 個分類器各跑 Original、SMOTE、ADASYN，合計 30 組。",
          "兩個合成抽樣方法的目標異常比正常約為 0.20。",
          "依驗證 AP 排序後，前兩組進入三種降維實驗。"]),
        ("模型選擇與分數門檻", "評估方法",
         ["用驗證集 AP 排序。AP 相同時，以驗證 F1 決定順序。",
          "逐一掃描驗證集 PR 曲線的門檻，使用 F1 最大的一點。",
          "先鎖定模型與門檻，再輸出測試集量測。"]),
        ("AP 和 ROC AUC", "評估方法",
         ["AP 以 Recall 的增量加權對應的 Precision。",
          "ROC AUC 衡量隨機抽出的異常和正常交易排序是否正確。",
          f"測試異常率約 {stats['test']['rate']:.4%}，用於理解 PR 曲線的基準。"]),
        ("Precision、Recall 與 F1", "評估方法",
         ["Precision = TP / (TP + FP)，表示警示中有多少筆確為異常。",
          "Recall = TP / (TP + FN)，表示異常交易中有多少筆被找到。",
          "F1 是 Precision 與 Recall 的調和平均。"]),
    ]
    for title, section, points in basics:
        prose_slide(deck, title, section, points)

    baseline = data[data.stage == "baseline"]
    metric_headers = ["抽樣", "驗證 AP", "測試 AP", "測試 F1", "漏判"]
    for name, note in NOTES.items():
        rows = [[r.sampler, fmt(r.validation_ap), fmt(r.test_ap), fmt(r.test_f1), r.test_fn]
                for r in baseline[baseline.classifier == name].itertuples()]
        table_slide(deck, name, "分類器結果", note, metric_headers, rows, [1.8, 1.9, 1.9, 1.8, 1.35])

    ranking = baseline.sort_values(["validation_ap", "validation_f1"], ascending=False)
    rows = [[r.classifier, r.sampler, fmt(r.validation_ap), fmt(r.test_ap)]
            for r in ranking.head(5).itertuples()]
    table_slide(deck, "基準前五名", "基準比較", "依驗證 AP 排序，前兩組進入降維實驗。",
                ["分類器", "抽樣", "驗證 AP", "測試 AP"], rows, [3.5, 1.6, 1.75, 1.8])
    rows = [[sampler, int(group.iloc[0].fit_rows), int(group.iloc[0].fit_fraud),
             fmt(group.validation_ap.max())] for sampler, group in baseline.groupby("sampler", sort=False)]
    table_slide(deck, "抽樣組別比較", "基準比較", "合成抽樣有助部分配方，改善幅度依分類器而異。",
                ["抽樣", "訓練筆數", "異常筆數", "最高驗證 AP"], rows, [1.7, 2.1, 2.0, 2.9])
    for reducer, points in REDUCERS.items():
        rows = [[r.classifier, r.sampler, fmt(r.validation_ap), fmt(r.test_ap)]
                for r in data[data.reduction == reducer].itertuples()]
        table_slide(deck, f"{reducer} 實驗", "降維比較", " ".join(points),
                    ["分類器", "抽樣", "驗證 AP", "測試 AP"], rows, [3.5, 1.60, 1.75, 1.8])

    values = data[data.stage == "advanced"].groupby("reduction").validation_ap.max()
    prose_slide(deck, "降維成效", "降維比較",
                [f"最佳基準驗證 AP {winner.validation_ap:.4f}。",
                 f"PCA {values['PCA']:.4f}，t-SNE {values['t-SNE']:.4f}，UMAP {values['UMAP']:.4f}。",
                 "這次設定下，三種降維的驗證 AP 皆低於原特徵配方。"])
    prose_slide(deck, "上線配方", "最終模型",
                [f"{winner.classifier} ＋ {winner.sampler}。保留原有 30 維特徵。",
                 f"驗證 AP {fmt(winner.validation_ap)}，驗證 F1 {fmt(winner.validation_f1)}。",
                 f"驗證集選定異常分數門檻 {fmt(winner.threshold)}。"])
    slide = slide_frame(deck, "Precision–Recall 曲線", "獨立測試")
    slide.shapes.add_picture(str(chart(stats, winner)), Inches(.55), Inches(2.05), width=Inches(8.9))
    label(slide, f"測試 AP {fmt(winner.test_ap)}，標點表示選定門檻。", .55, 6.18, 8.9, .49, 18)
    table_slide(deck, "混淆矩陣", "獨立測試",
                f"測試集共 {stats['test']['rows']:,} 筆。異常分數達 {fmt(winner.threshold)} 即標記。",
                ["實際類別", "預測正常", "預測異常"],
                [["正常", winner.test_tn, winner.test_fp], ["異常", winner.test_fn, winner.test_tp]],
                [3, 2.9, 2.7])
    ending = [
        ("誤報與漏判", "獨立測試",
         [f"誤報 {winner.test_fp} 筆，占正常交易 {winner.test_fp / (winner.test_fp + winner.test_tn):.4%}。",
          f"漏判 {winner.test_fn} 筆，占異常交易 {winner.test_fn / (winner.test_fn + winner.test_tp):.1%}。",
          "若場景重視減少漏判，可在新的驗證資料上依成本選擇門檻。"]),
        ("Gradio 操作", "服務介面",
         ["開啟 /gradio/，輸入資料集格式的 Time、V1–V28 和 Amount。",
          "按下「偵測異常」後，查閱警示結果及分數門檻。",
          "Gradio 與 FastAPI 共用一次載入的模型。"]),
        ("FastAPI 端點", "服務介面",
         ["GET /features 會列出欄位順序，GET /health 可檢查模型狀態。",
          "POST /predict 接收 features，共 30 個有限數值。",
          "GET /docs 提供互動規格。預測回傳分數、門檻及警示。"]),
        ("三平台部署配置", "服務介面",
         ["Docker 容器可啟動 Python 版 Gradio 與 FastAPI。",
          "Firebase Hosting、Cloudflare Pages 和 GitHub Pages 可提供同一靜態入口。",
          "入口網站要連到公用 HTTPS Python 主機。部署步驟見 DEPLOY.md。"]),
        ("重現實驗", "交付項目",
         ["在專案根目錄放置 creditcard.csv，執行 python train.py。",
          "讀取 results/leaderboard.csv 比對 36 組驗證及測試結果。",
          "執行 python make_reports.py，使用同一份指標重建文件。"]),
        ("研究限制", "結論",
         ["評估使用單一資料集與單一分割，尚未驗證跨時段或其他資料集。",
          "抽樣比例與模型參數為固定實驗設定。分數未經機率校準。",
          "t-SNE 和本次 UMAP 都依賴錨點，結果受近似投影影響。"]),
        ("結論", "專案成果",
         [f"{winner.classifier} ＋ {winner.sampler} 以驗證 AP {fmt(winner.validation_ap)} 勝出。",
          f"測試 AP {fmt(winner.test_ap)}，F1 {fmt(winner.test_f1)}。",
          "本次降維未達到原特徵模型的驗證 AP，服務採原特徵配方。"]),
    ]
    for title, section, points in ending:
        prose_slide(deck, title, section, points)
    deck.save(REPORTS / "信用卡異常偵測成果.pptx")


def add(parent, tag, **attributes):
    return etree.SubElement(parent, f"{{{W}}}{tag}",
                            {f"{{{W}}}{key}": str(value) for key, value in attributes.items()})


def paragraph(parent, text, size=23, bold=False, keep=False):
    p = add(parent, "p")
    props = add(p, "pPr")
    if keep:
        add(props, "keepNext")
    add(props, "spacing", after=110, line=270, lineRule="auto")
    run = add(p, "r")
    formatting = add(run, "rPr")
    add(formatting, "rFonts", ascii=FONT, hAnsi=FONT, eastAsia=FONT)
    if bold:
        add(formatting, "b")
    add(formatting, "color", val="15354E" if bold else "142231")
    add(formatting, "sz", val=size)
    add(run, "t").text = str(text)


def word_table(parent, headers, rows, widths):
    table = add(parent, "tbl")
    properties = add(table, "tblPr")
    add(properties, "tblW", w=sum(widths), type="dxa")
    borders = add(properties, "tblBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        add(borders, edge, val="single", sz=5, color="D3DEEB")
    grid = add(table, "tblGrid")
    for width in widths:
        add(grid, "gridCol", w=width)
    for index, row in enumerate([headers, *rows]):
        tr = add(table, "tr")
        row_props = add(tr, "trPr")
        add(row_props, "cantSplit")
        if index == 0:
            add(row_props, "tblHeader")
        for value, width in zip(row, widths, strict=True):
            cell = add(tr, "tc")
            cell_props = add(cell, "tcPr")
            add(cell_props, "tcW", w=width, type="dxa")
            if index == 0:
                add(cell_props, "shd", fill="DDEBF5")
            paragraph(cell, value, 19, index == 0)


def word_report(stats, data, winner):
    document = etree.Element(f"{{{W}}}document", nsmap={"w": W})
    body = add(document, "body")
    paragraph(body, "信用卡異常偵測專案報告", 48, True, True)
    paragraph(body, "A888168 ｜ 2026-12-30 ｜ OpenAI Codex", 24)
    sections = [
        ("摘要", f"使用目錄下的 creditcard.csv 建立有監督的異常分類，完成 30 組基準、6 組降維實驗。"
         f"驗證 AP 最高配方是 {winner.classifier} ＋ {winner.sampler}，驗證 AP {fmt(winner.validation_ap)}，"
         f"獨立測試 AP {fmt(winner.test_ap)}。"),
        ("資料與切分", f"資料共 {stats['dataset']['rows']:,} 筆，{stats['dataset']['fraud']} 筆為異常。"
         f"以全部 30 個輸入特徵分組，分層切成訓練、驗證與測試。"
         f"分別有 {stats['training']['fraud']}、{stats['validation']['fraud']}、{stats['test']['fraud']} 筆異常。"
         f"訓練使用全部 {stats['fit']['fraud']} 筆異常及 35,000 筆固定抽樣的正常交易。"),
        ("實驗設計", "標準化與重抽樣僅用訓練分割建立。每個分類器比較 Original、SMOTE、ADASYN，"
         "兩個合成抽樣方法以異常與正常個數比約 0.20 為目標。選驗證 AP 前兩組配方，各進行 PCA、"
         "t-SNE 與 UMAP。PCA 保留 12 維。t-SNE 使用 2 維錨點嵌入加 KNN 外推。"
         f"UMAP 使用 8 維，實際實作為 {stats['umap_backend']}。"),
        ("評估與選擇", "AP 衡量異常排序，ROC AUC 用於補充。分數門檻由驗證集最大 F1 選定。"
         "測試前依驗證 AP 選模型，並保留獨立測試的樣本比例。"),
        ("獨立測試結果", f"選定門檻 {fmt(winner.threshold)}。ROC AUC {fmt(winner.test_roc_auc)}，"
         f"Precision {percent(winner.test_precision)}，Recall {percent(winner.test_recall)}，"
         f"F1 {fmt(winner.test_f1)}。混淆矩陣為 TN {winner.test_tn:,}、FP {winner.test_fp}、"
         f"FN {winner.test_fn}、TP {winner.test_tp}。"),
        ("比較與觀察", "三種降維在本次參數設定下的最佳驗證 AP 均低於原特徵模型。"
         "測試集上個別配方可能有較高的單一指標。模型選擇仍以事先設定的驗證 AP 為準。"),
        ("網站、API 與部署", "本機 Gradio 提供 30 個數值欄位，FastAPI 提供 /features、/health、"
         "/predict 和 /docs。Docker 封裝服務與模型。三平台使用 deploy/build_site.py 產生入口，"
         "並連至可公開存取的 HTTPS Python 服務。操作方式見 deploy/DEPLOY.md。"),
        ("限制", "單次分割與單一來源的結果尚未驗證跨時段適用性。抽樣與降維使用固定設定。"
         "異常分數未校準為真實詐欺機率。實際作業可用後續資料確認門檻對作業量的影響。"),
    ]
    for heading, text in sections:
        paragraph(body, heading, 32, True, True)
        paragraph(body, text)
    paragraph(body, "完整實驗指標", 32, True, True)
    paragraph(body, "下表依執行順序列出全部 36 組。更多欄位見 results/leaderboard.csv。")
    rows = [[r.reduction, r.classifier, r.sampler, fmt(r.validation_ap), fmt(r.test_ap),
             fmt(r.test_f1)] for r in data.itertuples()]
    word_table(body, ["降維", "分類器", "抽樣", "驗證 AP", "測試 AP", "測試 F1"], rows,
               [1000, 2850, 1200, 1300, 1300, 1300])
    section = add(body, "sectPr")
    add(section, "pgSz", w=11906, h=16838)
    add(section, "pgMar", top=1080, bottom=1080, left=1080, right=1080,
        header=480, footer=480, gutter=0)
    types = etree.Element(f"{{{CT}}}Types", nsmap={None: CT})
    etree.SubElement(types, f"{{{CT}}}Default", Extension="rels",
                     ContentType="application/vnd.openxmlformats-package.relationships+xml")
    etree.SubElement(types, f"{{{CT}}}Default", Extension="xml", ContentType="application/xml")
    etree.SubElement(types, f"{{{CT}}}Override", PartName="/word/document.xml",
                     ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml")
    relationships = etree.Element(f"{{{REL}}}Relationships", nsmap={None: REL})
    etree.SubElement(relationships, f"{{{REL}}}Relationship", Id="rId1", Target="word/document.xml",
                     Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument")
    with ZipFile(REPORTS / "信用卡異常偵測專案報告.docx", "w", ZIP_DEFLATED) as archive:
        for path, node in {"[Content_Types].xml": types, "_rels/.rels": relationships,
                           "word/document.xml": document}.items():
            archive.writestr(path, etree.tostring(node, encoding="UTF-8", xml_declaration=True))


if __name__ == "__main__":
    stats = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    data = pd.read_csv(RESULTS / "leaderboard.csv", keep_default_na=False)
    choice = stats["winner"]
    winner = data[(data.classifier == choice["classifier"]) & (data.sampler == choice["sampler"])
                  & (data.reduction == choice["reduction"])].iloc[0]
    REPORTS.mkdir(exist_ok=True)
    presentation(stats, data, winner)
    word_report(stats, data, winner)

