# Credit Card Fraud / Anomaly Detection — 30 Models Benchmark

> 🌐 **線上互動網站（GitHub Pages）**：https://8wingflying.github.io/A888168_CreditCardAnomalyDetection_20261223/

本專案以 **Kaggle Credit Card Fraud Detection (`creditcard.csv`)** 資料集（284,807 筆交易、詐欺異常比例僅 `0.1727%`）為基礎，系統性比較 **10 種主流分類演算法 × 3 種取樣策略（`Original` / `SMOTE` / `ADASYN`）＝ 30 支異常偵測模型**。

全程嚴格防資料洩漏（Zero Data Leakage）：先 80/20 分層切分 Train/Test，僅於訓練集擬合 `StandardScaler` 並執行 `SMOTE` / `ADASYN`，全部 30 支模型統一於未經變動之 56,962 筆真實不平衡測試集（含 98 筆真實詐欺）上評估。

---

## 核心成果（Top 5 模型，依 PR-AUC 排序）

| 排名 | 演算法 | 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | TP / FP / FN |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | **CatBoost** | `Original` | **0.8783** | 0.9802 | 0.8729 | 0.9518 | 0.8061 | 79 / 4 / 19 |
| 2 | **ExtraTrees** | `Original` | **0.8718** | 0.9763 | **0.8852** | **0.9529** | 0.8265 | 81 / 4 / 17 |
| 3 | **RandomForest** | `Original` | **0.8692** | 0.9755 | 0.8619 | 0.9398 | 0.7959 | 78 / 5 / 20 |
| 4 | **ExtraTrees** | `SMOTE` | **0.8603** | **0.9869** | 0.7257 | 0.6187 | 0.8776 | 86 / 53 / 12 |
| 5 | **XGBoost** | `SMOTE` | **0.8595** | 0.9791 | 0.6914 | 0.5793 | 0.8571 | 84 / 61 / 14 |

![PR-AUC Comparison](charts/01_pr_auc_comparison.png)

---

## 專案目錄結構

```text
.
├── anomaly_detection_30models.py      # 完整 30 模型批次訓練、評估與圖表產生主程式
├── app.py                             # Gradio 本機互動分析與即時詐欺推論網站
├── results_30models.csv               # 30 支模型完整評估指標原始數據表
├── AnomalyDetection_Report.md         # 完整分析報告（含 30 模型排行榜與圖表解讀）
├── AnomalyDetection_30Models.pptx     # 16:9 專案分析重點簡報（12 頁）
├── charts/                            # 4 張視覺化分析圖表（PR-AUC、熱力圖、取樣影響、PR/ROC 曲線）
├── algorithms/                        # 10 種演算法精簡說明與程式碼索引（含 README.md）
├── models_30/                         # 30 支獨立模型（30 份 .md 說明 + 30 支獨立 .py 腳本 + README.md）
├── firebase_site/                     # Firebase Hosting 靜態網站與一鍵佈署腳本（deploy.ps1）
├── cloudflare_site/                   # Cloudflare Pages 靜態網站與 Tunnel 腳本（deploy_cloudflare.ps1）
└── docs/                              # GitHub Pages 線上靜態網站（main 分支 /docs）
```

### 快速瀏覽入口
- 完整 30 模型分析報告：[AnomalyDetection_Report.md](AnomalyDetection_Report.md)
- 10 種演算法精簡講義：[algorithms/README.md](algorithms/README.md)
- 30 支獨立模型與腳本：[models_30/README.md](models_30/README.md)

---

## 環境安裝與執行方式

1. **安裝相依套件**：
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn xgboost lightgbm catboost matplotlib
   ```
2. **準備資料集**：
   - 因 `creditcard.csv`（143.84 MB）超過 GitHub 單檔 100 MB 上限，未直接納入儲存庫。
   - 請從 [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) 下載 `creditcard.csv` 並放至專案根目錄。
3. **執行完整 30 模型基準測試**：
   ```bash
   python anomaly_detection_30models.py
   ```
4. **或執行單一獨立模型**：
   ```bash
   cd models_30
   python 09_Original_CatBoost.py
   ```
5. **啟動 Gradio 互動網站**：
   ```bash
   pip install gradio plotly
   python app.py
   ```
6. **佈署至 Firebase Hosting 或 Cloudflare Pages**：
   - Firebase Hosting：`cd firebase_site` → `.\deploy.ps1`
   - Cloudflare Pages：`cd cloudflare_site` → `.\deploy_cloudflare.ps1`
   - Cloudflare Quick Tunnel（免登入公開本機 Gradio）：`cd cloudflare_site` → `.\start_gradio_tunnel.ps1`
