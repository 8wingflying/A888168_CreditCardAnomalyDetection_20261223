# 信用卡異常偵測

學號 A888168 · 2026-12-30 · OpenAI Codex

本專案使用目錄中的 `creditcard.csv` 訓練二元分類模型。以 10 種分類器乘上 3 種重抽樣條件進行 30 組比較，另將驗證集排序前兩名的配方搭配 PCA、t-SNE 與 UMAP 進行 6 組進階測試。

## 執行

```powershell
python train.py
$env:GRADIO_ANALYTICS_ENABLED = 'False'
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Gradio 表單在 `/gradio/`，Swagger 在 `/docs`，欄位順序在 `GET /features`。向 `POST /predict` 傳入 `{"features":[...]}`，陣列內依序放 Time、V1 至 V28、Amount 共 30 個有限數值。分數達該模型門檻時，`flagged` 為 true。

```powershell
$body = @{features = @(0.0) * 30} | ConvertTo-Json -Compress
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
python make_reports.py
```

- 演算法與研究流程見 [algorithms/01-演算法.md](algorithms/01-演算法.md)。
- 套件見 [algorithms/02-所需套件.md](algorithms/02-所需套件.md) 與 [本機套件盤點.md](本機套件盤點.md)。
- 36 組指標見 [results/leaderboard.csv](results/leaderboard.csv)，分割統計與 PR 座標見 [results/summary.json](results/summary.json)。
- 平台部署見 [deploy/DEPLOY.md](deploy/DEPLOY.md)。

