# 三平台部署

專案顯示名稱為 `A888168_CreditCardAnomalyDetection_20261230_OpenAICodex`。如供應商的識別碼只允許小寫英數及連字號，使用符合該供應商長度限制的別名，像 `a888168-creditcard-20261230`，網頁標題保留完整名稱。

## Gradio Lite 瀏覽器版

原始特徵的 Random Forest 可直接轉出成靜態 Gradio Lite 網站。預測在使用者瀏覽器中執行，保留原模型的標準化參數、樹與門檻。此頁用同一組靜態檔案發布到三個平台。FastAPI 獨立部署於 Python 主機。

~~~powershell
python deploy/build_lite.py
~~~

輸出為 deploy/site/index.html。首次載入需要從 CDN 取得 Gradio Lite 與 Pyodide。若要使用伺服器版 Gradio 入口，可改用 deploy/build_site.py 並指定後端。 [Gradio Lite 文件](https://gradio.app/4.44.1/guides/gradio-lite)

## Python 服務

於具備 Docker 的環境執行以下指令。需先完成訓練並保留 `results/model.joblib`。容器內含 FastAPI、Gradio 和模型。Docker 相依版本以本機選出的 Random Forest／SMOTE 配方為準；若重訓後選中套件版 UMAP，請補上相符的 umap-learn 版本。

```powershell
docker build -t creditcard-anomaly .
docker run --rm -p 8080:8080 creditcard-anomaly
```

將此容器部署到可公開存取的 HTTPS Python 主機。若使用 Firebase 配套的 Cloud Run，可在有 Cloud Billing 的專案中使用 `gcloud run deploy`。外部驗證 `/health`、`/gradio/` 與 `/predict` 都有效後，再產生靜態入口。 [Firebase × Cloud Run](https://firebase.google.com/docs/hosting/cloud-run)

```powershell
python deploy/build_site.py --backend https://your-python-service.example
```

## Firebase Hosting

使用現有 Firebase 專案與 Hosting 網站 ID。單站部署如下。

```powershell
firebase deploy --only hosting --project YOUR_FIREBASE_PROJECT_ID
```

## Cloudflare Pages

以 Direct Upload 部署 `deploy/site`。新專案可先執行 `wrangler pages project create a888168-creditcard-20261230`。 [Cloudflare Pages Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/)

```powershell
wrangler pages deploy deploy/site --project-name=a888168-creditcard-20261230 --branch=main
```

## GitHub Pages

把 `deploy/site` 的產出放到所選的發布分支。專屬 repo 備妥後，可於 Settings → Pages 選該分支根目錄為發布來源；有其他專案的 repo 應把此站放入自己的子目錄。GitHub Pages 提供靜態入口，Gradio 與 FastAPI 在前述 HTTPS Python 主機執行。 [建立 GitHub Pages 網站](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site)

## 驗收

逐一開啟三站網址，確認完整頁面標題、Gradio 表單、API 文件連結與實際預測結果。檢查公網站台與 API 的 HTTPS。輸入資料採用資料集的特徵格式。

