# Expose local live Python Gradio app (http://127.0.0.1:7860) via Cloudflare Quick Tunnel
# No Cloudflare login required — generates an instant public https://*.trycloudflare.com URL

$ErrorActionPreference = "Stop"
$cf = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
if (-not (Test-Path $cf)) { $cf = "cloudflared" }

Write-Host "=== 檢查本機 Gradio 服務 (http://127.0.0.1:7860) ===" -ForegroundColor Cyan
try {
    $null = Invoke-WebRequest -Uri "http://127.0.0.1:7860" -UseBasicParsing -TimeoutSec 3
    Write-Host "Gradio 服務運行中！" -ForegroundColor Green
} catch {
    Write-Host "本機 Gradio 尚未啟動，請先於另一終端執行: python D:\A888168_AGY\app.py" -ForegroundColor Yellow
    exit 1
}

Write-Host "`n=== 啟動 Cloudflare Quick Tunnel（按 Ctrl+C 可停止）===" -ForegroundColor Cyan
& $cf tunnel --url http://127.0.0.1:7860
