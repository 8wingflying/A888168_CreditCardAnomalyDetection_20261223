# One-click Cloudflare Pages Deployment Script
# Display / Repo Name : A888168_CreditCardAnomalyDetection_20261223
# Cloudflare Project  : a888168-creditcardanomalydetection-20261223

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$projectName = "a888168-creditcardanomalydetection-20261223"

Write-Host "=== 1. 檢查 Cloudflare Wrangler 登入狀態 ===" -ForegroundColor Cyan
$who = wrangler whoami 2>&1 | Out-String
if ($who -match "not authenticated") {
    Write-Host "尚未登入 Cloudflare，即將開啟瀏覽器完成登入..." -ForegroundColor Yellow
    wrangler login
}

Write-Host "`n=== 2. 建立或確認 Cloudflare Pages 專案 ($projectName) ===" -ForegroundColor Cyan
wrangler pages project create $projectName --production-branch main 2>&1 | Out-Host

Write-Host "`n=== 3. 佈署靜態網站至 Cloudflare Pages ===" -ForegroundColor Cyan
wrangler pages deploy ./public --project-name $projectName --branch main

Write-Host "`n✅ 佈署完成！永久網站網址：https://$projectName.pages.dev" -ForegroundColor Green
