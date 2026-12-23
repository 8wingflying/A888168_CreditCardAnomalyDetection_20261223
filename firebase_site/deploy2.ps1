# One-click Firebase Hosting Deployment Script
# Project Display Name: A888168-CCAnomaly-20261223 (Firebase 顯示名稱建議 <= 30 字元)
# Project ID          : a888168-cc-anomaly-20261223

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$projectId = "a888168-cc-anomaly-20261223"
$displayName = "A888168-CCAnomaly-20261223"

Write-Host "=== 1. 檢查 Firebase 登入狀態 ===" -ForegroundColor Cyan
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$loginOut = firebase login:list --json 2>$null | Out-String
$ErrorActionPreference = $prevPref

if ($loginOut -match "No authorized accounts") {
    Write-Host "尚未登入 Firebase，即將開啟瀏覽器完成 Google 登入..." -ForegroundColor Yellow
    firebase login
}

Write-Host "`n=== 2. 確認或建立 Firebase 專案 ($projectId) ===" -ForegroundColor Cyan
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$projects = firebase projects:list --json 2>$null | Out-String
$ErrorActionPreference = $prevPref

if ($projects -notmatch $projectId) {
    Write-Host "建立新 Firebase 專案：$projectId（顯示名稱：$displayName）..." -ForegroundColor Yellow
    firebase projects:create $projectId --display-name "$displayName"
} else {
    Write-Host "專案 $projectId 已存在，略過建立。" -ForegroundColor Green
}

Write-Host "`n=== 3. 佈署至 Firebase Hosting ===" -ForegroundColor Cyan
firebase deploy --only hosting --project $projectId

Write-Host "`n✅ 佈署完成！網站網址：https://$projectId.web.app" -ForegroundColor Green
