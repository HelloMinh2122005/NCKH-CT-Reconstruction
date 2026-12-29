# Kiem tra nhanh app dang chay. Dung voi dia chi local truoc, roi voi link ngrok.
param([string]$BaseUrl = "http://127.0.0.1:8080")

$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Py = Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "Chua cai dat."; exit 1 }
& $Py (Join-Path $PSScriptRoot "fetch_demo_dicom.py")
if ($LASTEXITCODE -ne 0) { exit 1 }
& $Py (Join-Path $PSScriptRoot "smoke.py") --base-url $BaseUrl
exit $LASTEXITCODE
