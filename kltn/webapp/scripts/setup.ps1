# Cai dat LA-CT Web tren Windows. Chay lai nhieu lan khong hong.
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# DataDir: thu muc chua demo-data.zip, demo-slices-100.zip va ngrok.txt
# Tep nay chi dung ky tu ASCII: PowerShell 5.1 doc sai tieng Viet co dau khi tep khong co BOM.
param([string]$DataDir = (Join-Path $HOME "Downloads\KLTN"))

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$App = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $App ".venv\Scripts\python.exe"

function Invoke-Step([string]$Title, [scriptblock]$Command) {
    Write-Host "== $Title"
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Loi o buoc: $Title" }
}

if (-not (Test-Path $Py)) {
    Invoke-Step "Tao moi truong Python 3.12 rieng" { py -3.12 -m venv (Join-Path $App ".venv") }
}
Invoke-Step "Cap nhat pip" { & $Py -m pip install --quiet --upgrade pip }
Invoke-Step "Cai torch ban cu128 (khoang 3 GB o lan dau)" {
    & $Py -m pip install --quiet "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" --index-url https://download.pytorch.org/whl/cu128
}
Invoke-Step "Cai cac goi con lai" {
    & $Py -m pip install --quiet -r (Join-Path $App "requirements-web.txt") -r (Join-Path $App "requirements-worker.txt") -r (Join-Path $App "requirements-dev.txt")
}
# ASTRA va ODL khai bao phu thuoc qua rong nen phai cai rieng, khong keo theo goi khac
Invoke-Step "Cai ASTRA va ODL" { & $Py -m pip install --quiet --no-deps "astra-toolbox==2.3.0" "odl==0.8.3" }
Invoke-Step "Chuan bi du lieu, database, ngrok" { & $Py (Join-Path $PSScriptRoot "lact.py") prepare --data-dir $DataDir }
Write-Host "Xong. Bat app bang: scripts\start.ps1"
