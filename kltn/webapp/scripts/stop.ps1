# Tat dung cac tien trinh do start.ps1 bat.
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Py = Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "Chua cai dat."; exit 1 }
& $Py (Join-Path $PSScriptRoot "lact.py") stop
exit $LASTEXITCODE
