# Bat LA-CT Web tai http://127.0.0.1:8080. Them -Public de mo ra Internet qua ngrok.
param([switch]$Public, [switch]$NoBrowser)

$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Py = Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "Chua cai dat. Chay scripts\setup.ps1 truoc."; exit 1 }
$Options = @()
if ($Public) { $Options += "--public" }
if ($NoBrowser) { $Options += "--no-browser" }
& $Py (Join-Path $PSScriptRoot "lact.py") start @Options
exit $LASTEXITCODE
