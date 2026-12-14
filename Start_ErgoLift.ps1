[CmdletBinding()]
param(
    [string]$Python = $env:ERGOLIFT_PYTHON,
    [ValidateRange(1,65535)][int]$Port = 8501,
    [switch]$Headless
)
$ErrorActionPreference = 'Stop'
if (-not $Python) { $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Set ERGOLIFT_PYTHON to the Python executable or create .venv. See README.md.'
}
$Python = (Resolve-Path -LiteralPath $Python).Path
Push-Location -LiteralPath $PSScriptRoot
try {
    $flags = @('--server.port', "$Port", '--server.address', '127.0.0.1', '--browser.gatherUsageStats', 'false')
    if ($Headless) { $flags += @('--server.headless', 'true') }
    & $Python -B -m streamlit run src/demo_app_final.py --theme.base light --theme.primaryColor '#287a4d' --theme.backgroundColor '#f4f8f3' --theme.secondaryBackgroundColor '#e6f0e5' --theme.textColor '#17382e' --server.maxUploadSize 1024 --server.maxMessageSize 1024 --client.toolbarMode minimal @flags
    if ($LASTEXITCODE -ne 0) { throw "Streamlit exited with code $LASTEXITCODE" }
} finally { Pop-Location }
