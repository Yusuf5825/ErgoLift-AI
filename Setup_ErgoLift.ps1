[CmdletBinding()]
param(
    [ValidateSet("cpu", "cu124")][string]$Device = "cpu",
    [string]$Python = "python",
    [switch]$Research,
    [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"
$root = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $root "Scripts\python.exe"
function Invoke-ErgoPython {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed. No further changes will be made." }
}
if ($CheckOnly) {
    if (Test-Path -LiteralPath $venvPython) { $Python = $venvPython }
    Invoke-ErgoPython $Python @("-B","-m","pip","check")
    Invoke-ErgoPython $Python @("-B",(Join-Path $PSScriptRoot "tests\smoke.py"))
    return
}
if (Test-Path -LiteralPath $root) {
    throw "Existing .venv left untouched. Use -CheckOnly or a new checkout."
}
Get-Command git -ErrorAction Stop | Out-Null
Invoke-ErgoPython $Python @("-I","-c","import sys; sys.exit(0 if sys.version_info[:2] == (3,12) and sys.maxsize > 2**32 else 'Python 3.12 x64 required')")
$requirements = if ($Research) { "requirements-research.txt" } else { "requirements.txt" }
Invoke-ErgoPython $Python @("-I","-m","venv",$root)
Invoke-ErgoPython $venvPython @("-I","-m","pip","--isolated","install","torch==2.6.0","torchvision==0.21.0","--index-url","https://download.pytorch.org/whl/$Device")
Invoke-ErgoPython $venvPython @("-I","-m","pip","--isolated","install","-r",(Join-Path $PSScriptRoot $requirements),"-c",(Join-Path $PSScriptRoot "requirements-torch.txt"))
Invoke-ErgoPython $venvPython @("-I","-m","pip","check")
Invoke-ErgoPython $venvPython @("-B",(Join-Path $PSScriptRoot "tests\smoke.py"))
Write-Host "Environment ready. Run .\Start_ErgoLift.ps1. See README for model files."
