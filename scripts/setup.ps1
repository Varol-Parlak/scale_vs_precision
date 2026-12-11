param([string]$Models = 'D:\scale_vs_precision\models', [string]$Python = '3.12')
$ErrorActionPreference = 'Stop'
$env:SCALE_MODELS = $Models
$env:UV_CACHE_DIR = Join-Path $Models 'uv-cache'
$venv = Join-Path $Models 'venv'
$runner = Join-Path $venv 'Scripts\python.exe'
if (!(Test-Path -LiteralPath $runner)) {
    uv venv --python $Python $venv
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
uv pip install --python $runner torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE) { exit $LASTEXITCODE }
uv pip install --python $runner -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
foreach ($step in 'download', 'convert') {
    & $runner (Join-Path $PSScriptRoot 'prepare.py') $step
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
