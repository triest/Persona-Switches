param(
    [string]$Python = 'N:\Comfy-Desktop\ComfyUI-Installs\FromGrock\ComfyUI\.venv\Scripts\python.exe'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path '.venv-gpu\Scripts\python.exe')) {
    & $Python -m venv .venv-gpu
    if ($LASTEXITCODE -ne 0) { throw 'GPU venv creation failed' }
}
& .\.venv-gpu\Scripts\python.exe -m pip install --index-url https://pypi.org/simple `
    'numpy>=2,<3' 'opencv-python==4.12.0.88' 'onnx>=1.19,<1.21' 'onnxruntime-gpu==1.27.0'
if ($LASTEXITCODE -ne 0) { throw 'GPU package installation failed' }
Write-Output 'GPU environment ready. Models are shared with setup.ps1.'
