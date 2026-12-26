$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    & python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
}
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $Python -m pip install 'numpy<2' 'opencv-python==4.10.0.84' 'onnxruntime>=1.18,<1.21' 'onnx>=1.16,<1.18'
if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
New-Item -ItemType Directory -Force 'models' | Out-Null
function Receive-ModelFile {
    param([string]$Url, [string]$Destination)
    if (Test-Path -LiteralPath $Destination) { return }
    $Temporary = "$Destination.part"
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Temporary
    Move-Item -LiteralPath $Temporary -Destination $Destination
}
Receive-ModelFile 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip' 'models\buffalo_l.zip'
if (-not (Test-Path 'models\buffalo_l\w600k_r50.onnx')) {
    Expand-Archive -LiteralPath 'models\buffalo_l.zip' -DestinationPath 'models\buffalo_l' -Force
}
& $Python 'download_swap_model.py'
if ($LASTEXITCODE -ne 0) { throw 'InSwapper download failed' }
Receive-ModelFile 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx' 'models\face_detection_yunet_2023mar.onnx'
Write-Output 'Setup complete. Install ffmpeg on PATH if it is missing.'
