param(
    [Parameter(Mandatory=$true)][string]$InputVideo,
    [Parameter(Mandatory=$true)][string[]]$TargetReference,
    [Parameter(Mandatory=$true)][string]$OutputVideo,
    [double]$Threshold = 0.4,
    [double]$Seconds = 0,
    [switch]$FaceOnly,
    [switch]$AnimatedFace,
    [string]$Reference = '',
    [string]$HeadMask = ''
)
$ErrorActionPreference = 'Stop'
if (-not $Reference) { $Reference = Join-Path $PSScriptRoot 'snape_reference.jpg' }
if (-not $HeadMask) { $HeadMask = Join-Path $PSScriptRoot 'snape_head_mask.png' }
$Python = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw 'GPU environment not found.' }
if (-not $env:SWAP_CUDA_DLL_DIR) {
    $env:SWAP_CUDA_DLL_DIR = 'N:\Comfy-Desktop\ComfyUI-Installs\FromGrock\ComfyUI\.venv\Lib\site-packages\torch\lib'
}
if (-not (Test-Path -LiteralPath $env:SWAP_CUDA_DLL_DIR)) { throw 'Set SWAP_CUDA_DLL_DIR to compatible CUDA 13 and cuDNN 9 DLL directory.' }
$Arguments = @("$PSScriptRoot\swap_video.py", '--cuda', '--input', $InputVideo,
               '--reference', $Reference, '--output', $OutputVideo,
               '--threshold', $Threshold.ToString([Globalization.CultureInfo]::InvariantCulture))
foreach ($Target in $TargetReference) { $Arguments += @('--target-reference', $Target) }
if (-not $FaceOnly) { $Arguments += @('--head-mask', $HeadMask) }
if ($AnimatedFace) { $Arguments += @('--head-style', 'animated') }
if ($Seconds -gt 0) { $Arguments += @('--seconds', $Seconds.ToString([Globalization.CultureInfo]::InvariantCulture)) }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Processing failed: $LASTEXITCODE" }
