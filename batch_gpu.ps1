param(
    [Parameter(Mandatory=$true)][string]$InputFolder,
    [Parameter(Mandatory=$true)][string[]]$TargetReference,
    [Parameter(Mandatory=$true)][string]$OutputFolder,
    [double]$Threshold = 0.4,
    [switch]$FaceOnly,
    [switch]$AnimatedFace
)
$ErrorActionPreference = 'Stop'
$InputPath = (Resolve-Path -LiteralPath $InputFolder).Path
New-Item -ItemType Directory -Force -Path $OutputFolder | Out-Null
$OutputPath = (Resolve-Path -LiteralPath $OutputFolder).Path
if ($InputPath -eq $OutputPath) { throw 'Use a separate output folder.' }
$Videos = Get-ChildItem -LiteralPath $InputPath -File | Where-Object {
    $_.Extension.ToLowerInvariant() -in @('.mp4', '.mkv', '.mov', '.avi', '.webm')
} | Sort-Object Name
foreach ($Video in $Videos) {
    $Output = Join-Path $OutputPath ($Video.BaseName + '_replaced.mp4')
    if (Test-Path -LiteralPath $Output) { Write-Output "Skipping existing $Output"; continue }
    Write-Output "Processing $($Video.Name)"
    & (Join-Path $PSScriptRoot 'run_gpu.ps1') -InputVideo $Video.FullName `
        -TargetReference $TargetReference -OutputVideo $Output -Threshold $Threshold `
        -FaceOnly:$FaceOnly -AnimatedFace:$AnimatedFace
}
