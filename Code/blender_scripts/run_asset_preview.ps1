# Load all P3 assets into one Blender scene and render _asset_preview.png
#
#   .\run_asset_preview.ps1
#   .\run_asset_preview.ps1 -Interactive
#   .\run_asset_preview.ps1 -BlenderExe "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"

param(
    [string]$BlenderExe = "blender",
    [switch]$Interactive
)

$scriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$previewScript = Join-Path $scriptDir "preview_assets.py"

Write-Host "=== Blender asset preview ===" -ForegroundColor Cyan
Write-Host "Blender exe   : $BlenderExe"
Write-Host "Preview script: $previewScript"
Write-Host "Mode          : $(if ($Interactive) { 'GUI' } else { 'headless' })"
Write-Host "Output PNG    : $(Join-Path $scriptDir '_asset_preview.png')"
Write-Host ""

if ($Interactive) {
    & $BlenderExe --python $previewScript
} else {
    & $BlenderExe --background --python $previewScript
}

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n[SUCCESS] Blender exited cleanly." -ForegroundColor Green
} else {
    Write-Host "`n[ERROR] Blender exited with code $LASTEXITCODE." -ForegroundColor Red
}
