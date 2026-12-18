# Run the Blender load test.
# Usage (from any directory):
#   .\run_blender_test.ps1                          # headless (--background)
#   .\run_blender_test.ps1 -Interactive             # GUI: watch scene, then close Blender when done
#   .\run_blender_test.ps1 -BlenderExe "C:\...\blender.exe"
#   .\run_blender_test.ps1 -Interactive -BlenderExe "C:\...\blender.exe"

param(
    [string]$BlenderExe = "blender",
    [switch]$Interactive
)

$scriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$testScript = Join-Path $scriptDir "test_blender_load.py"

Write-Host "=== Blender load test ===" -ForegroundColor Cyan
Write-Host "Blender exe : $BlenderExe"
Write-Host "Test script : $testScript"
Write-Host "Mode        : $(if ($Interactive) { 'GUI (close Blender when finished)' } else { 'headless' })"
Write-Host ""

if ($Interactive) {
    & $BlenderExe --python $testScript
} else {
    & $BlenderExe --background --python $testScript
}

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n[SUCCESS] Blender exited cleanly." -ForegroundColor Green
} else {
    Write-Host "`n[ERROR] Blender exited with code $LASTEXITCODE." -ForegroundColor Red
}
