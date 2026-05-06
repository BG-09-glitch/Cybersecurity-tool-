# Run Log Anomaly Detector (no PATH needed)
$ErrorActionPreference = "Stop"
$python = "C:\Program Files\Python314\python.exe"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

if (-not (Test-Path $python)) {
    Write-Host "Python not found at $python" -ForegroundColor Red
    Write-Host "Install Python from https://www.python.org/downloads/ and add to PATH, or update the path in this script." -ForegroundColor Yellow
    exit 1
}

& $python app.py
