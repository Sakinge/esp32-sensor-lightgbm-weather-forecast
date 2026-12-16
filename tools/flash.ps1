# ESP32-S3 One-Command Compile & Flash Helper
# Usage:
#   .\tools\flash.ps1 -Port COM4 -Sketch firmware\raincast_terminal
#   .\tools\flash.ps1 -Port COM4 -Sketch firmware\examples\01_serial_check -Monitor
#   .\tools\flash.ps1 -CliPath "C:\path\to\arduino-cli.exe"

param(
    [string]$Port = "COM4",
    [string]$Sketch = "firmware\raincast_terminal",
    [string]$CliPath = "",
    [string]$ConfigPath = "",
    [switch]$Monitor,
    [switch]$SkipCompile
)

$ErrorActionPreference = 'Stop'

# Discover arduino-cli automatically if not passed explicitly
if (-not $CliPath) {
    $cmd = Get-Command arduino-cli -ErrorAction SilentlyContinue
    if ($cmd) {
        $CliPath = $cmd.Source
    } else {
        $candidates = @(
            (Join-Path $PSScriptRoot "arduino-cli\arduino-cli.exe"),
            "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
        )
        foreach ($c in $candidates) {
            if (Test-Path $c) { $CliPath = $c; break }
        }
    }
}

if (-not $CliPath -or -not (Test-Path $CliPath)) {
    throw "arduino-cli not found. Install arduino-cli on PATH or pass -CliPath <path>."
}

$cfgArgs = @()
if ($ConfigPath) {
    if (-not (Test-Path $ConfigPath)) { throw "Config file not found: $ConfigPath" }
    $cfgArgs = @("--config-file", $ConfigPath)
} elseif (Test-Path "$env:USERPROFILE\.arduinoIDE\arduino-cli.yaml") {
    $cfgArgs = @("--config-file", "$env:USERPROFILE\.arduinoIDE\arduino-cli.yaml")
}

# ESP32-S3 N16R8: 16MB Flash + 8MB OPI PSRAM; CDCOnBoot=default routes Serial over USB-UART bridge
$fqbn = 'esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,CDCOnBoot=default,PartitionScheme=app3M_fat9M_16MB,UploadSpeed=921600'

if (Test-Path $Sketch) {
    $sketchPath = (Resolve-Path $Sketch).Path
} else {
    $sketchPath = (Resolve-Path (Join-Path $PSScriptRoot "..\$Sketch")).Path
}

Write-Host "=== Detecting Serial Ports ===" -ForegroundColor Cyan
$ports = & $CliPath @cfgArgs board list 2>&1
$ports | Out-Host

$portText = ($ports | Out-String)
if ($portText -notmatch [regex]::Escape($Port)) {
    Write-Host "`n[!] Board not detected on $Port. Check:" -ForegroundColor Yellow
    Write-Host "    1. USB cable is plugged into the UART/COM port (not USB-OTG)"
    Write-Host "    2. USB cable supports data transfer"
    Write-Host "    3. Serial port $Port is visible in Device Manager"
    exit 1
}

if (-not $SkipCompile) {
    Write-Host "`n=== Compiling $Sketch ===" -ForegroundColor Cyan
    & $CliPath @cfgArgs compile --fqbn $fqbn $sketchPath
    if ($LASTEXITCODE -ne 0) { Write-Host "[X] Compile failed" -ForegroundColor Red; exit 1 }
}

Write-Host "`n=== Uploading to $Port ===" -ForegroundColor Cyan
& $CliPath @cfgArgs upload -p $Port --fqbn $fqbn $sketchPath
if ($LASTEXITCODE -ne 0) {
    Write-Host "[X] Upload failed. Hold BOOT -> tap RST -> release BOOT -> retry." -ForegroundColor Red
    exit 1
}

Write-Host "`n[OK] Flash completed" -ForegroundColor Green

if ($Monitor) {
    Write-Host "`n=== Serial Monitor (Ctrl+C to exit) ===" -ForegroundColor Cyan
    & $CliPath @cfgArgs monitor -p $Port -b 115200 --config baudrate=115200
}
