# One-time setup of the Carrefour collection on a Windows PC in Israel.
# Run in PowerShell:  irm https://raw.githubusercontent.com/gbo1381/food-price-tracker/main/local/setup.ps1 | iex
# It installs Git and Python (if missing), copies the repository to C:\food-price-tracker, installs the
# Python packages, and schedules carrefour_daily.ps1 every day at 08:30 and at log-on (a missed run
# starts as soon as the PC is on). It then runs once: Git opens a browser to sign in to GitHub the first
# time it uploads; after that it is silent.
$ErrorActionPreference = "Stop"
$Dir = "C:\food-price-tracker"

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Installing Git..."
    winget install -e --id Git.Git --silent --accept-source-agreements --accept-package-agreements
    Refresh-Path
}
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Write-Host "Installing Python..."
    winget install -e --id Python.Python.3.12 --silent --accept-source-agreements --accept-package-agreements
    Refresh-Path
}

if (-not (Test-Path "$Dir\.git")) {
    git clone https://github.com/gbo1381/food-price-tracker.git $Dir
}
git -C $Dir config user.name "carrefour-pc"
git -C $Dir config user.email "carrefour-pc@users.noreply.github.com"

Write-Host "Installing Python packages..."
py -3 -m pip install --quiet --user requests lxml pandas

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Dir\local\carrefour_daily.ps1`""
$triggers = @((New-ScheduledTaskTrigger -Daily -At "08:30"), (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME))
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName "food-price-tracker Carrefour" -Action $action -Trigger $triggers -Settings $settings -Force | Out-Null
Write-Host "Scheduled task 'food-price-tracker Carrefour' created (daily 08:30 and at log-on)."

Write-Host "First run now (a browser window may ask you to sign in to GitHub)..."
& "$Dir\local\carrefour_daily.ps1"
