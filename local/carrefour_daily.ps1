# Daily Carrefour collection on Guy's PC (prices.carrefour.co.il does not answer GitHub's servers).
# Runs the repository's own collector for Carrefour only and uploads only Carrefour's files, so it never
# conflicts with the daily GitHub run. Log: %LOCALAPPDATA%\food-price-tracker-carrefour.log
$Dir = Split-Path -Parent $PSScriptRoot
$Log = Join-Path $env:LOCALAPPDATA "food-price-tracker-carrefour.log"
$env:PYTHONUTF8 = "1"
Start-Transcript -Path $Log -Append | Out-Null
try {
    Set-Location $Dir
    git pull --rebase --autostash --quiet origin main
    py -3 collector/collect.py --mode daily --chains carrefour
    if ($LASTEXITCODE -ne 0) { throw "collector failed (exit $LASTEXITCODE)" }
    foreach ($p in @("data/prices/*_carrefour.csv", "data/latest_carrefour.json", "data/discover/carrefour_promo_debug.json", "data/wide/items_carrefour.csv")) {
        git add -- $p 2>$null
    }
    Get-ChildItem data/wide -Recurse -Filter "*_carrefour.csv.gz" | ForEach-Object { git add $_.FullName }
    git diff --cached --quiet
    if ($LASTEXITCODE -ne 0) {
        git commit --quiet -m "collect carrefour (PC) $(Get-Date -Format 'yyyy-MM-ddTHH:mm')"
        foreach ($i in 1..4) {
            git pull --rebase --autostash --quiet origin main
            git push --quiet origin HEAD:main
            if ($LASTEXITCODE -eq 0) { Write-Host "uploaded"; break }
            Start-Sleep -Seconds (15 * $i)
        }
    } else { Write-Host "nothing new" }
} catch {
    Write-Host "FAILED: $_"
} finally {
    Stop-Transcript | Out-Null
}
