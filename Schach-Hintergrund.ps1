param(
    [switch]$NurBrowser,
    [switch]$Testzug,
    [switch]$Trockenlauf
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$endpoint = 'http://127.0.0.1:9222/json/version'

# Beim ersten Start mit -NurBrowser manuell anmelden. Chrome geöffnet lassen;
# während der Automatisierung kann zu anderen Fenstern gewechselt werden.
# Beenden: Strg+C in dieser Skriptkonsole.

$chromePaths = @()
foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:LOCALAPPDATA)) {
    if ($base) {
        $chromePaths += Join-Path $base 'Google\Chrome\Application\chrome.exe'
    }
}
$chrome = $chromePaths | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $chrome) {
    throw 'Chrome wurde nicht gefunden (ProgramFiles, ProgramFiles(x86), LOCALAPPDATA).'
}

$runDir = Join-Path $projectRoot 'runs'
$profileDir = Join-Path $runDir 'chrome-autoplay'
New-Item -ItemType Directory -Path $profileDir -Force | Out-Null

$cdp = $null
try {
    $cdp = Invoke-RestMethod -Uri $endpoint -TimeoutSec 2
}
catch {
    $cdp = $null
}

if ($cdp) {
    if ($cdp.Browser -notmatch '^Chrome/') {
        throw "Port 9222 gehört nicht zu Chrome (Browser: $($cdp.Browser))."
    }
}
else {
    $chromeArgs = @(
        '--remote-debugging-address=127.0.0.1'
        '--remote-debugging-port=9222'
        ('--user-data-dir="{0}"' -f $profileDir)
        '--no-first-run'
        '--no-default-browser-check'
        '--disable-background-timer-throttling'
        '--disable-renderer-backgrounding'
        '--disable-backgrounding-occluded-windows'
        'https://www.chess.com/play/computer'
    )
    # Das separate sichtbare Schachfenster wurde ausdrücklich gewünscht.
    Start-Process -FilePath $chrome -ArgumentList $chromeArgs -WindowStyle Normal

    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    do {
        try {
            $cdp = Invoke-RestMethod -Uri $endpoint -TimeoutSec 2
        }
        catch {
            $cdp = $null
        }
        if ($cdp) {
            if ($cdp.Browser -notmatch '^Chrome/') {
                throw "Port 9222 gehört nicht zu Chrome (Browser: $($cdp.Browser))."
            }
            break
        }
        Start-Sleep -Milliseconds 250
    } while ([DateTime]::UtcNow -lt $deadline)

    if (-not $cdp) {
        throw 'Chrome-CDP unter localhost:9222 wurde nicht innerhalb von 15 Sekunden verfügbar.'
    }
}

if ($NurBrowser) {
    Write-Host 'Chrome ist bereit. Bei Bedarf anmelden; das Browserfenster geöffnet lassen.'
    return
}

$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw "Python-Umgebung fehlt: $python"
}

Set-Location $projectRoot
& $python -B -c 'import websocket'
if ($LASTEXITCODE -ne 0) {
    throw 'Python-Modul websocket fehlt. Installieren mit: .venv\Scripts\python.exe -m pip install websocket-client'
}

$automationArgs = @()
if ($Testzug) {
    $automationArgs += '--once'
}
if ($Trockenlauf) {
    $automationArgs += '--dry-run'
}

& $python -u -B -m Code.autoplay_background @automationArgs
if ($LASTEXITCODE -ne 0) {
    throw "Die Automatisierung wurde mit Fehlercode $LASTEXITCODE beendet."
}
