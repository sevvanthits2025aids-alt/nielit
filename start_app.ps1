param(
    [switch]$NoBrowser,
    [int]$BackendTimeoutSec = 60,
    [int]$FrontendTimeoutSec = 30
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path $RootDir "frontend"
$LogsDir = Join-Path $RootDir "logs"
$BackendUrl = "http://127.0.0.1:5055"
$HealthUrl = "$BackendUrl/health"
$FrontendUrl = "http://localhost:5179"
$BackendLog = Join-Path $LogsDir "backend_5055.log"
$BackendErrLog = Join-Path $LogsDir "backend_5055.err.log"
$FrontendLog = Join-Path $LogsDir "frontend_5179.log"
$FrontendErrLog = Join-Path $LogsDir "frontend_5179.err.log"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

function Get-ListeningPids([int]$Port) {
    try {
        $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        if ($conns) {
            return @($conns | Select-Object -ExpandProperty OwningProcess -Unique)
        }
    } catch {
        # Fall back to netstat parsing below if Get-NetTCPConnection is restricted
    }
    $pids = @()
    $lines = netstat -ano | Select-String ":$Port\s+.*LISTENING\s+(\d+)$"
    foreach ($line in $lines) {
        if ($line.Matches.Count -gt 0) {
            $pids += [int]$line.Matches[0].Groups[1].Value
        }
    }
    return @($pids | Select-Object -Unique)
}

function Test-BackendHealth {
    $response = $null
    $reader = $null
    try {
        $req = [System.Net.HttpWebRequest]::Create($HealthUrl)
        $req.Method = "GET"
        $req.Timeout = 2000
        try {
            $response = $req.GetResponse()
        } catch [System.Net.WebException] {
            $response = $_.Exception.Response
            if (-not $response) { return $null }
        }
        $reader = New-Object System.IO.StreamReader($response.GetResponseStream())
        $body = $reader.ReadToEnd()
        $health = $body | ConvertFrom-Json
        if ($health -and $health.backend_reachable) { return $health }
    } catch {
        return $null
    } finally {
        if ($reader) { $reader.Dispose() }
        if ($response) { $response.Dispose() }
    }
    return $null
}

function Test-FrontendUp {
    try {
        $resp = Invoke-WebRequest -Uri $FrontendUrl -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

Write-Host "=== Industrial AI Workbench Startup ===" -ForegroundColor Cyan
Write-Host "Expected Backend : $BackendUrl"
Write-Host "Expected Frontend: $FrontendUrl"

# Validate prerequisites
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python executable not found in PATH. Activate your virtual environment or install Python."
    exit 1
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    Write-Error "npm.cmd not found in PATH. Install Node.js before launching the frontend."
    exit 1
}
if (-not (Test-Path (Join-Path $RootDir "api.py"))) {
    Write-Error "Missing backend entrypoint: $(Join-Path $RootDir 'api.py')"
    exit 1
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Error "Frontend dependencies missing in '$FrontendDir\node_modules'. Run 'npm install' inside frontend/ first."
    exit 1
}

# 1. Check or start backend on 127.0.0.1:5055
$health = Test-BackendHealth
if ($health) {
    $pids5055 = Get-ListeningPids 5055
    Write-Host "[Backend] Available on $BackendUrl (PID: $($pids5055 -join ', '))" -ForegroundColor Green
} else {
    $conflict5055 = Get-ListeningPids 5055
    if ($conflict5055.Count -gt 0) {
        $procInfo = Get-CimInstance Win32_Process -Filter ("ProcessId = " + ($conflict5055 -join " OR ProcessId = ")) -ErrorAction SilentlyContinue
        $details = ($procInfo | ForEach-Object { '{0}: {1}' -f $_.ProcessId, $_.CommandLine }) -join '; '
        Write-Error ("Port 5055 is already occupied by an unhealthy/unrelated process (PID: $($conflict5055 -join ', ')). Details: $details")
        exit 1
    }

    Write-Host "[Backend] Starting Flask API on $BackendUrl ..."
    $env:HOST = "127.0.0.1"
    $env:PORT = "5055"
    $backendProc = Start-Process -FilePath "python" `
        -ArgumentList "api.py" `
        -WorkingDirectory $RootDir `
        -RedirectStandardOutput $BackendLog `
        -RedirectStandardError $BackendErrLog `
        -WindowStyle Hidden `
        -PassThru

    $deadline = (Get-Date).AddSeconds($BackendTimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if ($backendProc.HasExited) {
            Write-Host "[Backend] Process exited prematurely with code $($backendProc.ExitCode)." -ForegroundColor Red
            if (Test-Path $BackendErrLog) { Get-Content $BackendErrLog -Tail 30 | Write-Host }
            if (Test-Path $BackendLog) { Get-Content $BackendLog -Tail 30 | Write-Host }
            exit 1
        }
        $health = Test-BackendHealth
        if ($health) {
            break
        }
        Start-Sleep -Milliseconds 500
    }

    if (-not $health) {
        Write-Host "[Backend] Timed out waiting for $HealthUrl after $BackendTimeoutSec seconds." -ForegroundColor Red
        if (Test-Path $BackendErrLog) { Get-Content $BackendErrLog -Tail 30 | Write-Host }
        if (Test-Path $BackendLog) { Get-Content $BackendLog -Tail 30 | Write-Host }
        exit 1
    }
    Write-Host "[Backend] Available on $BackendUrl (PID: $($backendProc.Id))" -ForegroundColor Green
}

if (-not $health.ai_service_available) {
    Write-Warning ("Backend is available, but the AI service is unavailable. {0} Check OLLAMA_HOST and start the local Ollama service; models are never downloaded automatically." -f $health.ollama_error)
} else {
    Write-Host "[AI] Ollama reachable and both configured local models are available." -ForegroundColor Green
}

# 2. Check or start frontend on http://localhost:5179
if (Test-FrontendUp) {
    $pids5179 = Get-ListeningPids 5179
    Write-Host "[Frontend] Already running on $FrontendUrl (PID: $($pids5179 -join ', '))" -ForegroundColor Green
} else {
    $conflict5179 = Get-ListeningPids 5179
    if ($conflict5179.Count -gt 0) {
        Write-Error "Port 5179 is occupied by another unresponsive process (PID: $($conflict5179 -join ', '))."
        exit 1
    }

    Write-Host "[Frontend] Starting Vite dev server on $FrontendUrl ..."
    $frontendProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList "run", "dev" `
        -WorkingDirectory $FrontendDir `
        -RedirectStandardOutput $FrontendLog `
        -RedirectStandardError $FrontendErrLog `
        -WindowStyle Hidden `
        -PassThru

    $feDeadline = (Get-Date).AddSeconds($FrontendTimeoutSec)
    $feReady = $false
    while ((Get-Date) -lt $feDeadline) {
        if ($frontendProc.HasExited) {
            Write-Host "[Frontend] Vite exited prematurely with code $($frontendProc.ExitCode)." -ForegroundColor Red
            if (Test-Path $FrontendErrLog) { Get-Content $FrontendErrLog -Tail 30 | Write-Host }
            if (Test-Path $FrontendLog) { Get-Content $FrontendLog -Tail 30 | Write-Host }
            exit 1
        }
        if (Test-FrontendUp) {
            $feReady = $true
            break
        }
        Start-Sleep -Milliseconds 400
    }

    if (-not $feReady) {
        Write-Host "[Frontend] Timed out waiting for $FrontendUrl after $FrontendTimeoutSec seconds." -ForegroundColor Red
        if (Test-Path $FrontendErrLog) { Get-Content $FrontendErrLog -Tail 30 | Write-Host }
        if (Test-Path $FrontendLog) { Get-Content $FrontendLog -Tail 30 | Write-Host }
        exit 1
    }
    Write-Host "[Frontend] Ready on $FrontendUrl (PID: $($frontendProc.Id))" -ForegroundColor Green
}

if (-not $NoBrowser) {
    Write-Host "[Browser] Opening $FrontendUrl ..."
    Start-Process $FrontendUrl
}

Write-Host "Startup complete. Backend: $BackendUrl | Frontend: $FrontendUrl" -ForegroundColor Cyan
