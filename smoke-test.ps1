$ErrorActionPreference = "Stop"

function Get-FreePort {
    param([int[]]$Candidates)

    foreach ($candidate in $Candidates) {
        $listener = Get-NetTCPConnection -LocalPort $candidate -State Listen -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $listener) {
            return $candidate
        }
    }

    throw "No free port found among: $($Candidates -join ', ')."
}

Write-Host "Checking Docker engine..."
docker version *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Docker Engine is unavailable. Start Docker Desktop or install a Docker-compatible engine, then rerun this script."
}

Set-Location $PSScriptRoot
$existingContainers = docker compose ps --quiet
if ($LASTEXITCODE -ne 0) {
    throw "Could not inspect existing AgriWise containers."
}
if ($existingContainers) {
    throw "AgriWise Compose containers already exist. Stop or remove that stack before running the smoke test."
}

$originalDatabaseUrl = $env:AGRIWISE_DATABASE_URL
$originalBackendPort = $env:AGRIWISE_BACKEND_PORT
$originalFrontendPort = $env:AGRIWISE_FRONTEND_PORT
$originalEnvironment = $env:AGRIWISE_ENV
$originalJwtSecret = $env:AGRIWISE_JWT_SECRET
$backendPort = Get-FreePort @(8000, 18000, 28000)
$frontendPort = Get-FreePort @(5173, 15173, 25173)
$env:AGRIWISE_DATABASE_URL = "sqlite:////tmp/agriwise-smoke-test.sqlite"
$env:AGRIWISE_BACKEND_PORT = "$backendPort"
$env:AGRIWISE_FRONTEND_PORT = "$frontendPort"
$env:AGRIWISE_ENV = "development"
$env:AGRIWISE_JWT_SECRET = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
$backendUrl = "http://127.0.0.1:$backendPort"
$frontendUrl = "http://127.0.0.1:$frontendPort"
$composeAttempted = $false

try {
    $composeAttempted = $true
    docker compose up -d --build
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Compose failed to build or start the services."
    }

    $ready = $false
    for ($attempt = 1; $attempt -le 30; $attempt++) {
        try {
            $health = Invoke-RestMethod -Uri "$backendUrl/api/health/ready" -TimeoutSec 5
            if ($health.status -eq "ready") {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 2
        }
    }

    if (-not $ready) {
        throw "Backend did not become ready within 60 seconds."
    }

    $frontend = Invoke-WebRequest -UseBasicParsing -Uri $frontendUrl -TimeoutSec 10
    if ($frontend.StatusCode -ne 200) {
        throw "Frontend returned HTTP $($frontend.StatusCode)."
    }

    $email = "docker-smoke-$(Get-Random)@example.com"
    $body = @{
        name = "Docker Smoke Farmer"
        email = $email
        password = "DockerSmoke123"
        preferred_language = "en"
    } | ConvertTo-Json

    $registered = Invoke-RestMethod -Method Post `
        -Uri "$backendUrl/api/auth/register" `
        -ContentType "application/json" `
        -Body $body

    $headers = @{ Authorization = "Bearer $($registered.access_token)" }
    $profile = Invoke-RestMethod `
        -Uri "$backendUrl/api/auth/profile" `
        -Headers $headers

    Write-Host "Docker smoke test passed."
    Write-Host "Backend readiness: ready"
    Write-Host "Backend URL: $backendUrl"
    Write-Host "Frontend HTTP: $($frontend.StatusCode) ($frontendUrl)"
    Write-Host "Registered user: $($profile.email)"
} finally {
    try {
        if ($composeAttempted) {
            docker compose down
        }
    } finally {
        if ($null -eq $originalDatabaseUrl) {
            Remove-Item Env:AGRIWISE_DATABASE_URL -ErrorAction SilentlyContinue
        } else {
            $env:AGRIWISE_DATABASE_URL = $originalDatabaseUrl
        }
        if ($null -eq $originalBackendPort) {
            Remove-Item Env:AGRIWISE_BACKEND_PORT -ErrorAction SilentlyContinue
        } else {
            $env:AGRIWISE_BACKEND_PORT = $originalBackendPort
        }
        if ($null -eq $originalFrontendPort) {
            Remove-Item Env:AGRIWISE_FRONTEND_PORT -ErrorAction SilentlyContinue
        } else {
            $env:AGRIWISE_FRONTEND_PORT = $originalFrontendPort
        }
        if ($null -eq $originalEnvironment) {
            Remove-Item Env:AGRIWISE_ENV -ErrorAction SilentlyContinue
        } else {
            $env:AGRIWISE_ENV = $originalEnvironment
        }
        if ($null -eq $originalJwtSecret) {
            Remove-Item Env:AGRIWISE_JWT_SECRET -ErrorAction SilentlyContinue
        } else {
            $env:AGRIWISE_JWT_SECRET = $originalJwtSecret
        }
    }
}
