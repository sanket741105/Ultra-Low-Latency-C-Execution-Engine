param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$TestOnly,
    [string[]]$BenchArgs = @()
)

$ErrorActionPreference = "Stop"

if (Test-Path "C:\msys64\ucrt64\bin") {
    $env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
}

$BuildDir = Join-Path $PSScriptRoot "build"
if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}
$TmpDir = Join-Path $BuildDir "tmp"
if (-not (Test-Path $TmpDir)) {
    New-Item -ItemType Directory -Path $TmpDir | Out-Null
}
$env:TEMP = $TmpDir
$env:TMP = $TmpDir

$CommonFlags = @(
    "-std=c++20",
    "-I$PSScriptRoot\include",
    "-mavx2",
    "-mfma",
    "-pthread",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wshadow",
    "-Wconversion",
    "-Wsign-conversion"
)

if ($Config -eq "Release") {
    $OptFlags = @("-O3", "-DNDEBUG")
} else {
    $OptFlags = @("-O0", "-g")
}

$TestExe = Join-Path $BuildDir "hft_tests.exe"
$BenchExe = Join-Path $BuildDir "hft_bench.exe"

Write-Host "[build] Compiling tests ($Config)..." -ForegroundColor Cyan
& g++ @CommonFlags @OptFlags "$PSScriptRoot\tests\test_suite.cpp" -o $TestExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[test] Running unit & correctness tests..." -ForegroundColor Cyan
& $TestExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $TestOnly) {
    Write-Host "[build] Compiling benchmark & pipeline runner ($Config)..." -ForegroundColor Cyan
    & g++ @CommonFlags @OptFlags "$PSScriptRoot\src\main.cpp" -o $BenchExe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[run] Launching hft_bench.exe..." -ForegroundColor Cyan
    & $BenchExe @BenchArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
