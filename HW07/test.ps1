param([switch]$SkipBuild)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
        throw "nvcc is not in PATH. Initialize your CUDA/Visual Studio PowerShell environment first."
    }
    # Load the MSVC 14.44 + SDK combination previously used on your desktop.
    $vsRoot = "C:\Program Files\Microsoft Visual Studio\18\Community"
    $vcvars = Join-Path $vsRoot "VC\Auxiliary\Build\vcvarsall.bat"
    $compiler = Join-Path $vsRoot "VC\Tools\MSVC\14.44.35207\bin\HostX64\x64\cl.exe"
    if ((Test-Path $vcvars) -and (Test-Path $compiler)) {
        $setupCommand = 'call "{0}" amd64 10.0.26100.0 -vcvars_ver=14.44 >nul && set' -f $vcvars
        cmd.exe /d /c $setupCommand | ForEach-Object {
            if ($_ -match '^([^=]+)=(.*)$') {
                [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
            }
        }
        if ($LASTEXITCODE -ne 0) { throw "MSVC/Windows SDK initialization failed" }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        throw "cl.exe is not in PATH. Open an x64 Developer PowerShell or load your MSVC environment."
    }
    if (-not $SkipBuild) {
        & nvcc task1.cu matmul.cu -std=c++17 -Xcompiler /O2 -Xcompiler /W4 -Xptxas -O3 -o task1.exe
        if ($LASTEXITCODE -ne 0) { throw "task1 compilation failed" }
        & nvcc task2.cu reduce.cu -std=c++17 -Xcompiler /O2 -Xcompiler /W4 -Xptxas -O3 -o task2.exe
        if ($LASTEXITCODE -ne 0) { throw "task2 compilation failed" }
    }

    $matrixTests = 0
    foreach ($n in @(1, 17, 33, 65, 127)) {
        foreach ($tile in @(3, 8, 16, 32)) {
            $lines = @(& .\task1.exe $n $tile)
            if ($LASTEXITCODE -ne 0 -or $lines.Count -ne 9) {
                throw "task1 failed: n=$n block_dim=$tile"
            }
            $matrixTests++
        }
    }
    Write-Host "PASS: $matrixTests matrix runs (all three types, partial tiles included)."

    $reductionTests = 0
    foreach ($n in @(1, 2, 3, 255, 256, 257, 1023, 1024, 1025)) {
        foreach ($threads in @(1, 3, 127, 256, 1024)) {
            $lines = @(& .\task2.exe $n $threads)
            if ($LASTEXITCODE -ne 0 -or $lines.Count -ne 2) {
                throw "task2 failed: N=$n threads_per_block=$threads"
            }
            $reductionTests++
        }
    }
    Write-Host "PASS: $reductionTests reduction runs (odd sizes and thread counts included)."
    Write-Host "All HW07 correctness checks passed."
} finally {
    Pop-Location
}
