# Set up a working copy: virtual environment, install, checks, tests, demo.
# Usage, from the repository root, in PowerShell:
#     .\scripts\bootstrap.ps1
# If PowerShell refuses to run scripts, run this once in the same window:
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Step {
    param([string]$Title, [scriptblock]$Command)
    Write-Host "== $Title"
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Step failed: $Title" -ForegroundColor Red
        exit 1
    }
}

# Find a Python 3.11 or later: the "py" launcher first, then "python".
$python = $null
foreach ($candidate in @(@("py", "-3"), @("python"))) {
    $exe = $candidate[0]
    if ($candidate.Length -gt 1) { $extra = @($candidate[1..($candidate.Length - 1)]) } else { $extra = @() }
    if (Get-Command $exe -ErrorAction SilentlyContinue) {
        # No stderr redirection here: with ErrorActionPreference = Stop, Windows
        # PowerShell 5.1 turns redirected stderr of a program into a fatal error.
        & $exe @extra -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
        if ($LASTEXITCODE -eq 0) {
            $python = $candidate
            break
        }
    }
}
if ($null -eq $python) {
    Write-Host "Python 3.11 or later was not found." -ForegroundColor Red
    Write-Host "Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this script again."
    exit 1
}
$pythonExe = $python[0]
if ($python.Length -gt 1) { $pythonArgs = @($python[1..($python.Length - 1)]) } else { $pythonArgs = @() }

if (-not (Test-Path ".venv")) {
    Invoke-Step "1/5 virtual environment (.venv)" { & $pythonExe @pythonArgs -m venv .venv }
} else {
    Write-Host "== 1/5 virtual environment (.venv) already exists"
}
$venvPython = Join-Path ".venv" "Scripts\python.exe"
$neurovisnn = Join-Path ".venv" "Scripts\neurovisnn.exe"

Invoke-Step "2/5 install: pip" { & $venvPython -m pip install --quiet --upgrade pip }
Invoke-Step "2/5 install: neurovisnn (core, video, NIR, development tools)" {
    & $venvPython -m pip install --quiet -e ".[dev,video,nir]"
}
Invoke-Step "3/5 check the installation" { & $neurovisnn doctor }
Invoke-Step "4/5 tests" { & $venvPython -m pytest -q }
Invoke-Step "5/5 demo" { & $neurovisnn demo -o out/demo }

Write-Host ""
Write-Host "Done. Open out\demo\video.mp4" -ForegroundColor Green
Write-Host "Next time, activate the environment with:  .venv\Scripts\Activate.ps1"
