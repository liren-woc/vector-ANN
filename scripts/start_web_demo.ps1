$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Python virtual environment not found: .venv"
}

$env:PYTHONPATH = $projectRoot
& ".\.venv\Scripts\python.exe" -m uvicorn app.web_demo:app --host 127.0.0.1 --port 8000
