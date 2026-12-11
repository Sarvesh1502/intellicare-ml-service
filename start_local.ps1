$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path '.venv\Scripts\python.exe')) {
  py -3.12 -m venv .venv
  if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 venv creation failed. Install Python 3.12 and retry.' }
}
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
Write-Host 'Starting IntelliCare ML API at http://127.0.0.1:8000'
Write-Host 'Health: http://127.0.0.1:8000/health | Docs: http://127.0.0.1:8000/docs'
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
