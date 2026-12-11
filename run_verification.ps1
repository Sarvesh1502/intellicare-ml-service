# Windows PowerShell, Python 3.12. Creates .venv, installs the PINNED requirements, runs the REAL pytest suite
# (real torch / shap / fastapi - nothing is stubbed) and records genuine passed/failed/skipped counts.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path '.venv\Scripts\python.exe')) {
  py -3.12 -m venv .venv
  if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 venv creation failed. Install Python 3.12 and retry.' }
}
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $py -c "import sys,torch,shap,fastapi,sklearn,numpy,pandas;print('python',sys.version.split()[0],'| torch',torch.__version__,'| shap',shap.__version__,'| fastapi',fastapi.__version__,'| sklearn',sklearn.__version__,'| numpy',numpy.__version__,'| pandas',pandas.__version__)" | Tee-Object -FilePath evidence_run_versions.txt
New-Item -ItemType Directory -Force evidence_run | Out-Null
$ErrorActionPreference = 'Continue'
& $py -m pytest -v -ra --junitxml=evidence_run\pytest_junit.xml 2>&1 | Tee-Object -FilePath evidence_run\pytest_output.txt
$code = $LASTEXITCODE
& $py -c "import xml.etree.ElementTree as ET;r=ET.parse('evidence_run/pytest_junit.xml').getroot();s=r if r.tag=='testsuite' else r[0];t,f,e,k=(int(s.get(x)) for x in ('tests','failures','errors','skipped'));print(f'REAL PYTEST RESULT: collected={t} passed={t-f-e-k} failed={f} errors={e} skipped={k}')" | Tee-Object -FilePath evidence_run\pytest_summary.txt
exit $code
