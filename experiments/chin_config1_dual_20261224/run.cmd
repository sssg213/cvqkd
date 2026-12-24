@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "PYTHONDONTWRITEBYTECODE=1"
set "MPLBACKEND=Agg"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python not found in .venv\Scripts.
  popd
  exit /b 2
)
".venv\Scripts\python.exe" -B -X utf8 -u "%~dp0run.py" %*
set "rc=%errorlevel%"
popd
exit /b %rc%
