@echo off
setlocal
cd /d "%~dp0..\..\.." || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe in the project root.
    exit /b 1
)
".venv\Scripts\python.exe" -B -X utf8 -u "final\scripts\timing_1219\run_supplement.py" %*
exit /b %errorlevel%
