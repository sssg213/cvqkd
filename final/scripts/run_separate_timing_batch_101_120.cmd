@echo off
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" -u -B "%~dp0run_separate_timing_batch_101_120.py" %*
exit /b %errorlevel%
