@echo off
setlocal
rem One process handles the two budgets and reuses the same TDM measurements.
call "%~dp0run.cmd" %*
exit /b %errorlevel%
