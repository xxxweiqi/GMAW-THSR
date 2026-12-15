@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
set "CUBLAS_WORKSPACE_CONFIG=:4096:8"
set "PY=D:\100_research\110_tools\Anaconda\envs\pytorch\python.exe"
if defined MBGN_PYTHON set "PY=%MBGN_PYTHON%"
if not exist "%PY%" set "PY=python"
"%PY%" -B -u mbgn_real\stage_roi.py %*
set "RESULT=%ERRORLEVEL%"
echo Exit code %RESULT%. Logs are in data\roi_v1
if not defined MBGN_NO_PAUSE pause
exit /b %RESULT%


