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
echo Thermal-MBGN  -  Verify real pairs, then run M2 and controls
echo Progress: data\thermal_mbgn\dashboard.html
"%PY%" -B -u mbgn_real\thermal_mbgn\train.py --prepare %*
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" (echo Training complete.) else (echo Stopped. Read the error above. Verified data and checkpoints are saved.)
if not defined MBGN_NO_PAUSE pause
exit /b %RESULT%
