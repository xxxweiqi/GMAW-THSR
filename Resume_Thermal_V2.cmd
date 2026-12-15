@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
set "CUDA_VISIBLE_DEVICES=-1"
set "CUBLAS_WORKSPACE_CONFIG=:4096:8"
set "PY=D:\100_research\110_tools\Anaconda\envs\pytorch\python.exe"
if defined MBGN_PYTHON set "PY=%MBGN_PYTHON%"
if not exist "%PY%" set "PY=python"
echo Thermal-MBGN V2 - Resume missing signals only. Keep drive F connected.
"%PY%" -B -u mbgn_real\thermal_v2\finish_signals.py %*
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" (echo Done. See data\thermal_v2) else (echo Check the error above. No training was started.)
if not defined MBGN_NO_PAUSE pause
exit /b %RESULT%

