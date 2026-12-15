@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE="
set "PY=D:\100_research\110_tools\Anaconda\envs\pytorch\python.exe"
if defined MBGN_PYTHON set "PY=%MBGN_PYTHON%"
if not exist "%PY%" set "PY=python"
if exist "data\roi_v1\copied.csv" goto crop
"%PY%" -B -u mbgn_real\stage_roi.py
if errorlevel 1 goto done
:crop
"%PY%" -B -u mbgn_real\roi_crop.py %*
:done
set "RESULT=%ERRORLEVEL%"
echo Exit code %RESULT%. See data\roi_v1
if not defined MBGN_NO_PAUSE pause
exit /b %RESULT%
