@echo off
setlocal
set "gmaw_python=D:\100_research\110_tools\Anaconda\python.exe"
set "gmaw_source=F:\Data_GMAW"
"%gmaw_python%" -u -B "%~dp0read_development_rt.py" --source "%gmaw_source%"
if errorlevel 1 goto rt_error
"%gmaw_python%" -u -B "%~dp0build_dec05_delivery.py"
if errorlevel 1 echo Trace figure update failed. The RT extracts have been kept.
goto check_images
:rt_error
echo RT export failed. See the message above.
:check_images
if exist "%~dp0milestone_20261205\raw_index_v2\image_only_v1\summary.json" goto done
"%gmaw_python%" -u -B "%~dp0run_image_only_baseline.py" --source "%gmaw_source%"
:done
pause
