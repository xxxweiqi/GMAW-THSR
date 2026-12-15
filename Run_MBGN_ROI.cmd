@echo off
setlocal
cd /d "%~dp0"
set "CROPS=%~dp0data\roi_v1\run_20261214_pool\weld_cut_img"
call "%~dp0Run_MBGN.cmd" --crops "%CROPS%" %*
exit /b %ERRORLEVEL%
