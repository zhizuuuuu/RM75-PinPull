@echo off
setlocal
set "PY=%USERPROFILE%\.conda\envs\pi05_client\python.exe"
if not exist "%PY%" (
 echo Missing pi05_client Python
 pause
 exit /b 1
)
set "PYTHONPATH=%~dp0.."
"%PY%" -B -X utf8 -m front_capture --mode field
if errorlevel 1 pause
