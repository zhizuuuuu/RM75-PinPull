@echo off
setlocal
set "PY=%USERPROFILE%\.conda\envs\pi05_client\python.exe"
if not exist "%PY%" (
 echo Missing pi05_client Python: %PY%
 pause
 exit /b 1
)
"%PY%" -B -X utf8 "%~dp0observer.py" %*
if errorlevel 1 pause
