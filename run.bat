@echo off
cd /d "%~dp0"
set "PY=C:\Program Files\Python314\python.exe"
if not exist "%PY%" (
    echo Python not found at %PY%
    echo Install from https://www.python.org/downloads/ or edit run.bat with the correct path.
    pause
    exit /b 1
)
%PY% app.py
pause
