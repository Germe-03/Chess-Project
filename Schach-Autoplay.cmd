@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtualenv nicht gefunden. Bitte stellen Sie sicher, dass die virtuelle Umgebung richtig installiert ist.
    exit /b 1
)
".venv\Scripts\python.exe" -m Code.autoplay %*
if %errorlevel% neq 0 (
    pause
    exit /b 1
)
exit /b 0
