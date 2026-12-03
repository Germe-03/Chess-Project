@echo off
powershell.exe -NoProfile -File "%~dp0Schach-Hintergrund.ps1" %*
if %errorlevel% neq 0 pause
