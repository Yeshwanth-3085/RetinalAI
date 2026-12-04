@echo off
cd /d "%~dp0"
echo ==========================
echo      RetinalAI Server
echo    Press Ctrl+C to stop
echo ==========================
echo.
env\Scripts\python.exe run.py
pause
