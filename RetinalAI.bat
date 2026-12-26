@echo off
setlocal
cd /d "%~dp0"

REM If virtual environment and core packages are already installed, launch immediately
if exist "env\Scripts\python.exe" (
    if exist "env\Scripts\uvicorn.exe" (
        if exist "env\Scripts\torchrun.exe" (
            goto :LAUNCH
        )
    )
)

echo ==================================================
echo      RetinalAI - First-Time Environment Setup
echo ==================================================
echo.
echo Virtual environment (env) was not found or is incomplete.
echo Select which version you want to install:
echo.
echo   [1] CPU Version  (Standard - works on all PCs)
echo   [2] GPU Version  (NVIDIA CUDA 13.0 - faster inference)
echo.

set /a "ASK_TRIES=0"

:ASK_CHOICE
set /a "ASK_TRIES+=1"
if %ASK_TRIES% GTR 5 (
    echo.
    echo [ERROR] Too many invalid attempts or no interactive input available. Exiting.
    exit /b 1
)
set "ENV_CHOICE="
set /p "ENV_CHOICE=Enter choice [1 for CPU / 2 for GPU]: "
if not defined ENV_CHOICE (
    echo Please enter 1 ^(CPU^) or 2 ^(GPU^).
    goto :ASK_CHOICE
)
set "ENV_CHOICE=%ENV_CHOICE:"=%"
set "ENV_CHOICE=%ENV_CHOICE: =%"

if /I "%ENV_CHOICE%"=="1" (
    set "REQ_FILE=requirements.txt"
    set "MODE_LABEL=CPU"
    goto :FIND_PYTHON
)
if /I "%ENV_CHOICE%"=="cpu" (
    set "REQ_FILE=requirements.txt"
    set "MODE_LABEL=CPU"
    goto :FIND_PYTHON
)
if /I "%ENV_CHOICE%"=="2" (
    set "REQ_FILE=requirements-gpu.txt"
    set "MODE_LABEL=GPU (CUDA 13.0)"
    goto :FIND_PYTHON
)
if /I "%ENV_CHOICE%"=="gpu" (
    set "REQ_FILE=requirements-gpu.txt"
    set "MODE_LABEL=GPU (CUDA 13.0)"
    goto :FIND_PYTHON
)

echo Invalid option. Please enter 1 (CPU) or 2 (GPU).
echo.
goto :ASK_CHOICE

:FIND_PYTHON
if not exist "%REQ_FILE%" (
    echo.
    echo [ERROR] Requirements file "%REQ_FILE%" was not found in "%CD%".
    pause
    exit /b 1
)

set "PY_CMD="
call py -3.13 --version >nul 2>nul
if not errorlevel 1 (
    set "PY_CMD=py -3.13"
    goto :SETUP_ENV
)

call python --version >nul 2>nul
if not errorlevel 1 (
    set "PY_CMD=python"
    goto :SETUP_ENV
)

call py -3 --version >nul 2>nul
if not errorlevel 1 (
    set "PY_CMD=py -3"
    goto :SETUP_ENV
)

echo.
echo [ERROR] Python was not found on your system.
echo Please install Python 3.13 and ensure "Add python.exe to PATH" is enabled.
pause
exit /b 1

:SETUP_ENV
echo.
echo Selected: %MODE_LABEL% environment (%REQ_FILE%)
echo Using Python command: %PY_CMD%
echo.

if not exist "env\Scripts\python.exe" (
    echo [1/3] Creating virtual environment ^(env^)...
    call %PY_CMD% -m venv env
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Existing virtual environment folder found; resuming package setup...
)

echo.
echo [2/3] Upgrading pip...
"env\Scripts\python.exe" -m pip install --upgrade pip

echo.
echo [3/3] Installing %MODE_LABEL% dependencies from %REQ_FILE%...
"env\Scripts\python.exe" -m pip install -r "%REQ_FILE%"
if errorlevel 1 (
    echo.
    echo [ERROR] Dependency installation failed.
    echo Check your internet connection and Python 3.13 installation, then run RetinalAI.bat again.
    pause
    exit /b 1
)

echo.
echo Environment setup complete! Launching RetinalAI...
echo.

:LAUNCH
echo ==========================
echo      RetinalAI Server
echo    Press Ctrl+C to stop
echo ==========================
echo.
"env\Scripts\python.exe" run.py
pause

