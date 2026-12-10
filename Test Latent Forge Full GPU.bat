@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Fizgig Python environment missing. Run install_fizgig.bat first.
    pause
    exit /b 2
)
"venv\Scripts\python.exe" "checks\latent_forge_gpu_gui.py"
if errorlevel 1 pause
