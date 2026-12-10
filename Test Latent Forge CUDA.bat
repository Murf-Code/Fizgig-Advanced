@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Fizgig Python environment is missing. Run install_fizgig.bat first.
    pause
    exit /b 2
)
"venv\Scripts\python.exe" "checks\run_latent_forge_cuda.py"
set "RESULT=%ERRORLEVEL%"
echo.
echo CUDA qualification exit code: %RESULT%
echo See user_data\logs for the test report.
pause
exit /b %RESULT%
