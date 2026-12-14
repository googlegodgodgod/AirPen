@echo off
setlocal
cd /d "%~dp0" || goto failed
set "AIRPEN_CRNN_PYTHON=.venv\Scripts\python.exe"

if not exist "%AIRPEN_CRNN_PYTHON%" goto missing_venv
"%AIRPEN_CRNN_PYTHON%" -B -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))"
if errorlevel 1 goto missing_venv
if not exist "crnn_iam.safetensors" (
    echo CRNN-CTC weights are missing. Keep crnn_iam.safetensors in the project folder.
    goto failed
)
"%AIRPEN_CRNN_PYTHON%" -B app_crnn_ctc.py
if errorlevel 1 goto failed
exit /b 0

:missing_venv
echo This launcher uses the project's Python 3.11 .venv. Run start.bat to set it up.
:failed
pause
exit /b 1
