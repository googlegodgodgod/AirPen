@echo off
setlocal
cd /d "%~dp0" || goto failed
set "AIRPEN_VENV_PYTHON=.venv\Scripts\python.exe"

if exist "%AIRPEN_VENV_PYTHON%" goto run
if exist ".airpen-python311\python.exe" (
    ".airpen-python311\python.exe" -m venv .venv || goto failed
    goto run
)

python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" >nul 2>nul
if not errorlevel 1 (
    python -m venv .venv || goto failed
    goto run
)
py -3.11 -c "import sys" >nul 2>nul || goto missing_python
py -3.11 -m venv .venv || goto failed

:run
"%AIRPEN_VENV_PYTHON%" -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" || goto invalid_venv
"%AIRPEN_VENV_PYTHON%" -c "import mediapipe,cv2,PIL,numpy,torch,transformers,sentencepiece,sqlite3" >nul 2>nul
if errorlevel 1 "%AIRPEN_VENV_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
"%AIRPEN_VENV_PYTHON%" app.py
if errorlevel 1 goto failed
pause
exit /b 0

:missing_python
echo Python 3.11 was not found. Activate a Python 3.11 environment and run start.bat from its prompt.
goto failed

:invalid_venv
echo The project .venv could not run Python 3.11. Check .venv\pyvenv.cfg and its base Python path.

:failed
pause
exit /b 1
