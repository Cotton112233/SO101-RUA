@echo off
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "PY=%USERPROFILE%\miniconda3\envs\so101\python.exe"
set "SCRIPT=%~dp0..\scripts\auto_calibrate_arm.py"
if not exist "%PY%" (
  echo Missing Python environment: %PY%
  pause
  exit /b 1
)
"%PY%" -B -X utf8 "%SCRIPT%" --interactive %*
set RC=%ERRORLEVEL%
echo.
pause
exit /b %RC%
