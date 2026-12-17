@echo off
setlocal
cd /d "%~dp0.."
set "PY=%USERPROFILE%\miniconda3\envs\so101\python.exe"
if not exist "%PY%" (
  echo Cannot find the so101 environment at "%PY%"
  pause
  exit /b 1
)
"%PY%" -B -X utf8 "%~dp0..\scripts\check_gripper_tag.py"
if errorlevel 1 pause

