@echo off
setlocal
cd /d "%~dp0.."
python scripts\train_v3.py --check --require-cuda
if errorlevel 1 exit /b 1
if "%~2"=="" (
  echo Usage: scripts\college_gpu.bat INPUT_FOLDER OUTPUT_FOLDER [smoke or balanced or full]
  exit /b 2
)
set "MODE=%~3"
if "%MODE%"=="" set "MODE=smoke"
python -u scripts\train_v3.py --require-cuda --data "%~1" --work "%~2" --mode "%MODE%"
exit /b %errorlevel%
