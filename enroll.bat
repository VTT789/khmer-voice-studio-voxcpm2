@echo off
rem ---------------------------------------------------------------------------
rem  enroll.bat  - add an existing recording as a reusable voice
rem  Needs: a clean 5-30 s single-speaker wav/mp3/flac  + what was said
rem ---------------------------------------------------------------------------
setlocal
if not defined VOXCPM_RUNTIME set "VOXCPM_RUNTIME=C:\voxcpm2-khmer-runtime"
set "RT=%VOXCPM_RUNTIME%"
set "PY=%RT%\venv\Scripts\python.exe"
set "HF_HOME=%RT%\cache"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

if not exist "%PY%" (
  echo VoxCPM2 runtime not found at %RT% - run setup_runtime.ps1 first.
  pause & exit /b 1
)

set "AUDIO="
set /p "AUDIO=Path to recording (wav/mp3/flac): "
if not exist "%AUDIO%" (
  echo File not found: %AUDIO%
  pause & exit /b 1
)

set "NAME="
set /p "NAME=Voice name (e.g. my-voice): "
if "%NAME%"=="" set "NAME=my-voice"

echo.
echo Type the exact words spoken in the recording (optional but improves cloning).
echo Leave empty and press Enter to skip.
set "TRANS="
set /p "TRANS=Transcript: "

echo.
"%PY%" voxcpm_khmer.py enroll --name "%NAME%" --audio "%AUDIO%" --transcript "%TRANS%"
echo.
pause
