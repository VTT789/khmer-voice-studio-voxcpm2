@echo off
rem ---------------------------------------------------------------------------
rem  speak.bat  "Khmer text"  [voice-name]
rem  Example:  speak.bat "សួស្តី ពិភពលោក" my-voice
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

set "TXT="
if not "%~1"=="" set "TXT=%~1"

:ask
if "%TXT%"=="" (
  set /p "TXT=Khmer text: "
  goto ask
)

set "OUT=%RT%\outputs\speak.wav"
echo.
echo Synthesising...
if "%~2"=="" (
  "%PY%" voxcpm_khmer.py say "%TXT%" -o "%OUT%"
) else (
  "%PY%" voxcpm_khmer.py say "%TXT%" --voice "%~2" -o "%OUT%"
)

if exist "%OUT%" (
  echo.
  echo Saved: %OUT%
  start "" "%OUT%"
)
pause
