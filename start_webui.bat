@echo off
rem ---------------------------------------------------------------------------
rem  Khmer Voice Studio - double-click me
rem
rem  The HTTP server binds the port immediately, so the page opens right away
rem  and shows a "loading" badge while the 2B model warms up (30-60 s). Keep
rem  this window open while you use the app; close it to stop the server.
rem ---------------------------------------------------------------------------
setlocal
if not defined VOXCPM_RUNTIME set "VOXCPM_RUNTIME=C:\voxcpm2-khmer-runtime"
set "RT=%VOXCPM_RUNTIME%"
set "PY=%RT%\venv\Scripts\python.exe"
set "PORT=7861"

if not exist "%PY%" (
  echo.
  echo  VoxCPM2 runtime not found at %RT%
  echo  Run setup_runtime.ps1 first ^(right-click ^> Run with PowerShell^).
  echo.
  pause
  exit /b 1
)

set "HF_HOME=%RT%\cache"
set "VOXCPM_RUNTIME=%RT%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

echo  Khmer Voice Studio  ->  http://127.0.0.1:%PORT%
echo  Keep this window open while you use the app.
echo  If the browser shows an error, just refresh it - the first load takes ~40 s.
echo.

rem the port is listening within a second now, so 2 s is enough
start "" /min cmd /c "timeout /t 2 >nul & start http://127.0.0.1:%PORT%"

"%PY%" server.py --port %PORT%
pause
