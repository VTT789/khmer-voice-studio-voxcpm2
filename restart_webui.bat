@echo off
rem ---------------------------------------------------------------------------
rem  restart_webui.bat
rem  Stops the Khmer Voice Studio server that is holding port 7861 (even if its
rem  console window is gone), then starts it again with the current code.
rem
rem  Use this when:
rem    - "cannot listen ... already running" but you see no window
rem    - CUDA out of memory and you want a clean GPU context
rem    - you updated the code and the old process is still serving
rem ---------------------------------------------------------------------------
setlocal enabledelayedexpansion
set "PORT=7861"
set "HERE=%~dp0"

echo Stopping anything listening on port %PORT% ...
set "FOUND="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":%PORT%" ^| findstr "LISTENING"') do (
    echo   killing PID %%P
    taskkill /PID %%P /F >nul 2>&1
    if errorlevel 1 (
        echo   [x] access denied - close the Khmer Voice Studio window yourself
    ) else (
        set "FOUND=1"
    )
)

if not defined FOUND echo   nothing was listening

timeout /t 2 >nul

echo.
echo Starting the studio ...
start "" "%HERE%start_webui.bat"
