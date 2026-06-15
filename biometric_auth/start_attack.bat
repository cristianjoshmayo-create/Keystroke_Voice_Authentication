@echo off
cd /d "%~dp0"

echo ========================================================================
echo                  IMPOSTOR ATTACK / IAPMR TEST MODE
echo ========================================================================
echo.
echo  This launcher sets ATTACK_MODE=1 before starting the server.
echo  While the server runs in this mode:
echo    - Adaptive keystroke sample saving is DISABLED
echo    - Adaptive ECAPA voice slot append is DISABLED
echo    - Phrase-match (Whisper) gate is BYPASSED
echo    - /fuse pending-sample persistence is SKIPPED
echo.
echo  DO NOT run real user sessions while this server is up.
echo  Close this window when the test session ends.
echo.
echo ========================================================================
echo.

set /p CONFIRM="Type YES to start in ATTACK_MODE: "
if /i not "%CONFIRM%"=="YES" (
    echo Aborted.
    pause
    exit /b 1
)

set ATTACK_MODE=1
echo.
echo ATTACK_MODE=%ATTACK_MODE%
echo.

cd backend
echo Starting in TESTING mode with ATTACK_MODE active (auto-reload OFF)...
echo.
uvicorn main:app ^
    --host 127.0.0.1 ^
    --port 8000
