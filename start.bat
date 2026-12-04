@echo off
setlocal
cd /d "%~dp0project" 2>nul || cd /d "%~dp0"
where node >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo Starting VetScan with system Node.js...
    node server/index.js
) else if exist "C:\Users\kumar\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe" (
    echo Starting VetScan with cached Node.js runtime...
    "C:\Users\kumar\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe" server/index.js
) else (
    echo Node.js is not found. Please install Node.js using:
    echo   winget install OpenJS.NodeJS.LTS
    pause
)
