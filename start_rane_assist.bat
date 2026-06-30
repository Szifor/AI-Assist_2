@echo off
title AutoAssist
color 0A

echo  AutoAssist — Starting...

:: ── Check project folder exists ──────────────────────────────────
cd /d "D:\Rane projects\Rane assist - Copy"
if errorlevel 1 (
    echo  ERROR: Project folder not found.
    echo  Expected: D:\Rane projects\Rane assist - Copy
    pause
    exit /b 1
)

:: ── Check venv exists ────────────────────────────────────────────
if not exist "venv\Scripts\activate.bat" (
    echo  ERROR: Virtual environment not found.
    echo  Run: py -3.11 -m venv venv
    pause
    exit /b 1
)

:: ── Check Ollama is running ──────────────────────────────────────
echo  Checking Ollama...
curl -s http://localhost:11434 >nul 2>&1
if errorlevel 1 (
    echo  WARNING: Ollama not detected on port 11434.
    echo  Starting Ollama...
    start "" "ollama" serve
    timeout /t 3 /nobreak >nul
) else (
    echo  Ollama OK
)

:: ── Check static folder and index.html ───────────────────────────
if not exist "static\index.html" (
    echo  ERROR: static\index.html not found.
    echo  Create a 'static' folder and place index.html inside it.
    pause
    exit /b 1
)

:: ── Activate venv ────────────────────────────────────────────────
echo  Activating virtual environment...
call venv\Scripts\activate.bat

:: ── Create reports folder if missing ─────────────────────────────
if not exist "generated_reports" mkdir generated_reports

:: ── Open browser after short delay ───────────────────────────────
echo  Opening browser in 3 seconds...
start /b cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8000"

:: ── Start server ─────────────────────────────────────────────────
echo.
echo  Starting AutoAssist on http://localhost:8000
echo  Press Ctrl+C to stop.
echo  ─────────────────────────────────────────────
echo.

uvicorn mcp_server:app --host 0.0.0.0 --port 8000 --reload

:: ── On exit ──────────────────────────────────────────────────────
echo.
echo  Server stopped.
pause