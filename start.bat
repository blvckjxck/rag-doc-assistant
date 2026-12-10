@echo off
setlocal EnableExtensions
chcp 65001 >nul
title RAG Doc Assistant
cd /d "%~dp0"

REM ============================================================
REM  RAG Doc Assistant launcher (Windows)
REM  Starts Ollama (if not already running) and uvicorn.
REM
REM  Usage:  start.bat [--no-pause]
REM  Edit the values below if you changed your .env settings.
REM ============================================================

set "HOST=127.0.0.1"
set "PORT=8000"
set "OLLAMA_URL=http://localhost:11434"
set "AUTO_PULL=0"
set "NO_PAUSE=%~1"

echo ============================================================
echo  RAG Doc Assistant
echo ============================================================
echo.

REM --- Locate Python (venv first, then py launcher, then python) ---
set "PYTHON="
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined PYTHON (
    where py >nul 2>nul && set "PYTHON=py -3.12"
)
if not defined PYTHON (
    where python >nul 2>nul && set "PYTHON=python"
)
if not defined PYTHON (
    echo [ERROR] Python 3.12+ was not found in PATH.
    echo          Install it from https://www.python.org/downloads/ and retry.
    goto :fail
)
for /f "delims=" %%V in ('%PYTHON% --version 2^>^&1') do echo [OK] %%V

REM --- Dependencies ---
%PYTHON% -c "import uvicorn, fastapi" >nul 2>nul
if errorlevel 1 (
    echo [..] Dependencies not found, installing from requirements.txt ...
    %PYTHON% -m pip install -r requirements.txt || goto :fail
    echo [OK] Dependencies installed.
) else (
    echo [OK] Dependencies found.
)

REM --- Ollama ---
where ollama >nul 2>nul
if errorlevel 1 (
    echo [ERROR] ollama.exe was not found in PATH.
    echo          Install Ollama from https://ollama.com/download and retry.
    goto :fail
)
echo [OK] Ollama CLI found.

curl -s -o nul "%OLLAMA_URL%/api/version" 2>nul
if not errorlevel 1 (
    echo [OK] Ollama server is already running at %OLLAMA_URL%.
    goto :ollama_ready
)
echo [..] Ollama server is not running, starting it in a separate window...
start "Ollama Server" /min cmd /c "ollama serve"

set "OLLAMA_READY="
for /L %%i in (1,1,20) do (
    if not defined OLLAMA_READY (
        curl -s -o nul "%OLLAMA_URL%/api/version" 2>nul && set "OLLAMA_READY=1"
        ping -n 2 127.0.0.1 >nul
    )
)
if not defined OLLAMA_READY (
    echo [WARN] Ollama did not respond at %OLLAMA_URL% yet.
    echo         The web UI and /health will work, but /upload and /ask
    echo         need Ollama. Check the "Ollama Server" window.
)

:ollama_ready
REM --- Models (names must match LLM_MODEL / EMBEDDING_MODEL in .env) ---
for %%M in (qwen4:35b-a3b-q4_K_M qwen3-embedding:0.6b) do (
    ollama list 2>nul | findstr /I /C:"%%M" >nul
    if errorlevel 1 (
        if "%AUTO_PULL%"=="1" (
            echo [..] Pulling missing model %%M ...
            ollama pull %%M
        ) else (
            echo [WARN] Model %%M is not pulled yet. Run: ollama pull %%M
            echo         ^(or set AUTO_PULL=1 in this file to pull automatically^)
        )
    ) else (
        echo [OK] Model %%M is available.
    )
)

REM --- Local data directory for the FAISS index ---
if not exist "data" mkdir "data"

echo.
echo Opening http://%HOST%:%PORT% in your browser...
start "" "http://%HOST%:%PORT%"
echo Starting uvicorn on http://%HOST%:%PORT%  (Ctrl+C to stop)
echo ============================================================
echo.

%PYTHON% -m uvicorn app.main:app --host %HOST% --port %PORT%

echo.
echo Server stopped.
exit /b 0

:fail
echo.
if /I not "%NO_PAUSE%"=="--no-pause" pause
exit /b 1
