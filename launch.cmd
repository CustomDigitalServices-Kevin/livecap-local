@echo off
REM LiveCap Local launcher (task 6).
REM   1. Activates the project's .venv (uv-created, Python 3.12, torch cu128, moshi, PyQt6).
REM   2. Sets NO_TORCH_COMPILE=1 (defense in depth: livecap/asr.py and main.py already
REM      set it via os.environ.setdefault, but Triton's absence on Windows means this
REM      must never depend on a single code path -- see CONTRACT.md gotchas).
REM   3. Leave Ollama startup to main.py after file and model validation.
REM      Forward the command-line arguments unchanged.
REM      (e.g. launch.cmd --input-wav tests\fixtures\test_fr.wav --no-overlay).
setlocal enabledelayedexpansion

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [launch.cmd] .venv introuvable. Voir README.md section Installation ^(uv venv --python 3.12 .venv^).
    exit /b 1
)

set "NO_TORCH_COMPILE=1"

echo [launch.cmd] Lancement de main.py %*
".venv\Scripts\python.exe" main.py %*
set "EXIT_CODE=%ERRORLEVEL%"

endlocal & exit /b %EXIT_CODE%
