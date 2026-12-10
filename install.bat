@echo off
REM Offline install: Python 3.12 x64 on Windows. No internet needed.
REM Usage: run from this folder (optionally inside an activated venv).
python -m pip install --no-index --find-links "%~dp0wheels" -r "%~dp0requirements.lock.txt"
