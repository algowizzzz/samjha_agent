@echo off
REM Offline install of data-core: Python 3.12 x64 on Windows. No internet needed.
python -m pip install --no-index --find-links "%~dp0..\wheels" -r "%~dp0requirements.lock.txt"
