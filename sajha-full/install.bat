@echo off
REM Agent + SAJHA + Digital Worker: everything, offline, Python 3.12 Windows
python -m pip install --no-index --find-links "%~dp0..\wheels" -r "%~dp0requirements.lock.txt"
