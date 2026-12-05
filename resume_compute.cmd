@echo off
rem Starts (or continues) the CAOS-IDS compute queue. Safe to run repeatedly and after a reboot.
cd /d "%~dp0"
venv312\Scripts\python src\caos\compute_ctl.py resume
venv312\Scripts\python src\caos\compute_ctl.py status
