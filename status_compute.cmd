@echo off
cd /d "%~dp0"
venv312\Scripts\python src\caos\compute_ctl.py status
