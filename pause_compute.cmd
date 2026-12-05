@echo off
rem Finish the current unit, then stop. Afterwards the PC may be shut down.
cd /d "%~dp0"
venv312\Scripts\python src\caos\compute_ctl.py pause
echo Run status_compute.cmd until it reports "last state: paused", then it is safe to shut down.
