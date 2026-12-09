@echo off
cd /d "%~dp0"
python -m football_sim.ui.main
if errorlevel 1 pause