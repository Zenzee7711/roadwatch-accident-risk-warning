@echo off
REM Starts the RoadWatch dashboard (opens http://localhost:5000 in the browser)
REM Optional: run_dashboard.bat --clip guardhouse
cd /d %~dp0
yolo_env\Scripts\python.exe dashboard.py %*
pause
