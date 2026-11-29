@echo off
REM Unit tests for the counting / parked-car / CV check / LED selector logic
cd /d %~dp0
yolo_env\Scripts\python.exe test_logic.py
pause
