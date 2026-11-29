@echo off
REM ===== Progress 3 evaluation: the long MFU CCTV clips only (about 4 h of video, ~3-4 h to process) =====
REM Remove a line to skip a clip. Results: runs\ and evaluation\ (report: evaluation\progress3_report.html)
cd /d %~dp0
yolo_env\Scripts\python.exe risk_system.py --clip guardhouse2_0730_1h
yolo_env\Scripts\python.exe risk_system.py --clip guardhouse_1130_long
yolo_env\Scripts\python.exe risk_system.py --clip landao_0730_30min
yolo_env\Scripts\python.exe risk_system.py --clip landao_1600_30min
yolo_env\Scripts\python.exe risk_system.py --clip uturn_0730_30min
yolo_env\Scripts\python.exe risk_system.py --clip uturn_1130_30min
yolo_env\Scripts\python.exe risk_system.py --clip uturn_1600_30min
yolo_env\Scripts\python.exe evaluate.py --new-sample
pause
