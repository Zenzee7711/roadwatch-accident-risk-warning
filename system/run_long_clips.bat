@echo off
REM ===== The long MFU CCTV clips with the ML model LightGBM + SMOTE (about 4 h of video, ~3-4 h to process) =====
REM Remove a line to skip a clip. Results: runs\ and evaluation\ (report: evaluation\progress3_report.html)
cd /d %~dp0
yolo_env\Scripts\python.exe risk_system.py --model smote --clip guardhouse2_0730_1h
yolo_env\Scripts\python.exe risk_system.py --model smote --clip guardhouse_1130_long
yolo_env\Scripts\python.exe risk_system.py --model smote --clip landao_0730_30min
yolo_env\Scripts\python.exe risk_system.py --model smote --clip landao_1600_30min
yolo_env\Scripts\python.exe risk_system.py --model smote --clip uturn_0730_30min
yolo_env\Scripts\python.exe risk_system.py --model smote --clip uturn_1130_30min
yolo_env\Scripts\python.exe risk_system.py --model smote --clip uturn_1600_30min
yolo_env\Scripts\python.exe evaluate.py --model smote --new-sample
pause
