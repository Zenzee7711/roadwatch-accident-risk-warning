@echo off
REM ===== Same 7 long MFU CCTV clips, but with the ML model LightGBM + Random Oversampling =====
REM Runs are saved as runs\<clip>_ro_<date_time> (the SMOTE runs stay as they are).
REM Results: evaluation_random_over\ (report: evaluation_random_over\progress3_report.html).
REM Reviews of the SMOTE runs are copied to the same moments (same clip, class, track IDs, start within 1 s).
cd /d %~dp0
yolo_env\Scripts\python.exe risk_system.py --model random_over --clip guardhouse2_0730_1h
yolo_env\Scripts\python.exe risk_system.py --model random_over --clip guardhouse_1130_long
yolo_env\Scripts\python.exe risk_system.py --model random_over --clip landao_0730_30min
yolo_env\Scripts\python.exe risk_system.py --model random_over --clip landao_1600_30min
yolo_env\Scripts\python.exe risk_system.py --model random_over --clip uturn_0730_30min
yolo_env\Scripts\python.exe risk_system.py --model random_over --clip uturn_1130_30min
yolo_env\Scripts\python.exe risk_system.py --model random_over --clip uturn_1600_30min
yolo_env\Scripts\python.exe evaluate.py --model random_over --new-sample
pause
