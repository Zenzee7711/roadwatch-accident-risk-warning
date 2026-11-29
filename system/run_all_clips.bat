@echo off
REM Processes every clip in zones\ (no dashboard, as fast as the GPU allows),
REM then prints the evaluation table. Results: runs\ and evaluation\
REM Default ML model: Random Oversampling (results: evaluation_random_over\). SMOTE: run_all_clips.bat --model smote   (results: evaluation\)
cd /d %~dp0
yolo_env\Scripts\python.exe risk_system.py --all %*
yolo_env\Scripts\python.exe evaluate.py %*
pause
