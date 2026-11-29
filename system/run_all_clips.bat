@echo off
REM Processes every clip in zones\ (no dashboard, as fast as the GPU allows),
REM then prints the evaluation table. Results: runs\ and evaluation\
REM Other ML model: run_all_clips.bat --model random_over   (results: evaluation_random_over\)
cd /d %~dp0
yolo_env\Scripts\python.exe risk_system.py --all %*
yolo_env\Scripts\python.exe evaluate.py %*
pause
