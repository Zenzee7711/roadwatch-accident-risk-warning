@echo off
REM ===== One-time setup on a NEW PC (needs Python 3.10 installed from python.org) =====
REM Creates yolo_env in this folder and installs everything. Takes 10-20 minutes (big download).
cd /d %~dp0
if exist yolo_env (
  echo yolo_env already exists. Delete the yolo_env folder first if you want a fresh install.
  pause
  exit /b
)
py -3.10 -m venv yolo_env
if errorlevel 1 python -m venv yolo_env
yolo_env\Scripts\python.exe -m pip install --upgrade pip
REM GPU build of PyTorch (NVIDIA). It also works on a PC without NVIDIA, just slower (CPU).
yolo_env\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
yolo_env\Scripts\python.exe -m pip install -r requirements.txt
echo.
yolo_env\Scripts\python.exe -c "import torch; print('GPU available:', torch.cuda.is_available())"
echo Setup finished. Now run run_tests.bat, then run_dashboard.bat
pause
