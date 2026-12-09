@echo off
TITLE DISASTER-OPS AI // EMERGENCY COMMAND CENTER
echo ===============================================================================
echo     REAL-TIME DISASTER MANAGEMENT & EMERGENCY COMMAND CENTER AI
echo ===============================================================================
echo [1/3] Activating Python Virtual Environment...
cd /d "%~dp0"
call venv\Scripts\activate.bat

echo [2/3] Checking Neural Network Model Weights...
if not exist "code\disaster_detection\weights\Squeeze-ernet.pt" (
    echo [ERROR] Squeeze-ernet.pt weights not found!
    pause
    exit /b
)
if not exist "code\victim_localization\yolov5\weights\yolov5s-aider-best.pt" (
    echo [ERROR] yolov5s-aider-best.pt weights not found!
    pause
    exit /b
)

echo [3/3] Launching Presentation Command Center at http://localhost:8501 ...
start "" http://localhost:8501
venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.headless true

pause
