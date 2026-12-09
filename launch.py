import os
import sys
import subprocess
import webbrowser
import time

def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root_dir)
    python_exe = os.path.join(root_dir, "venv", "Scripts", "python.exe")
    if not os.path.exists(python_exe):
        python_exe = sys.executable

    print("=" * 75)
    print("  DISASTER-OPS AI // EMERGENCY RESPONSE COMMAND CENTER")
    print("=" * 75)
    print("Launching Streamlit interface on http://localhost:8501 ...")
    
    cmd = [python_exe, "-m", "streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"]
    
    # Open browser after a brief delay
    def open_browser():
        time.sleep(2)
        webbrowser.open("http://localhost:8501")
        
    import threading
    threading.Thread(target=open_browser, daemon=True).start()
    
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
