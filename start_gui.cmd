@echo off
cd /d "%~dp0"
if not exist ".venv-gpu\Scripts\pythonw.exe" (
  echo GPU environment not found. Run setup.ps1 and setup_gpu.ps1 first.
  pause
  exit /b 1
)
start "" ".venv-gpu\Scripts\pythonw.exe" "%~dp0gui.py"
