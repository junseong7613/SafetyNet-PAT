@echo off
cd /d "%~dp0"
echo ========================================================================
echo Starting SafetyNet-PAT Wet-Lab Workbench...
echo Local URL: http://127.0.0.1:8765
echo Loading AI weights (3-5 sec). Keep this window open while using the UI.
echo ========================================================================
"%~dp0.venv\Scripts\python.exe" -m src.lab_workbench
pause
