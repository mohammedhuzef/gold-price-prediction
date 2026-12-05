@echo off
cd /d "%~dp0"
echo Starting Gold Price Prediction Web App (Neo-Brutalism UI)...
start "" "http://localhost:8501"
.\.venv\Scripts\python.exe app.py
pause
