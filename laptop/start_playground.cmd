@echo off
rem Double click: starts the J-space playground and opens it in the browser.
rem Close this window to stop it.
cd /d "%~dp0.."
set PYTHONUTF8=1
.venv\Scripts\python src\playground_ui.py
pause
