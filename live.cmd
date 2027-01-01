@echo off
rem Live Bitcoin price with the predictions of our model. Close this window to stop it.
cd /d "%~dp0"
.venv\Scripts\python.exe -m lob.live %*
if errorlevel 1 pause
