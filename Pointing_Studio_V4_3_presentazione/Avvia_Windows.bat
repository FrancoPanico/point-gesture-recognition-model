@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 goto errore
)
if not exist ".venv\.installato" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto errore
  type nul > ".venv\.installato"
)
".venv\Scripts\python.exe" pointing_studio_v43.py
if errorlevel 1 goto errore
exit /b 0
:errore
echo Errore: verifica Python 3.11 a 64 bit, connessione e messaggi sopra.
pause
exit /b 1
