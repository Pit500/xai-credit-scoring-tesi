@echo off
REM Crea un ambiente virtuale, installa le versioni esatte, esegue lanalisi e verifica i risultati.
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist .venv ( %PY% -m venv .venv )
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt || goto :errore
python prepara_dati.py || goto :errore
python esperimento.py || goto :errore
python verifica_risultati.py
pause
exit /b 0
:errore
echo Si e verificato un errore: vedere i messaggi sopra.
pause
exit /b 1
