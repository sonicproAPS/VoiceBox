@echo off
rem Avvia VoiceBox: doppio clic su questo file.
title VoiceBox
cd /d "%~dp0"

if not exist "backend\.venv\Scripts\activate.bat" (
    echo Ambiente Python non trovato in backend\.venv
    echo Segui prima le istruzioni di installazione nel README.
    pause
    exit /b 1
)

rem Ricompila l'interfaccia a ogni avvio, cosi' dopo un "git pull" e' sempre aggiornata.
echo Preparo l'interfaccia...
pushd frontend
if not exist "node_modules" (
    call npm install || goto :error
)
call npm run build >nul || goto :error
popd

call backend\.venv\Scripts\activate.bat
cd backend

rem Apre il browser dopo qualche secondo, quando il server e' pronto.
start "" /b cmd /c "timeout /t 4 /nobreak >nul & start http://localhost:8000"

echo.
echo VoiceBox in esecuzione su http://localhost:8000
echo Chiudi questa finestra (o premi Ctrl+C) per fermarla.
echo.
uvicorn voicebox.main:app --port 8000
pause
exit /b 0

:error
echo.
echo Errore durante la compilazione dell'interfaccia.
pause
exit /b 1
