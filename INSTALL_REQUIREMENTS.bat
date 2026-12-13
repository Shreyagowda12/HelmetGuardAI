@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%LocalAppData%\Programs\Python\Python312\python.exe"
if exist "%PYTHON%" (
  "%PYTHON%" -m pip install -r requirements.txt
) else (
  python -m pip install -r requirements.txt
)
if errorlevel 1 (
  echo.
  echo Package installation failed. Check your internet connection and Python installation.
  pause
  exit /b 1
)
echo.
echo Requirements installed. Run START_HELMETGUARDAI.bat to start the app.
pause
endlocal
