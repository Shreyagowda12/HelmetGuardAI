@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%LocalAppData%\Programs\Python\Python312\python.exe"
if exist "%PYTHON%" (
  "%PYTHON%" -m streamlit run app.py
) else (
  python -m streamlit run app.py
)
if errorlevel 1 (
  echo.
  echo The app did not start. First run INSTALL_REQUIREMENTS.bat, then try again.
  pause
)
endlocal
