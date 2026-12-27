@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv || goto failed
.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt || goto failed
echo Installed. Run Start_LF_NMR.bat.
pause
exit /b 0
:failed
echo Installation failed. Check Python 3.12 and the errors above.
pause
exit /b 1
