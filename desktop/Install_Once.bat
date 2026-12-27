@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto folder
if not exist "app.py" goto missing
if not exist "requirements-desktop.txt" goto missing
set "PYTHONHOME="
set "PYTHONPATH="
set "VENV_PY=.venv\Scripts\python.exe"
set "CHECK=import sys, struct; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,14) and struct.calcsize('P') == 8 else 1)"
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "%CHECK%" >nul 2>&1
    if not errorlevel 1 goto install
)
echo Looking for 64-bit Python 3.11 through 3.14...
for %%V in (3.12 3.13 3.11 3.14) do (
    py -%%V -c "%CHECK%" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -m venv .venv || goto failed
        goto install
    )
)
python -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto pythonmissing
python -m venv .venv || goto failed
:install
echo Installing LF-NMR desktop dependencies...
"%VENV_PY%" -m pip install -r requirements-desktop.txt || goto failed
"%VENV_PY%" -c "import app, odf" || goto failed
echo Setup succeeded. Double-click Start_LF_NMR.bat to open LF-NMR.
popd
if /i not "%~1"=="--from-start" pause
exit /b 0
:pythonmissing
echo No supported 64-bit Python detected. Install Python 3.12 x64 from python.org
echo with the launcher or Add Python to PATH enabled. Or use the portable ZIP:
echo https://github.com/SohibKholosy/LF-NMR-Rock-Core-Heat-Map-Illustrator-Web/releases/download/desktop-v0.7-preview.1/LF-NMR-Windows-x64.zip
goto error
:missing
echo Extract the entire repository ZIP first. Keep all desktop files together.
goto error
:failed
echo Setup failed. Check the messages above, internet access and write permissions.
echo If you moved the folder, rename .venv to .venv-old and try again.
:error
popd
if /i not "%~1"=="--from-start" pause
exit /b 1
:folder
echo Cannot open the desktop folder. Extract it to a writable local folder.
if /i not "%~1"=="--from-start" pause
exit /b 1
