@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto folder
set "PYTHONHOME="
set "PYTHONPATH="
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "app.py" goto missing
if not exist "%VENV_PY%" goto setup
"%VENV_PY%" -c "import app, odf" >nul 2>&1
if not errorlevel 1 goto launch
:setup
if not exist "Install_Once.bat" goto missing
echo First start or incomplete setup. Preparing LF-NMR...
call Install_Once.bat --from-start
if errorlevel 1 goto error
:launch
echo Starting LF-NMR...
"%VENV_PY%" app.py
if errorlevel 1 goto error
popd
exit /b 0
:missing
echo Extract the entire ZIP. Keep Start_LF_NMR.bat beside app.py and Install_Once.bat.
:error
popd
echo LF-NMR could not start. Please copy the error above for troubleshooting.
pause
exit /b 1
:folder
echo Cannot open the desktop folder. Extract it to a writable local folder.
pause
exit /b 1
