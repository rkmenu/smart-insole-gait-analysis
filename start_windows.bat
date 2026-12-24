@echo off
rem Double-click: report on the CSV files in the folder "recordings" (or the synthetic example if it is empty).
rem Or drag CSV files or a folder onto this file. The first start needs internet to install NumPy, pandas, Matplotlib.
setlocal
cd /d "%~dp0"
if exist ".venv\ready" goto run
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul
if errorlevel 1 (
  echo Python 3.9 or newer was not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer. Then start this file again.
  goto fail
)
echo First start: installing, this takes a minute or two...
%PY% -m venv .venv || goto fail
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check numpy pandas matplotlib || goto fail
echo ok> ".venv\ready"
:run
".venv\Scripts\python.exe" src\insole_report.py start %INSOLE_ARGS% %*
if errorlevel 1 goto fail
if not defined INSOLE_NOPAUSE pause
exit /b 0
:fail
echo.
echo Something needs attention, see the lines above.
if not defined INSOLE_NOPAUSE pause
exit /b 1
