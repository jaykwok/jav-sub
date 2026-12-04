@echo off
setlocal
chcp 65001 >nul 2>&1
set "ROOT=%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

if "%~1"=="" goto :rescue

set "CMD=%~1"
if /i "%CMD%"=="run" goto :venv_cli
if /i "%CMD%"=="config" goto :venv_cli
goto :bootstrap_cli

:venv_cli
if not exist "%ROOT%.venv\Scripts\python.exe" goto :bootstrap_cli
"%ROOT%.venv\Scripts\python.exe" "%ROOT%launcher.py" %*
exit /b %ERRORLEVEL%

:bootstrap_cli
if not exist "%ROOT%jav-sub.exe" goto :bootstrap_py
"%ROOT%jav-sub.exe" %*
exit /b %ERRORLEVEL%

:bootstrap_py
if not exist "%ROOT%.venv\Scripts\python.exe" goto :missing_runtime
"%ROOT%.venv\Scripts\python.exe" "%ROOT%bootstrap.py" %*
exit /b %ERRORLEVEL%

:missing_runtime
echo [ERROR] Neither jav-sub.exe nor .venv\Scripts\python.exe was found in %ROOT%
exit /b 1

:rescue
echo === jav-sub CLI / Rescue ===
if exist "%ROOT%jav-sub.exe" goto :rescue_exe
if exist "%ROOT%.venv\Scripts\python.exe" goto :rescue_py
echo [ERROR] Missing jav-sub.exe and .venv. Re-extract the release archive.
pause
exit /b 1

:rescue_exe
"%ROOT%jav-sub.exe" --doctor --install-only
goto :rescue_done

:rescue_py
"%ROOT%.venv\Scripts\python.exe" "%ROOT%launcher.py" doctor
goto :rescue_done

:rescue_done
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
    echo [OK] Environment check passed. You can now launch jav-sub.exe.
) else (
    echo [ERROR] Check failed ^(exit code %RC%^). See logs\ for details.
)
pause
exit /b %RC%
