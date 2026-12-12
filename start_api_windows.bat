@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%"
set "UV_PROJECT_ENVIRONMENT=%SCRIPT_DIR%py312"
uv sync --locked --python 3.12 --extra inference --extra api --extra asr --inexact
if errorlevel 1 goto finish
"%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe" "%SCRIPT_DIR%main.py" %*
:finish
set "EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %EXIT_CODE%
