@echo off
REM Explicitly use the Python 3.12 installation that has NumPy and dependencies installed.
REM This bypasses the broken Renesas embedded Python environment.

set PYTHON_EXE=C:\Python312\python.exe

if not exist "%PYTHON_EXE%" (
    echo Error: Python 3.12 not found at %PYTHON_EXE%
    echo Please install Python 3.12 or adjust this script.
    pause
    exit /b 1
)

echo Using Python from: %PYTHON_EXE%
"%PYTHON_EXE%" auto_optimizer.py

echo.
pause
