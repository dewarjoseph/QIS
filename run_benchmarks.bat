@echo off
REM Run Benchmarks from within the QIS directory
REM This script sets PYTHONPATH to include the parent directory so 'import QIS' works.

set PYTHONPATH=%PYTHONPATH%;..
echo Running Benchmarks...
python -m QIS.benchmarks.benchmark_classifiers

echo.
echo Running Tuning...
python -m QIS.benchmarks.tuning

echo Done.
pause
