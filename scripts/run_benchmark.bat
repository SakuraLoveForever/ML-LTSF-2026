@echo off
REM ============================================================================
REM  Task 5 - batch benchmark driver (Windows).
REM
REM  Usage:
REM    scripts\run_benchmark.bat                          REM full matrix
REM    scripts\run_benchmark.bat main                     REM main comparison only
REM    scripts\run_benchmark.bat all --datasets ETTh1 --horizons 96
REM    scripts\run_benchmark.bat all --workers 4          REM 4 concurrent runs
REM    scripts\run_benchmark.bat efficiency --out-root E:\ml-ltsf-eff
REM
REM  The python interpreter is taken from PYTHON (default: E:\ml-ltsf-venv\Scripts\python.exe).
REM  Every run keeps its own working directory under ML_BENCH_OUT, so the sweep
REM  can be interrupted and resumed without repeating finished work.
REM ============================================================================
setlocal

if "%PYTHON%"=="" set "PYTHON=E:\ml-ltsf-venv\Scripts\python.exe"
if "%ML_BENCH_OUT%"=="" set "ML_BENCH_OUT=E:\ml-ltsf-runs"

set "PHASE=%~1"
if "%PHASE%"=="" set "PHASE=all"

REM %* keeps every argument including the phase, so the extra arguments are
REM collected one by one instead. shift alone does not change %*.
set "ARGS="
:collect
if "%~1"=="" goto collected
set "ARGS=%ARGS% %1"
shift
goto collect
:collected

echo [run_benchmark] phase=%PHASE% out=%ML_BENCH_OUT%
"%PYTHON%" -u "%~dp0run_benchmark.py" --phase %PHASE% --out-root "%ML_BENCH_OUT%"%ARGS%
set "EXITCODE=%ERRORLEVEL%"

if "%EXITCODE%"=="0" (
  echo [run_benchmark] sweep finished, parsing results ...
  if "%ML_BENCH_EXTRA_ROOT%"=="" (
    "%PYTHON%" -u "%~dp0parse_results.py" --runs-root "%ML_BENCH_OUT%"
  ) else (
    "%PYTHON%" -u "%~dp0parse_results.py" --runs-root "%ML_BENCH_OUT%" --extra-runs-root "%ML_BENCH_EXTRA_ROOT%"
  )
) else (
  echo [run_benchmark] sweep stopped with exit code %EXITCODE%
)

endlocal & exit /b %EXITCODE%
