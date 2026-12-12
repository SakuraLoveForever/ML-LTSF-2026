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

REM The script paths are resolved before the arguments are shifted: %0 is not
REM stable any more once shift has been used, so %~dp0 would point at the
REM current directory instead of the directory of this file.
set "DRIVER=%~dp0run_benchmark.py"
set "PARSER=%~dp0parse_results.py"

if "%PYTHON%"=="" set "PYTHON=E:\ml-ltsf-venv\Scripts\python.exe"
if "%ML_BENCH_OUT%"=="" set "ML_BENCH_OUT=E:\ml-ltsf-runs"

REM The phase is the first argument, but only when it names a phase: the
REM phase is passed with --phase and must not be repeated as a positional
REM argument.  The remaining arguments are collected one by one, because %*
REM would still contain the phase.
set "PHASE=all"
set "PHASEARG="
if /i "%~1"=="main"         set "PHASE=main" & set "PHASEARG=1"
if /i "%~1"=="ablation"    set "PHASE=ablation" & set "PHASEARG=1"
if /i "%~1"=="switches"    set "PHASE=switches" & set "PHASEARG=1"
if /i "%~1"=="freqloss"    set "PHASE=freqloss" & set "PHASEARG=1"
if /i "%~1"=="seeds"       set "PHASE=seeds" & set "PHASEARG=1"
if /i "%~1"=="sensitivity" set "PHASE=sensitivity" & set "PHASEARG=1"
if /i "%~1"=="efficiency"  set "PHASE=efficiency" & set "PHASEARG=1"
if /i "%~1"=="all"         set "PHASE=all" & set "PHASEARG=1"
if "%PHASEARG%"=="1" shift

set "ARGS="
:collect
if "%~1"=="" goto collected
set "ARGS=%ARGS% %1"
shift
goto collect
:collected

echo [run_benchmark] phase=%PHASE% out=%ML_BENCH_OUT%
"%PYTHON%" -u "%DRIVER%" --phase %PHASE% --out-root "%ML_BENCH_OUT%" %ARGS%
set "EXITCODE=%ERRORLEVEL%"

if "%EXITCODE%"=="0" (
  echo [run_benchmark] sweep finished, parsing results ...
  if "%ML_BENCH_EXTRA_ROOT%"=="" (
    "%PYTHON%" -u "%PARSER%" --runs-root "%ML_BENCH_OUT%"
  ) else (
    "%PYTHON%" -u "%PARSER%" --runs-root "%ML_BENCH_OUT%" --extra-runs-root "%ML_BENCH_EXTRA_ROOT%"
  )
) else (
  echo [run_benchmark] sweep stopped with exit code %EXITCODE%
)

endlocal & exit /b %EXITCODE%
