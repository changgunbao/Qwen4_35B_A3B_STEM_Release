@echo off
setlocal
if not defined QWEN4_PYTHON set "QWEN4_PYTHON=python"
"%QWEN4_PYTHON%" "%~dp0launch_champion.py" %*
exit /b %errorlevel%
