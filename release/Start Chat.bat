@echo off
title PocketLLM
cd /d "%~dp0"
echo Starting PocketLLM. Your browser will open in a moment.
echo Keep this window open while you chat. Close it to stop.
echo.
pocketllm.exe serve --open --port 0 models\360M-q4.pllm
if errorlevel 1 pause
