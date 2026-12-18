@echo off
title PocketLLM benchmark
cd /d "%~dp0"
echo Measuring this computer. This takes a few minutes. Close other programs for good numbers.
> benchmark.txt echo PocketLLM benchmark, %DATE% %TIME%
>> benchmark.txt echo Processor: %PROCESSOR_IDENTIFIER%, %NUMBER_OF_PROCESSORS% threads
for %%m in (135M-q4 360M-q4) do (
  for %%t in (1 2 4 6) do (
    if %%t LEQ %NUMBER_OF_PROCESSORS% (
      echo %%m with %%t threads
      >> benchmark.txt echo.
      >> benchmark.txt echo %%m, %%t threads:
      >> benchmark.txt pocketllm.exe bench --threads %%t --prompt 128 --generate 64 models\%%m.pllm 2>nul
      >> benchmark.txt pocketllm.exe bench --threads %%t --prompt 1536 --generate 32 --runs 1 models\%%m.pllm 2>nul
    )
  )
)
echo.
type benchmark.txt
echo.
echo Saved to benchmark.txt
if not "%1"=="/nopause" pause
