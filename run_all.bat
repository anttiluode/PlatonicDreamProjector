@echo off
REM Platonic Dream Projector - all stages. Each stage is a separate process,
REM so Qwen and SDXL never share the GPU.
set RUN=runs\qwen17
set START=%1
if "%START%"=="" set START=dog

python jlens.py --model Qwen/Qwen3-1.7B --out %RUN% --check || goto :err
python fit_maps.py --run %RUN% || goto :err
python compare_fatigue.py --run %RUN% || goto :err
python dream.py --run %RUN% --start %START% --steps 10 || goto :err
python dream.py --run %RUN% --start %START% --steps 10 --map shuffled || goto :err
echo Done. Films are in %RUN%\dreams
goto :eof

:err
echo A stage failed - see the message above.
exit /b 1
