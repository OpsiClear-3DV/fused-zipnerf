@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined GARDEN_DATA (
    echo Set GARDEN_DATA to the Mip-NeRF 360 Garden dataset directory. 1>&2
    exit /b 1
)
if not defined GARDEN_FIELD (
    echo Set GARDEN_FIELD to the distilled width-64 checkpoint path. 1>&2
    exit /b 1
)
if not defined GARDEN_TEACHER (
    echo Set GARDEN_TEACHER to the width-128 teacher checkpoint path. 1>&2
    exit /b 1
)
call "%~dp0run.cmd" --viewer --data "%GARDEN_DATA%" --checkpoint "%GARDEN_FIELD%" ^
    --tensor-proposals --batch 589824 --warp-resample --optical-blend .4 --quantile-pad .85 ^
    --tile 4 --samples 36 36 16 --allocate 8 1 2 --checkerboard ^
    --teacher "%GARDEN_TEACHER%" --teacher-fp16-final-grid ^
    --teacher-tensor-proposals --teacher-samples 64 64 20 --teacher-quadrature 6 2 6 ^
    --refine-tiles 640 --refine-stride 4 %*
exit /b %errorlevel%
