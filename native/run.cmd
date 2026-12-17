@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if not exist "%TORCH_ROOT%\lib\torch_cuda.dll" (
    echo Set TORCH_ROOT to the CUDA LibTorch SDK directory. 1>&2
    exit /b 1
)
if not exist "build\native\zipnerf.exe" (
    echo Build the app first with native\build.cmd. 1>&2
    exit /b 1
)
set "PATH=%TORCH_ROOT%\lib;%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%SystemRoot%\System32;%SystemRoot%"
"build\native\zipnerf.exe" %*
exit /b %errorlevel%
