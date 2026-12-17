@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined TORCH_ROOT (
    echo Set TORCH_ROOT to the CUDA-enabled LibTorch directory containing include and lib. 1>&2
    exit /b 1
)

if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto tools
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" goto missing_vs
for /f "usebackq delims=" %%v in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs=%%v"
if not defined vs goto missing_vs
call "%vs%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

:tools
set "tools=%VSINSTALLDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%tools%\CMake\bin;%tools%\Ninja;%PATH%"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
for %%t in (cl nvcc cmake ninja) do (
    where %%t.exe >nul 2>&1 || (
        echo Missing %%t.exe. Install the Visual Studio C++ and CMake tools and the CUDA Toolkit. 1>&2
        exit /b 1
    )
)

set "build=%~dp0..\build\native"
if not defined CMAKE_BUILD_PARALLEL_LEVEL set "CMAKE_BUILD_PARALLEL_LEVEL=4"
cmake -S "%~dp0.." -B "%build%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl "-DTORCH_ROOT:PATH=%TORCH_ROOT%"
if errorlevel 1 exit /b 1
cmake --build "%build%" --target zipnerf
exit /b %errorlevel%

:missing_vs
echo Run from an x64 Native Tools prompt or install Visual Studio with MSVC x64 tools. 1>&2
exit /b 1
