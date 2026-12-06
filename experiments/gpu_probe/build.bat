@echo off
rem Compila la prova GPU (serve il toolkit CUDA). Uso: experiments\gpu_probe\build.bat
setlocal
cd /d "%~dp0"
where cl >nul 2>nul
if errorlevel 1 (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
)
if not exist out mkdir out
rem le funzioni di dequantizzazione della CPU vengono dal motore, per il confronto
cl /nologo /O2 /arch:AVX2 /openmp /std:c17 /D_CRT_SECURE_NO_WARNINGS /I..\..\src /c ..\..\src\quant.c ..\..\src\util.c ..\..\src\gguf.c /Foout\ || exit /b 1
cl /nologo /O2 /arch:AVX512 /std:c17 /I..\..\src /c ..\..\src\quant_avx512.c /Foout\ || exit /b 1
nvcc -O2 -arch=sm_75 -o out\gpu_probe.exe gpu_probe.cu out\quant.obj out\util.obj out\gguf.obj out\quant_avx512.obj -lcublas -Xcompiler /openmp || exit /b 1
echo Build OK
