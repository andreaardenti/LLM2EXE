@echo off
rem Compila LLM2EXE con MSVC (Visual Studio Build Tools 2022).
rem Uso: build.bat            -> compila tutto in build\
setlocal
cd /d "%~dp0"

where cl >nul 2>nul
if errorlevel 1 (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
)

if not exist build mkdir build

set CFLAGS=/nologo /O2 /Oi /arch:AVX2 /openmp /std:c17 /W3 /D_CRT_SECURE_NO_WARNINGS /Isrc /Fobuild\ /Fdbuild\
set LIBSRC=src\gguf.c src\quant.c src\util.c src\tokenizer.c src\model.c

cl %CFLAGS% tools\l2e_inspect.c %LIBSRC% /Fe:build\l2e_inspect.exe || exit /b 1
cl %CFLAGS% tools\l2e_dump.c    %LIBSRC% /Fe:build\l2e_dump.exe    || exit /b 1
cl %CFLAGS% tools\l2e_bench.c   %LIBSRC% /Fe:build\l2e_bench.exe   || exit /b 1
cl %CFLAGS% tools\l2e_run.c      %LIBSRC% /Fe:build\l2e_run.exe      || exit /b 1
cl %CFLAGS% tools\l2e_tokenize.c %LIBSRC% /Fe:build\l2e_tokenize.exe || exit /b 1
cl %CFLAGS% tests\test_kernels.c %LIBSRC% /Fe:build\test_kernels.exe || exit /b 1

echo Build OK
