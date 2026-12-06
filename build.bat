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
rem kernel AVX-512: compilati a parte, usati solo se la CPU li supporta
cl /nologo /O2 /Oi /arch:AVX512 /std:c17 /W3 /Isrc /c src\quant_avx512.c /Fobuild\quant_avx512.obj || exit /b 1

rem GPU via Vulkan: serve il Vulkan SDK solo per compilare (header e glslc).
rem Senza SDK si usa gpu_stub.c e il programma resta solo CPU.
if not defined VULKAN_SDK (
    for /d %%d in ("C:\VulkanSDK\*") do set "VULKAN_SDK=%%d"
)
set GPUSRC=src\gpu_stub.c
if defined VULKAN_SDK if exist "%VULKAN_SDK%\Bin\glslc.exe" (
    if not exist build\shaders mkdir build\shaders
    for %%t in (Q4_K Q5_K Q6_K Q8_0) do (
        for %%s in (dequant matmul mv) do (
            "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.2 -O -D%%t shaders\%%s.comp -mfmt=c -o build\shaders\%%s_%%t.spv.h || exit /b 1
        )
        rem prodotto int8: serve Vulkan 1.3 (shaderIntegerDotProduct)
        rem tre dimensioni di tile: 64 righe x 64 token, 128 x 32, 256 x 16 (pochi token per esperto)
        "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.3 -O -D%%t shaders\mmq.comp -mfmt=c -o build\shaders\mmq_%%t.spv.h || exit /b 1
        "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.3 -O -D%%t -DBM=128 -DBN=32 shaders\mmq.comp -mfmt=c -o build\shaders\mmqm_%%t.spv.h || exit /b 1
        "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.3 -O -D%%t -DBM=256 -DBN=16 shaders\mmq.comp -mfmt=c -o build\shaders\mmqs_%%t.spv.h || exit /b 1
    )
    "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.2 -O shaders\quantx.comp -mfmt=c -o build\shaders\quantx.spv.h || exit /b 1
    "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.2 -O -DSWIGLU shaders\quantx.comp -mfmt=c -o build\shaders\quantx_swiglu.spv.h || exit /b 1
    "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.2 -O shaders\combine.comp -mfmt=c -o build\shaders\combine.spv.h || exit /b 1
    set "GPUSRC=src\gpu_vk.c"
    set "CFLAGS=%CFLAGS% /I"%VULKAN_SDK%\Include" /Ibuild\shaders"
)
echo GPU: %GPUSRC%

set LIBSRC=src\gguf.c src\quant.c src\util.c src\tokenizer.c src\model.c src\expert_store.c src\json.c src\chat.c %GPUSRC% build\quant_avx512.obj

cl %CFLAGS% tools\l2e_inspect.c %LIBSRC% /Fe:build\l2e_inspect.exe || exit /b 1
cl %CFLAGS% tools\l2e_dump.c    %LIBSRC% /Fe:build\l2e_dump.exe    || exit /b 1
cl %CFLAGS% tools\l2e_bench.c   %LIBSRC% /Fe:build\l2e_bench.exe   || exit /b 1
cl %CFLAGS% tools\l2e_run.c      %LIBSRC% /Fe:build\l2e_run.exe      || exit /b 1
cl %CFLAGS% tools\l2e_tokenize.c %LIBSRC% /Fe:build\l2e_tokenize.exe || exit /b 1
cl %CFLAGS% tools\l2e_split.c    %LIBSRC% /Fe:build\l2e_split.exe    || exit /b 1
cl %CFLAGS% tools\l2e_server.c   %LIBSRC% /Fe:build\l2e_server.exe   || exit /b 1
cl %CFLAGS% tests\test_chat.c    %LIBSRC% /Fe:build\test_chat.exe    || exit /b 1
cl %CFLAGS% tests\test_kernels.c %LIBSRC% /Fe:build\test_kernels.exe || exit /b 1
cl %CFLAGS% tests\test_gpu.c     %LIBSRC% /Fe:build\test_gpu.exe     || exit /b 1

echo Build OK
