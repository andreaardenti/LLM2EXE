@echo off
rem Prepara il pacchetto della release per Windows x64:
rem   dist\LLM2EXE-<versione>-win-x64.zip con gli exe, la DLL di OpenMP e la documentazione.
rem Uso: scripts\release.bat 0.8.0
rem Serve il Vulkan SDK: la release deve avere il supporto GPU (che resta opzionale a runtime).
setlocal
cd /d "%~dp0.."
if "%~1"=="" ( echo Uso: scripts\release.bat VERSIONE & exit /b 1 )
set "VER=%~1"
set "NAME=LLM2EXE-%VER%-win-x64"

where cl >nul 2>nul
if errorlevel 1 (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
)

if not exist build mkdir build
call "%~dp0..\build.bat" > build\release_build.log 2>&1
if errorlevel 1 ( type build\release_build.log & echo Compilazione fallita & exit /b 1 )
findstr /c:"GPU: src\gpu_vk.c" build\release_build.log >nul
if errorlevel 1 ( echo Vulkan SDK non trovato: la release va compilata con il supporto GPU & exit /b 1 )

set "OMP=%VCToolsRedistDir%x64\Microsoft.VC143.OpenMP\vcomp140.dll"
if not exist "%OMP%" ( echo Non trovo vcomp140.dll in "%OMP%" & exit /b 1 )

if exist "dist\%NAME%" rmdir /s /q "dist\%NAME%"
mkdir "dist\%NAME%"
for %%f in (l2e_run l2e_server l2e_split l2e_inspect l2e_tokenize l2e_bench test_kernels test_gpu) do (
    copy /y "build\%%f.exe" "dist\%NAME%\" >nul || exit /b 1
)
copy /y "%OMP%" "dist\%NAME%\" >nul || exit /b 1
copy /y LICENSE "dist\%NAME%\" >nul || exit /b 1
copy /y README.md "dist\%NAME%\" >nul || exit /b 1
copy /y README.it.md "dist\%NAME%\" >nul || exit /b 1
copy /y examples\opencode.json "dist\%NAME%\" >nul || exit /b 1

if exist "dist\%NAME%.zip" del "dist\%NAME%.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\%NAME%\*' -DestinationPath 'dist\%NAME%.zip'" || exit /b 1
rem fine riga "\n" (non "\r\n"): cosi' il file si verifica anche con sha256sum -c
powershell -NoProfile -Command "[IO.File]::WriteAllText('dist\%NAME%.zip.sha256', (Get-FileHash 'dist\%NAME%.zip' -Algorithm SHA256).Hash.ToLower() + '  %NAME%.zip' + [char]10)"
echo Pronto: dist\%NAME%.zip
type "dist\%NAME%.zip.sha256"
