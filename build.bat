@echo off
pushd "%~dp0"

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

echo.
echo ============================================
echo    Building FastCompressor v5.0
echo    Streaming - Unlimited File Size
echo ============================================
echo.

set SRC=src\main.cpp src\compressor.cpp src\decompressor.cpp
set OUT=FastCompressor.exe
set INC=/I"include"
set OPT=/O2 /Oi /Ot /GL /fp:fast
set CFL=/EHsc /std:c++17 /MT /DNOMINMAX /W3

echo Compiling...
cl %CFL% %OPT% %INC% %SRC% /Fe:%OUT% /link /LTCG > build_log.txt 2>&1

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] See build_log.txt:
    type build_log.txt
    popd
    exit /b 1
)

echo [SUCCESS] %OUT%
del *.obj 2>nul
popd