@echo off
rem KAME launcher - Qt 6 llvm-mingw + MSYS2's CPython, which is the
rem one that can carry ipykernel/numpy and therefore the in-process Jupyter
rem kernel the MCP server attaches to.

call "%~dp0kame-qtenv.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
echo Qt: %QTDIR%

rem Same choice as kame.pri: a complete MINGW64 if there is one, else UCRT64,
rem which is all a new MSYS2 can offer.  Set MSYS2_PREFIX beforehand to override.
if not defined MSYS2_PREFIX (
    set "MSYS2_PREFIX=C:\msys64\mingw64"
    if not exist "C:\msys64\mingw64\include\gsl\gsl_math.h" if exist "C:\msys64\ucrt64\bin\python.exe" set "MSYS2_PREFIX=C:\msys64\ucrt64"
)
set "MSYS2_PYLIB="
for /d %%d in ("%MSYS2_PREFIX%\lib\python3.*") do set "MSYS2_PYLIB=%%~fd"
echo MSYS2: %MSYS2_PREFIX%

set "PATH=C:\msys64\usr\bin;%MSYS2_PREFIX%\bin;%MSYS2_PREFIX%\lib;%PATH%"
rem Deliberate, and unlike kame.bat: this build IS the MSYS2 interpreter.
rem Anything spawned from here that is a real CPython (the MCP server) must
rem strip PYTHONHOME/PYTHONPATH again - xpythonsupport.py does.
set "PYTHONHOME=%MSYS2_PREFIX%"
set "PYTHONPATH=%MSYS2_PYLIB%;%MSYS2_PYLIB%\site-packages;%MSYS2_PYLIB%\lib-dynload"

kame.exe %*
