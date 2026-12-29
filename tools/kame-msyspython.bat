@echo off
setlocal
rem KAME launcher - Qt 6 llvm-mingw + MSYS2's CPython, which is the
rem one that can carry ipykernel/numpy and therefore the in-process Jupyter
rem kernel the MCP server attaches to.

call "%~dp0kame-qtenv.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
echo Qt: %QTDIR%

call "%~dp0kame-msysenv.bat" "%~dp0kame.exe"
if errorlevel 1 (
    echo kame.bat needs no MSYS2, if this folder has resources\python3.x.
    pause
    exit /b 1
)
echo MSYS2: %MSYS2_PREFIX%, %KAME_PY%

rem Qt's own bin stays in front.  MSYS2's Qt 6, which qtconsole and others bring
rem along, has DLLs of the same names built by GCC, and kame.exe cannot use them.
rem Qt's Tools stay behind: they hold another libffi and another Python.
set "PATH=%QTDIR%\bin;%MSYS2_PREFIX%\bin;%MSYS2_PREFIX%\lib;C:\msys64\usr\bin;%PATH%"
rem Deliberate, and unlike kame.bat: this build IS the MSYS2 interpreter.
rem Anything spawned from here that is a real CPython (the MCP server) must
rem strip PYTHONHOME/PYTHONPATH again - xpythonsupport.py does.
set "PYTHONHOME=%MSYS2_PREFIX%"
set "PYTHONPATH=%MSYS2_PYLIB%;%MSYS2_PYLIB%\site-packages;%MSYS2_PYLIB%\lib-dynload"

"%~dp0kame.exe" %*
