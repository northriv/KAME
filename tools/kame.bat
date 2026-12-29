@echo off
setlocal
rem KAME launcher - Qt 6 llvm-mingw + the bundled CPython under .\resources.

call "%~dp0kame-qtenv.bat" mingw
if errorlevel 1 (
    pause
    exit /b 1
)
echo Qt: %QTDIR%

rem `unset` is a Unix shell builtin, not a cmd command: the line that used to
rem be here printed "not recognized" and left any inherited PYTHONHOME in
rem place, pointing the bundled interpreter -- and the MCP server started from
rem it -- at a foreign standard library.
set "PYTHONHOME="
rem The library has to be of the very version of the DLL kame.exe was linked
rem against, so it goes by that one's name (both from deploy_runtime.py).
set "KAME_PYLIB="
for %%f in ("%~dp0libpython3.*.dll") do for /f "tokens=2 delims=." %%v in ("%%~nxf") do (
    if exist "%~dp0resources\python3.%%v\os.py" set "KAME_PYLIB=%~dp0resources\python3.%%v"
)
if not defined KAME_PYLIB (
    echo No bundled Python that fits this kame.exe: it takes libpython3.x.dll beside
    echo kame.exe and resources\python3.x of the same version.  A build tree gets them
    echo from tools\deploy_runtime.py; kame-msyspython.bat uses MSYS2's Python instead.
    pause
    exit /b 1
)
echo Python: %KAME_PYLIB%
set "PYTHONPATH=%KAME_PYLIB%;%KAME_PYLIB%\site-packages;%KAME_PYLIB%\lib-dynload"

rem To inspect the DLL closure:  C:\msys64\usr\bin\ldd.exe kame.exe
"%~dp0kame.exe" %*
