@echo off
rem Find the MSYS2 environment a kame.exe was built with.
rem   call "%~dp0kame-msysenv.bat" <path of kame.exe>
rem Sets MSYS2_PREFIX, KAME_PY (python3.x) and MSYS2_PYLIB; errorlevel 1 if there
rem is none.  Set MSYS2_PREFIX beforehand to name one.  Shared by
rem kame-msyspython.bat and mkzip.bat; the "kame-" prefix puts it into a release.
rem
rem kame.exe itself says what it needs, in its import table: libpython3.x.dll,
rem and by the name of Ruby's DLL also the C library.  An old MINGW64 beside
rem UCRT64 was taken before for a header it had, and the last python3.* found for
rem the library, whatever kame.exe was linked against.
set "KAME_PY="
set "MSYS2_PYLIB="
rem In quotes below: a ")" of the path, as in "kame (1)", would end the block.
if not exist "%~1" (
    echo "%~1" was not found.
    exit /b 1
)
if defined MSYS2_PREFIX (
    call :try "%MSYS2_PREFIX%" "%~1"
) else (
    rem Neither name in kame.exe: built without Ruby, so the Python decides.
    findstr /m /l /c:"x64-msvcrt-ruby" "%~1" >nul 2>&1 || call :try "C:\msys64\ucrt64" "%~1"
    if not defined KAME_PY findstr /m /l /c:"x64-ucrt-ruby" "%~1" >nul 2>&1 || call :try "C:\msys64\mingw64" "%~1"
)
if defined KAME_PY exit /b 0

echo No MSYS2 environment fits "%~1".
for /l %%n in (8,1,30) do findstr /m /l /c:"libpython3.%%n.dll" "%~1" >nul 2>&1 && echo   It was built with Python 3.%%n.
if defined MSYS2_PREFIX echo   MSYS2_PREFIX is %MSYS2_PREFIX%.
for %%f in ("C:\msys64\ucrt64\bin\libpython3.*.dll" "C:\msys64\mingw64\bin\libpython3.*.dll") do echo   MSYS2 has %%f
exit /b 1

rem :try <prefix> <kame.exe>  - take it if kame.exe imports the Python it has.
:try
for %%f in ("%~1\bin\libpython3.*.dll") do for /f "tokens=2 delims=." %%v in ("%%~nxf") do (
    if exist "%~1\lib\python3.%%v\os.py" findstr /m /l /c:"%%~nxf" "%~2" >nul 2>&1 && (
        set "MSYS2_PREFIX=%~f1"
        set "KAME_PY=python3.%%v"
        set "MSYS2_PYLIB=%~f1\lib\python3.%%v"
    )
)
exit /b 0
