@echo off
setlocal
rem Collects a Windows release in ..\kame-win32.  Run it in the build directory
rem (the one with kame.exe), two levels below the source tree.
if not exist kame.exe (echo no kame.exe here: run this in the build directory & exit /b 1)
for %%d in (resources coremodules2 coremodules modules) do if not exist ..\kame-win32\%%d mkdir ..\kame-win32\%%d
copy *.dll ..\kame-win32\
copy kame.exe ..\kame-win32\
rem The launchers from the SOURCE tree: the copies beside a build are whatever was
rem put there once, and 9.1 went out with some older than its tag.
for %%f in (kame kame-msyspython kame-qtenv kame-msysenv) do (
    copy /Y ..\..\tools\%%f.bat ..\kame-win32\ >nul || (echo *** %%f.bat could not be copied: the release is NOT complete. & exit /b 1)
)
rem So does the translation: qmake deploys it on macOS and Linux only, and a build
rem directory has it just where somebody has put it by hand.
copy /Y ..\..\kame_*.qm ..\kame-win32\ >nul || (echo *** kame_ja.qm could not be copied: the release is NOT complete. & exit /b 1)
xcopy /S /Y resources\* ..\kame-win32\resources\
copy coremodules2\*.dll ..\kame-win32\coremodules2\
copy coremodules\*.dll ..\kame-win32\coremodules\
copy modules\*.dll ..\kame-win32\modules\
rem --- kame.pro's scriptfile.files, copied from the SOURCE tree.
rem     Windows qmake never deploys them (they sit in DISTFILES only), so the
rem     build tree's resources\ only ever holds whatever was hand-copied there
rem     once -- which is how a release shipped a jupyter_notebook_config.py and
rem     notebook_kame_kernel_manager.py predating the orphan-server watchdog and
rem     the working interrupt/restart overrides, and no kame_mcp_server.py at
rem     all.  Copying the whole set from source every time keeps that from
rem     silently rotting again; it mirrors the macOS Contents/Resources layout.
rem     kame_python_api.md / kame-9-en.md + media\ back the kame_api and
rem     kame_manual MCP tools.  plugin\ is for macOS parity -- it is inert on
rem     Windows (its .mcp.json invokes a POSIX-sh launcher).
rem     Shared with kame.pro's deployed_scripts.stamp rule, so a build tree
rem     and a release get exactly the same set.
call ..\..\tools\deploy_scripts.bat ..\kame-win32\resources
rem The bundled Python and MSYS2's DLLs, of the versions kame.exe was linked
rem against.  Last, to replace what `copy *.dll` and resources\ above still hold
rem of an older build.
call ..\..\tools\kame-msysenv.bat kame.exe
if errorlevel 1 (echo *** The release is NOT complete, see above. & exit /b 1)
"%MSYS2_PREFIX%\bin\python.exe" ..\..\tools\deploy_runtime.py . ..\kame-win32
if errorlevel 1 (echo *** The release is NOT complete, see above. & exit /b 1)
del /Q ..\kame-win32\qtdir.txt 2>nul
del /Q ..\kame-win32\kame.log 2>nul
del /Q ..\kame-win32\.qmake* 2>nul
rem __pycache__ is NESTED (python3.12\collections\, importlib\metadata\, ...),
rem so a single `rmdir resources\python*\__pycache__` cleared only the top
rem level and shipped the rest.  `for /d /r` walks every subdirectory.
rem (`remove` used to be here, but that is not a cmd command -- these deletes
rem  never ran, which is why qtdir.txt and kame.log kept reaching releases.)
for /d /r "..\kame-win32" %%d in (__pycache__) do @if exist "%%d" rd /S /Q "%%d"