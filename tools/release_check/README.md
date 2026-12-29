# Release check

Run it on each platform **before** the tag, on what will be handed out, not on
the build directory. Every fault of the Windows 9.1 and of the first 9.2 was in
the zip or in a second start, and none showed where KAME had been built.

A script decides whether it passed. The MCP server is one of the things to try,
and the way to look into a failure; it is not the judge.

| File | |
|---|---|
| `kame_check.py` | Runs inside KAME, on every platform: bundled Python, a new driver, `FileName` changes, `Dump` from several threads at once, saving a journal and opening it in a new KAME; with numpy, a Python driver taking data. No instrument needed. |
| `check_windows_zip.py` | Windows: compares the zip with the sources, looks at what its binaries need, then starts KAME from it with both launchers and runs `kame_check.py`, on the oldest and the newest Qt installed. |

Quit KAME first. The check opens it several times, and a KAME that finds
another one's `~/.kame.lock` stops at a question.

## All platforms

    tools/audit/run_audits.sh
    # the unit tests: ctest in the build directory of tests/

## Windows

    C:\msys64\ucrt64\bin\python.exe tools\release_check\check_windows_zip.py <zip>

About a minute; exit code 0 if everything passed. It compares with `HEAD`; for
an older zip give `--ref RELEASE_x_y`. Read the line `Not tried:` as well. Have
the oldest supported Qt installed (6.10, `MIN_QT` in the script) besides a new
one. If something failed, the folder it was unpacked in is kept and named.

## macOS, Linux

`<kame>` is `kame.app/Contents/MacOS/kame` of the `.app`, or the installed
binary. Quit KAME after each of the two. It is a copy that is run, because KAME
writes a `.log` beside a script.

    mkdir -p /tmp/kc && cp tools/release_check/kame_check.py /tmp/kc/
    KAME_CHECK_DIR=/tmp/kc KAME_CHECK_STAGE=save <kame> /tmp/kc/kame_check.py
    KAME_CHECK_DIR=/tmp/kc KAME_CHECK_STAGE=load <kame> /tmp/kc/kame_check.py
    grep -E '"(done|version|name|ok|detail)"' /tmp/kc/save.json /tmp/kc/load.json

Passed: `"done": true` in both, no `"ok": false`, and KAME did not crash on
quitting. Before the second is quit, call the MCP server's `tree`: it should
show the driver `P1`.

## By eye

- The main window, a driver's form and a graph; on a Japanese system, in Japanese.
- Saving a `.kam` from the menu and opening it again.
- An instrument on each kind of interface that changed since the last release.
- Windows: a PC that has never had MSYS2 on it.

## After the upload

Download the public files and compare their SHA-256 with those that were
checked. Only then change the download links in the top `README.md`.
