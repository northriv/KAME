"""Put what a Windows KAME needs from MSYS2 beside kame.exe, for kame.bat.

usage: <MSYS2 prefix>\\bin\\python.exe tools\\deploy_runtime.py <build dir> [<release dir>]

Two things, into the release dir (or the build dir itself):
 - resources\\python3.x, the standard library of the Python that runs this script;
 - the MSYS2 DLLs that kame.exe, the modules and that library import, and
   the ones those import.
Both used to be copied by hand once, and a kame.exe linked against Python 3.14
got the library of 3.12.  The version is read off kame.exe now, and it is an
error if this Python is another one.  Called by mkzip.bat.

No site-packages: MSYS2's holds whatever the machine has installed.  numpy and
Jupyter are for kame-msyspython.bat.
"""
import glob, os, re, shutil, struct, sys

# Not for an embedded interpreter without a screen of its own, or tests.
SKIP_DIRS = {'__pycache__', 'site-packages', 'test', 'idlelib', 'tkinter',
             'turtledemo', 'ensurepip'}
SKIP_FILES = re.compile(r'(_tkinter|_curses\w*|_test\w*|_ctypes_test|xx\w*)\..*pyd$|turtle\.py$|.*\.a$')
# Qt's llvm-mingw kit brings its own; another build of them must not shadow it.
FROM_QT = {'libc++.dll', 'libunwind.dll'}


def imports(path, symbols_of=None):
    """Names of the DLLs a 64-bit PE file imports, or of the functions it takes
    from those whose name contains symbols_of."""
    with open(path, 'rb') as f:
        d = f.read()
    pe = struct.unpack_from('<I', d, 0x3c)[0]
    nsect, optsize = struct.unpack_from('<H', d, pe + 6)[0], struct.unpack_from('<H', d, pe + 20)[0]
    opt = pe + 24
    if d[pe:pe + 4] != b'PE\0\0' or struct.unpack_from('<H', d, opt)[0] != 0x20b:
        raise ValueError(path + ' is not a 64-bit PE file')
    sections = [struct.unpack_from('<IIII', d, opt + optsize + 40 * i + 8) for i in range(nsect)]

    def at(rva):
        for vsize, va, rawsize, raw in sections:
            if va <= rva < va + max(vsize, rawsize):
                return rva - va + raw
        raise ValueError(path + ': bad address')
    rva = struct.unpack_from('<I', d, opt + 112 + 8)[0]
    names = []
    p = at(rva) if rva else None
    while p is not None:
        name = struct.unpack_from('<I', d, p + 12)[0]
        if not name:
            break
        q = at(name)
        dll = d[q:d.index(b'\0', q)].decode('ascii')
        if symbols_of is None:
            names.append(dll)
        elif symbols_of in dll.lower():
            t = at(struct.unpack_from('<I', d, p)[0] or struct.unpack_from('<I', d, p + 16)[0])
            while (entry := struct.unpack_from('<Q', d, t)[0]):
                if not entry >> 63:  # else by ordinal
                    q = at(entry & 0x7fffffff) + 2
                    names.append(d[q:d.index(b'\0', q)].decode('ascii'))
                t += 8
        p += 20
    return names


def main(build, dest):
    msys_bin = os.path.join(sys.prefix, 'bin')
    stdlib = os.path.dirname(os.__file__)
    pyver = 'python%d.%d' % sys.version_info[:2]
    exe = os.path.join(build, 'kame.exe')
    linked = [n for n in imports(exe) if re.fullmatch(r'libpython3\.\d+\.dll', n)]
    if linked and linked[0] != 'lib%s.dll' % pyver:
        sys.exit('%s needs %s, but this is %s of %s.\n'
                 'Set MSYS2_PREFIX to the MSYS2 environment KAME was built with, or rebuild KAME.'
                 % (exe, linked[0], pyver, sys.prefix))

    if 'fclose' in imports(exe, 'ruby'):
        sys.exit(exe + ' takes fclose() from Ruby, as up to 9.1: it was not linked again since.\n'
                 'Clean the build tree and build it.')

    todo = [exe]
    for sub in ('coremodules', 'coremodules2', 'modules'):
        todo += glob.glob(os.path.join(build, sub, '*.dll'))

    if linked:
        target = os.path.join(dest, 'resources', pyver)
        n = 0
        for top, dirs, files in os.walk(stdlib):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('config-')]
            out = os.path.normpath(os.path.join(target, os.path.relpath(top, stdlib)))
            os.makedirs(out, exist_ok=True)
            for f in files:
                if not SKIP_FILES.match(f):
                    shutil.copy2(os.path.join(top, f), out)
                    n += 1
        print('  %s: %d files to %s' % (pyver, n, target))
        todo += glob.glob(os.path.join(target, 'lib-dynload', '*.pyd'))

    # MSYS2's DLLs, followed to the end.  All others are Windows' or Qt's.
    dlls = {}
    while todo:
        for name in imports(todo.pop()):
            path = os.path.join(msys_bin, name)
            if name.lower() not in dlls and name.lower() not in FROM_QT and os.path.isfile(path):
                dlls[name.lower()] = name
                todo.append(path)
    for name in dlls.values():
        shutil.copy2(os.path.join(msys_bin, name), dest)
    print('  %d DLLs of %s: %s' % (len(dlls), sys.prefix, ' '.join(sorted(dlls.values(), key=str.lower))))
    ruby = [n for n in imports(exe) if 'ruby' in n.lower() and n.lower() not in dlls]
    if ruby:
        sys.exit('%s needs %s, which is not in %s.' % (exe, ruby[0], msys_bin))

    # What an earlier build left.  In a release dir it came from the build dir,
    # where it stays; beside the build itself it is only mentioned.
    for old in glob.glob(os.path.join(dest, 'resources', 'python3.*')) + glob.glob(os.path.join(dest, 'libpython3.*.dll')):
        if not linked or os.path.basename(old) in (pyver, linked[0]):
            continue
        if os.path.samefile(build, dest):
            print('  not used by this kame.exe: ' + old)
        else:
            shutil.rmtree(old) if os.path.isdir(old) else os.remove(old)
            print('  removed, of another Python: ' + old)


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[-1])
