"""Release check of a Windows zip: the file itself, as a user will get it.

    C:\\msys64\\ucrt64\\bin\\python.exe tools\\release_check\\check_windows_zip.py <zip> [options]

    --ref REF     the commit or tag it is a release of (default: HEAD)
    --qt DIR      a Qt kit, ...\\llvm-mingw_64; may be repeated (default: the oldest
                  and the newest under C:\\Qt)
    --min-qt 6.N  the oldest Qt this release is said to run on (default: MIN_QT)
    --static      do not start KAME
    --keep        do not delete the folder it was unpacked in

Exit code 0 if everything passed.  What could not be tried is listed as skipped:
read that part too.  Quit KAME before; its windows open and close by themselves,
for about two minutes.

Each item stands for something that went wrong with 9.1 or 9.2, none of which
shows in a build directory on the machine that built it:
  - launchers older than the tag, no kame_ja.qm, '\\' in the names in the zip;
  - a kame.exe that only the newest Qt can run;
  - a bundled Python that does not fit kame.exe, or without its DLLs;
  - a module or a DLL missing: KAME starts without a word about it;
  - NI-488.2 and NI-DAQmx left out, as the PC that built 9.2 had neither;
  - fclose() taken from Ruby's C library;
  - a second start that failed, on what the first had put into qtdir.txt;
  - MSYS2's Qt 6 loaded instead of Qt's own.
What KAME itself has to do is in kame_check.py, which runs on every platform.
"""
import argparse, ctypes, glob, json, os, re, shutil, struct, subprocess, sys, tempfile, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.dont_write_bytecode = True
from deploy_runtime import imports

MIN_QT = '6.10'  # README.md and INSTALL.win32 say so.
MODULE_DIRS = ('coremodules', 'coremodules2', 'modules')
SYSTEM_PATH = r'C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0'
LOCK = os.path.join(os.path.expanduser('~'), '.kame.lock')
START_SEC, RUN_SEC, CLOSE_SEC = 30, 90, 20
#What a module has or has not by what was installed where it was built.  It is
#built and loaded without, too, and nothing tells.
BUILT_IN = (('NI-488.2', 'charinterface', 'NI4882.DLL'.encode('utf-16le')),
            ("KAME's own NI USB-GPIB driver", 'charinterface', b'NiGpibDriver'),
            ('NI-DAQmx', 'nidaq', b'nicaiu.dll'))
#DLLs of drivers which not every PC has: a module that needs one is not loaded there.
OPTIONAL_DLLS = {'nicaiu.dll', 'dwf.dll'}

failed, skipped = [], []


def win(path):
    """MSYS2's Python joins paths with '/' when it is started from its shell."""
    return os.path.abspath(path).replace('/', '\\')


def norm(path):
    return win(path).lower()


def result(ok, name, detail=''):
    print('%-7s %s%s' % ('ok' if ok else 'FAILED', name, ': ' + str(detail) if detail != '' else ''), flush=True)
    if not ok:
        failed.append(name)
    return ok


def skip(name, why):
    print('%-7s %s: %s' % ('skipped', name, why), flush=True)
    skipped.append(name)


# ---- the zip against the sources ------------------------------------------

def git(*args):
    return subprocess.run(('git', '-C', SRC) + args, check=True, capture_output=True).stdout


def expected_files(ref):
    """{path in the release: path in the repository}, of all that is copied as it is."""
    names = git('ls-tree', '-r', '--name-only', '-z', ref).decode('utf-8').split('\0')
    out = {}
    for n in names:
        if re.fullmatch(r'tools/kame[^/]*\.bat', n) or re.fullmatch(r'kame_\w+\.qm', n):
            out[os.path.basename(n)] = n
        elif n.startswith('doc/manual/media/'):
            out['resources/media/' + n[len('doc/manual/media/'):]] = n
        elif n.startswith('kame/script/plugin/'):
            out['resources/plugin/' + n[len('kame/script/plugin/'):]] = n
    out['resources/kame-9-en.md'] = 'doc/manual/kame-9-en.md'
    listed = re.findall(r'^\s*"(script\\[^"]+)"', git('show', ref + ':tools/deploy_scripts.bat').decode('utf-8'), re.M)
    for n in listed:
        n = n.replace('\\', '/')
        out['resources/' + os.path.basename(n)] = 'kame/' + n
    return out


def expected_modules(ref):
    """SUBDIRS of modules.pro: each is one DLL, on Windows all of them."""
    text = git('show', ref + ':modules/modules.pro').decode('utf-8').replace('\r', '')
    text = re.sub(r'#.*', r'\\', text)  # A comment does not end the list.
    listed = re.search(r'^SUBDIRS\s*\+?=(.*?[^\\\n])\n', text, re.M | re.S)[1]
    return set(listed.replace('\\', ' ').split())


def check_files(zip_path, dest, ref):
    with zipfile.ZipFile(zip_path) as z:
        names = [i.orig_filename for i in z.infolist()]
        result(not any('\\' in n for n in names), 'names in the zip', '%d files' % len(names))
        tops = {re.split(r'[/\\]', n)[0] for n in names}
        if not result(len(tops) == 1, 'one folder in the zip', ', '.join(sorted(tops)[:5])):
            return None
        bad = z.testzip()
        result(bad is None, 'the zip is intact', bad or '')
        z.extractall(dest)
    rel = os.path.join(dest, tops.pop())

    want = expected_files(ref)
    missing, differ = [], []
    for name, source in sorted(want.items()):
        path = os.path.join(rel, *name.split('/'))
        if not os.path.isfile(path):
            missing.append(name)
            continue
        with open(path, 'rb') as f:
            #Line ends are the checkout's business.
            if f.read().replace(b'\r\n', b'\n') != git('show', '%s:%s' % (ref, source)).replace(b'\r\n', b'\n'):
                differ.append(name)
    result(not missing and not differ, 'files as in %s' % ref,
           '%d compared%s%s' % (len(want), '; missing: ' + ', '.join(missing[:9]) if missing else '',
                                '; other contents: ' + ', '.join(differ[:9]) if differ else ''))
    have = {re.sub(r'^lib|\.dll$', '', os.path.basename(f)) for d in MODULE_DIRS for f in glob.glob(os.path.join(rel, d, '*.dll'))}
    want = expected_modules(ref)
    result(have == want, 'the modules of modules.pro', '%d%s%s' % (len(have),
           '; missing: ' + ', '.join(sorted(want - have)) if want - have else '',
           '; not in modules.pro: ' + ', '.join(sorted(have - want)) if have - want else ''))
    left = [os.path.relpath(os.path.join(top, n), rel) for top, dirs, files in os.walk(rel) for n in dirs + files
            if n in ('qtdir.txt', 'kame.log', '__pycache__', 'site-packages') or n.startswith('.qmake')]
    result(not left, 'nothing of the build machine left in it', ', '.join(left[:5]))
    return rel


# ---- the binaries against the Qt kits -------------------------------------

def exports(path):
    """Names a 64-bit PE file exports."""
    with open(path, 'rb') as f:
        d = f.read()
    pe = struct.unpack_from('<I', d, 0x3c)[0]
    nsect, optsize = struct.unpack_from('<H', d, pe + 6)[0], struct.unpack_from('<H', d, pe + 20)[0]
    opt = pe + 24
    sections = [struct.unpack_from('<IIII', d, opt + optsize + 40 * i + 8) for i in range(nsect)]

    def at(rva):
        for vsize, va, rawsize, raw in sections:
            if va <= rva < va + max(vsize, rawsize):
                return rva - va + raw
        raise ValueError(path + ': bad address')
    rva = struct.unpack_from('<I', d, opt + 112)[0]
    if not rva:
        return set()
    p = at(rva)
    count, table = struct.unpack_from('<I', d, p + 24)[0], at(struct.unpack_from('<I', d, p + 32)[0])
    out = set()
    for i in range(count):
        q = at(struct.unpack_from('<I', d, table + 4 * i)[0])
        out.add(d[q:d.index(b'\0', q)].decode('ascii'))
    return out


def qt_version(kit):
    m = re.search(r'(\d+)\.(\d+)\.(\d+)', os.path.basename(os.path.dirname(os.path.abspath(kit))))
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def installed_kits():
    """Those under C:\\Qt, the newest last."""
    return sorted((win(k) for k in glob.glob(r'C:\Qt\6.*\llvm*_64') if os.path.isfile(k + r'\bin\Qt6Core.dll')), key=qt_version)


def check_binaries(rel, kits, min_qt):
    exe = os.path.join(rel, 'kame.exe')
    files = [exe] + [f for d in MODULE_DIRS for f in glob.glob(os.path.join(rel, d, '*.dll'))]
    tags = {int(m[1]) for f in files for s in imports(f, 'qt6core') if (m := re.fullmatch(r'qt_version_tag_6_(\d+)', s))}
    need = max(tags, default=0)
    result(tags and need <= int(min_qt.split('.')[1]), 'runs with Qt %s' % min_qt, 'needs 6.%d or newer' % need)
    result('fclose' not in imports(exe, 'ruby'), "fclose() is not Ruby's")
    linked = [n for n in imports(exe) if re.fullmatch(r'libpython3\.\d+\.dll', n)]
    lib = os.path.join(rel, 'resources', linked[0][3:-4], 'os.py') if linked else ''
    result(linked and os.path.isfile(os.path.join(rel, linked[0])) and os.path.isfile(lib),
           'the bundled Python fits kame.exe', linked[0] if linked else 'kame.exe has no Python')
    for name, module, mark in BUILT_IN:
        found = [f for f in files if os.path.basename(f).lower() in (module + '.dll', 'lib%s.dll' % module)]
        with open(found[0] if found else os.devnull, 'rb') as f:
            result(mark in f.read(), name + ' is built in', module)
    #Not from the PATH of this machine: from the release, Qt or Windows.
    beside = {n.lower() for n in os.listdir(rel)} | {os.path.basename(f).lower() for f in files}
    beside |= {n.lower() for n in os.listdir(os.path.join(kits[0], 'bin'))} | {n.lower() for n in os.listdir(r'C:\Windows\System32')}
    every = [os.path.join(top, n) for top, _, names in os.walk(rel) for n in names if n.lower().endswith(('.exe', '.dll', '.pyd'))]
    lacking = {dll: os.path.basename(f) for f in every for dll in imports(f)
               if dll.lower() not in beside | OPTIONAL_DLLS and not dll.lower().startswith(('api-ms-win-', 'ext-ms-'))}
    result(not lacking, 'every DLL that is needed', '%d files looked at%s' % (
           len(every), ''.join('; no %s for %s' % i for i in list(lacking.items())[:5])))
    for kit in kits:
        dlls = {os.path.basename(f).lower(): f for p in ('Qt6*.dll', 'libc++.dll', 'libunwind.dll')
                for f in glob.glob(os.path.join(kit, 'bin', p))}
        known, missing, n = {}, {}, 0
        for f in files:
            for dll in imports(f):
                low = dll.lower()
                if low not in dlls:
                    if low.startswith('qt6'):
                        missing[dll] = os.path.basename(f)
                    continue
                if low not in known:
                    known[low] = exports(dlls[low])
                for s in imports(f, low):
                    n += 1
                    if s not in known[low]:
                        missing[s] = os.path.basename(f)
        result(n and not missing, 'functions taken from Qt %d.%d.%d' % qt_version(kit),
               '%d, missing %d%s' % (n, len(missing), ': ' + ', '.join(list(missing)[:4]) if missing else ''))


# ---- the launchers ---------------------------------------------------------

def environment(**more):
    """That of a machine which has nothing on its PATH."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(('PYTHON', 'QT', 'MSYS', 'KAME', 'VIRTUAL_ENV', 'NODEFAULTCURRENTDIRECTORY'))}
    env = {k: v for k, v in env.items() if k.upper() != 'PATH'}
    env['PATH'] = SYSTEM_PATH
    env.update(more)
    return env


def launcher(rel, bat, arg, env, out):
    return subprocess.Popen('cmd.exe /d /s /c ""%s" "%s""' % (win(os.path.join(rel, bat)), arg), cwd=win(rel), env=env,
                            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)


def set_qt(rel, kit):
    """None: let the launcher search."""
    path = os.path.join(rel, 'qtdir.txt')
    if kit:
        with open(path, 'w', newline='') as f:
            f.write(win(os.path.join(kit, 'bin', 'Qt6Core.dll')) + '\r\n')
    elif os.path.exists(path):
        os.remove(path)


def check_foreign_qt(rel, dest, kit):
    """Which Qt6Core.dll comes first with kame-msyspython.bat, when MSYS2 has a Qt 6 too?

    where.exe stands in for kame.exe and reports it; the names the launcher
    looks for in kame.exe are appended to it.
    """
    stub, msys = os.path.join(dest, 'stub'), os.path.join(dest, 'stub msys2')
    for d in (stub, os.path.join(msys, 'bin'), os.path.join(msys, 'lib', 'python3.14')):
        os.makedirs(d)
    for f in glob.glob(os.path.join(rel, '*.bat')):
        shutil.copy(f, stub)
    exe = os.path.join(stub, 'kame.exe')
    shutil.copyfile(r'C:\Windows\System32\where.exe', exe)
    with open(exe, 'ab') as f:
        f.write(b'libpython3.14.dll\0x64-ucrt-ruby400.dll\0')
    for f in ('bin/libpython3.14.dll', 'bin/Qt6Core.dll', 'lib/python3.14/os.py'):
        open(os.path.join(msys, f), 'w').close()
    set_qt(stub, kit)
    log = os.path.join(dest, 'stub.txt')
    with open(log, 'w') as out:
        launcher(stub, 'kame-msyspython.bat', 'Qt6Core.dll', environment(MSYS2_PREFIX=win(msys)), out).wait(30)
    with open(log, errors='replace') as f:
        found = [l.strip() for l in f if l.strip().lower().endswith(r'\bin\qt6core.dll') and ': ' not in l]
    both = len(found) > 1 and any(norm(l).startswith(norm(msys)) for l in found)
    result(both and norm(found[0]).startswith(norm(kit)), "Qt's own DLLs before MSYS2's",
           found[0] if found else 'the launcher found none')


# ---- KAME itself -----------------------------------------------------------

user32, kernel32 = ctypes.WinDLL('user32'), ctypes.WinDLL('kernel32')
kernel32.OpenProcess.restype = ctypes.c_void_p
for f in (kernel32.WaitForSingleObject, kernel32.CloseHandle):
    f.argtypes = [ctypes.c_void_p] + [ctypes.c_uint32] * (f is kernel32.WaitForSingleObject)


def is_running(pid):
    h = kernel32.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
    if not h:
        return False
    try:
        return kernel32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT
    finally:
        kernel32.CloseHandle(h)


def running_kames():
    out = subprocess.run(['tasklist', '/fo', 'csv', '/nh', '/fi', 'imagename eq kame.exe'], capture_output=True, text=True).stdout
    return [int(m) for m in re.findall(r'^"kame\.exe","(\d+)"', out, re.M | re.I)]


def close_windows(pid):
    """What a click on the close button does."""
    proto = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)

    def each(hwnd, _):
        owner = ctypes.c_uint32()
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(ctypes.c_void_p(hwnd)) \
                and user32.GetWindowTextLengthW(ctypes.c_void_p(hwnd)):
            user32.PostMessageW(ctypes.c_void_p(hwnd), 0x10, None, None)  # WM_CLOSE
        return 1
    user32.EnumWindows(proto(each), None)


def read_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def ask_kernel(pid):
    """Through Jupyter, as the MCP server does."""
    from jupyter_client import BlockingKernelClient
    from jupyter_core.paths import jupyter_runtime_dir
    end, found = time.time() + START_SEC, []
    while time.time() < end and not found:
        found = glob.glob(os.path.join(jupyter_runtime_dir(), 'kernel-%d*.json' % pid))
        time.sleep(0.3)
    if not found:
        return False, 'no kernel'
    kc = BlockingKernelClient(connection_file=found[0])
    kc.load_connection_file()
    kc.start_channels()
    try:
        kc.wait_for_ready(timeout=30)
        got = kc.execute('import numpy', user_expressions={'width': 'float(str(Root()["Drivers"]["P1"]["Width"]))'},
                         reply=True, timeout=30)['content']
        value = got.get('user_expressions', {}).get('width', {}).get('data', {}).get('text/plain')
        return value == '1.25', 'Root()["Drivers"]["P1"]["Width"] is %s %s' % (value, got.get('evalue', ''))
    finally:
        kc.stop_channels()


def run_kame(rel, bat, kit, stage, out_dir, modules, kernel=False):
    what = '%s, Qt %d.%d.%d, %s' % ((bat,) + qt_version(kit) + (stage,))
    report = os.path.join(out_dir, stage + '.json')
    if os.path.exists(report):
        os.remove(report)
    #A copy: KAME writes a .log beside the script it runs.
    script = shutil.copy(os.path.join(HERE, 'kame_check.py'), out_dir)
    log = os.path.join(out_dir, 'launcher.txt')
    with open(log, 'w') as out:
        p = launcher(rel, bat, win(script),
                     environment(KAME_CHECK_DIR=win(out_dir), KAME_CHECK_STAGE=stage), out)
    start, r = time.time(), {}
    while p.poll() is None and not r.get('done') and time.time() - start < (RUN_SEC if r else START_SEC):
        time.sleep(0.3)
        r = read_json(report)
    pid = r.get('pid')
    if not pid:
        ours = running_kames()
        if p.poll() is None and ours:
            result(False, what, 'KAME started, but its check did not; still open, pid %s' % ours)
            raise SystemExit('Close that KAME, then try again.')
        code = p.wait(CLOSE_SEC)
        with open(log, errors='replace') as f:
            tail = ' / '.join(l.strip() for l in f.readlines()[-3:])
        result(False, what, 'did not start, exit code 0x%08X: %s' % (code & 0xffffffff, tail))
        return remove_dead_lock()
    for i in r['items']:
        result(i['ok'], '%s: %s' % (what, i['name']), i['detail'].strip().splitlines()[-1] if i['detail'] else '')
    if r.get('done'):
        check_libraries(what, rel, bat, kit, r['libraries'], modules)
        if kernel:
            try:
                ok, detail = ask_kernel(pid)
            except Exception as e:
                ok, detail = False, repr(e)
            result(ok, what + ': Jupyter', detail)
    end = time.time() + CLOSE_SEC
    while p.poll() is None and time.time() < end:
        close_windows(pid)
        time.sleep(1)
    if p.poll() is None:
        result(False, what + ': quit', 'it did not, and is still open, pid %d' % pid)
        raise SystemExit('Close that KAME, then try again.')
    result(r.get('done') and p.returncode == 0 and not os.path.exists(LOCK), what + ': quit',
           'exit code 0x%08X%s' % (p.returncode & 0xffffffff, '' if r.get('done') else ', before the check was done'))
    remove_dead_lock()


def remove_dead_lock():
    """That of a KAME which this script started and which crashed: there was none before."""
    if os.path.exists(LOCK):
        with open(LOCK, errors='replace') as f:
            m = re.match(r'pid (\d+) ', f.read())
        if not m or is_running(int(m[1])):
            raise SystemExit(LOCK + ' belongs to another KAME: quit it, then try again.')
        os.remove(LOCK)


def check_libraries(what, rel, bat, kit, libraries, modules):
    low = [norm(l) for l in libraries]
    base, own = norm(os.path.join(kit, 'bin')) + '\\', norm(rel) + '\\'
    foreign = [l for l in low if re.match(r'qt6|libc\+\+\.dll|libunwind\.dll', l.rsplit('\\', 1)[1]) and not l.startswith(base)]
    result(base + 'qt6core.dll' in low and not foreign, what + ': Qt and libc++', ', '.join(foreign[:3]) or base)
    n = sum(l.startswith(own) and l[len(own):].split('\\')[0] in MODULE_DIRS for l in low)
    result(n == modules, what + ': modules', '%d of %d loaded' % (n, modules))
    if bat == 'kame.bat':
        msys = [l for l in low if 'msys' in l[len(own) if l.startswith(own) else 0:]]
        result(not msys, what + ': nothing from MSYS2', ', '.join(msys[:3]))


def check_running(rel, dest, kits):
    absent = {n for n in OPTIONAL_DLLS if not os.path.exists(os.path.join(r'C:\Windows\System32', n))}
    modules = 0
    for f in (f for d in MODULE_DIRS for f in glob.glob(os.path.join(rel, d, '*.dll'))):
        lacking = absent & {n.lower() for n in imports(f)}
        if lacking:
            skip('loading ' + os.path.basename(f), 'no %s on this PC' % ', '.join(lacking))
        modules += not lacking
    env = os.path.join(rel, 'kame-msysenv.bat')
    msys = subprocess.run('cmd.exe /d /s /c ""%s" "%s""' % (win(env), win(os.path.join(rel, 'kame.exe'))),
                          env=environment(), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    try:
        import jupyter_client
    except ImportError:
        jupyter_client = None
    installed = installed_kits()
    for kit in sorted(kits, key=qt_version, reverse=True):
        out_dir = os.path.join(dest, 'out %d.%d.%d' % qt_version(kit))
        os.makedirs(out_dir)
        #The newest is what the launcher has to find by itself, and to find again the second time.
        set_qt(rel, None if installed and norm(kit) == norm(installed[-1]) else kit)
        run_kame(rel, 'kame.bat', kit, 'save', out_dir, modules)
        if not os.path.exists(os.path.join(out_dir, 'check.kamj')):
            skip('opening the journal with Qt %d.%d.%d' % qt_version(kit), 'none was saved')
            continue
        run_kame(rel, 'kame.bat', kit, 'load', out_dir, modules)
        if msys.returncode:
            skip('kame-msyspython.bat', msys.stdout.strip().splitlines()[0])
        else:
            run_kame(rel, 'kame-msyspython.bat', kit, 'load', out_dir, modules, kernel=bool(jupyter_client))
            if not jupyter_client:
                skip('Jupyter', 'no jupyter_client in ' + sys.executable)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('zip')
    a.add_argument('--ref', default='HEAD')
    a.add_argument('--qt', action='append')
    a.add_argument('--min-qt', default=MIN_QT)
    a.add_argument('--static', action='store_true')
    a.add_argument('--keep', action='store_true')
    a = a.parse_args()
    if not a.static and (os.path.exists(LOCK) or running_kames()):
        sys.exit('KAME is running, or one that crashed left %s: this check would disturb it, or wait for it.' % LOCK)
    kits = [win(k) for k in a.qt or []]
    if not kits:
        kits = installed_kits()
        kits = kits[:1] + kits[1:][-1:]
    for k in kits:
        if not os.path.isfile(os.path.join(k, 'bin', 'Qt6Core.dll')):
            sys.exit(k + ' is no Qt kit.')
    if not kits:
        sys.exit('No Qt kit: name one with --qt.')

    #A space in the path, as in many user names.
    dest = win(tempfile.mkdtemp(prefix='kame check '))
    print('%s, unpacked in %s' % (a.zip, dest))
    try:
        rel = check_files(a.zip, dest, a.ref)
        if rel:
            check_binaries(rel, kits, a.min_qt)
            if '%d.%d' % qt_version(kits[0])[:2] != a.min_qt:
                skip('Qt ' + a.min_qt, 'not installed here; the oldest is %d.%d.%d' % qt_version(kits[0]))
            check_foreign_qt(rel, dest, kits[-1])
            if a.static:
                skip('starting KAME', '--static')
            else:
                check_running(rel, dest, kits)
    finally:
        if a.keep or failed:
            print('Kept: ' + dest)
        else:
            shutil.rmtree(dest, ignore_errors=True)
    print('\n%s%s' % ('%d FAILED: %s' % (len(failed), '; '.join(failed)) if failed else 'All passed.',
                      '\nNot tried: ' + '; '.join(skipped) if skipped else ''))
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
