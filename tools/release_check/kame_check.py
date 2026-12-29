# Release check, the part that runs INSIDE KAME, on every platform.
#
# Give a copy of it (KAME writes a .log beside a script) to KAME as the positional
# argument, twice, with the same directory:
#
#     KAME_CHECK_DIR=/tmp/kc KAME_CHECK_STAGE=save  <kame> /tmp/kc/kame_check.py
#     KAME_CHECK_DIR=/tmp/kc KAME_CHECK_STAGE=load  <kame> /tmp/kc/kame_check.py
#
# <kame> is what a user starts: kame.app/Contents/MacOS/kame of the .app that is
# to be shipped, the installed binary on Linux, kame.bat on Windows (where
# check_windows_zip.py does all this).  Quit KAME after each, and look at
# <dir>/save.json and <dir>/load.json: the check is done when "done" is true, and
# passed when every "ok" in it is.  Nothing here needs an instrument or numpy.
#
# save: creates a driver, changes a graph's FileName over and over, touches Dump
#       from several threads at once, saves a journal.
# load: a KAME started anew opens that journal and must find the same values.
import json, os, sys, threading, time, traceback

DIR = os.path.abspath(os.environ.get('KAME_CHECK_DIR') or 'kame_check_out')
STAGE = os.environ.get('KAME_CHECK_STAGE') or 'save'
FILE_CHANGES, THREADS, TOUCHES = 30, 4, 100
VALUES = {'Width': 1.25, 'FromTrig': -0.75, 'FFTLen': 4096}


class Report:
	"""Rewritten after every item, so that a crash leaves what came before it."""
	def __init__(self):
		self.d = {'stage': STAGE, 'pid': os.getpid(), 'done': False, 'items': []}
		self.write()
	def write(self):
		path = os.path.join(DIR, STAGE + '.json')
		with open(path + '.tmp', 'w', encoding='utf-8') as f:
			json.dump(self.d, f, ensure_ascii=False, indent=1)
		for i in range(100):
			try:
				os.replace(path + '.tmp', path)
				return
			except PermissionError: #Windows: check_windows_zip.py is just reading it.
				time.sleep(0.02)
		raise PermissionError(path)
	def item(self, name, func):
		try:
			ok, detail = func()
		except Exception:
			ok, detail = False, traceback.format_exc()
		self.d['items'].append({'name': name, 'ok': bool(ok), 'detail': str(detail)})
		self.write()
		return ok


def loaded_libraries():
	"""Paths of every shared library in this process."""
	import ctypes
	if os.name == 'nt':
		from ctypes import wintypes
		k = ctypes.WinDLL('kernel32', use_last_error=True)
		k.GetCurrentProcess.restype = wintypes.HANDLE
		k.K32EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
		k.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
		mods, need = (wintypes.HMODULE * 4096)(), wintypes.DWORD()
		if not k.K32EnumProcessModules(k.GetCurrentProcess(), mods, ctypes.sizeof(mods), ctypes.byref(need)):
			raise ctypes.WinError(ctypes.get_last_error())
		out, buf = [], ctypes.create_unicode_buffer(4096)
		for m in mods[:need.value // ctypes.sizeof(wintypes.HMODULE)]:
			if k.GetModuleFileNameW(m, buf, len(buf)):
				out.append(buf.value)
		return out
	if sys.platform == 'darwin':
		c = ctypes.CDLL(None)
		c._dyld_get_image_name.restype = ctypes.c_char_p
		return [c._dyld_get_image_name(i).decode() for i in range(c._dyld_image_count())]
	with open('/proc/self/maps') as f:
		return sorted({l.split(None, 5)[5].strip() for l in f if '.so' in l})


def is_open(path):
	"""Does this process still hold the file?"""
	if os.name == 'nt':
		try:
			os.replace(path, path + '.moved') #refused while a stream has it.
			return False
		except PermissionError:
			return True
	want = os.stat(path)
	for fd in range(3, 1024):
		try:
			st = os.fstat(fd)
		except OSError:
			continue
		if (st.st_dev, st.st_ino) == (want.st_dev, want.st_ino):
			return True
	return False


def wait_for(cond, sec):
	end = time.time() + sec
	while not cond() and time.time() < end:
		time.sleep(0.05)
	return cond()


def python_works():
	#The ones that need a DLL of their own: the library alone is not enough.
	import bz2, ctypes, decimal, hashlib, lzma, multiprocessing, sqlite3, ssl, zlib
	import xml.parsers.expat
	hashlib.sha256(b'kame').hexdigest()
	sqlite3.connect(':memory:').execute('select 1').fetchone()
	return True, 'Python ' + sys.version.split()[0]


def create_driver():
	drv = Root()['Drivers'].createByTypename('NMRPulseAnalyzer', 'P1')
	for k, v in VALUES.items():
		drv[k] = v
	return values_of(drv)


def values_of(drv):
	got = {k: float(str(drv[k])) for k in VALUES}
	return got == {k: float(v) for k, v in VALUES.items()}, got


def file_changes():
	"""9.1 closed each file with another C library than it was opened by: it
	stayed open, or KAME crashed, depending on the number of the descriptor."""
	g = Root()['Drivers']['P1']['Wave']
	prev, left, missing = None, 0, 0
	for i in range(FILE_CHANGES):
		p = os.path.join(DIR, 'dump%02d.dat' % i)
		g['FileName'] = p
		missing += not wait_for(lambda: os.path.exists(p), 3)
		g['Dump'].touch()
		time.sleep(0.05)
		left += bool(prev and is_open(prev))
		prev = p
	return not left and not missing, '%d changes, %d files left open, %d not made' % (FILE_CHANGES, left, missing)


def dump_race():
	"""Two dumps touched at once deleted one thread twice, up to 9.1."""
	g = Root()['Drivers']['P1']['Wave']
	p = os.path.join(DIR, 'race.dat')
	g['FileName'] = p
	wait_for(lambda: os.path.exists(p), 3)
	gate, errors = threading.Barrier(THREADS), []
	def hammer():
		try:
			gate.wait(10)
			for _ in range(TOUCHES):
				g['Dump'].touch()
		except Exception as e:
			errors.append(repr(e))
	threads = [threading.Thread(target=hammer, daemon=True) for _ in range(THREADS)]
	for t in threads:
		t.start()
	end = time.time() + 60
	for t in threads:
		t.join(max(0, end - time.time()))
	stuck = sum(t.is_alive() for t in threads)
	def count():
		with open(p, errors='replace') as f:
			return f.read().count('#at ')
	want = THREADS * TOUCHES
	wait_for(lambda: count() >= want, 5)
	return not stuck and not errors and count() >= want, \
		'%d threads x %d: %d dumps in the file, %d threads stuck, errors %s' % (THREADS, TOUCHES, count(), stuck, errors[:2])


def journal_path():
	return os.path.join(DIR, 'check.kamj')


def save_journal():
	j = Root()['Journal']
	j['Filename'] = journal_path()
	j['Recording'] = True
	time.sleep(2)
	j['Recording'] = False
	if not wait_for(lambda: os.path.exists(journal_path()) and os.path.getsize(journal_path()) > 0, 5):
		return False, 'no journal'
	time.sleep(1)
	import gzip
	with gzip.open(journal_path(), 'rt', encoding='utf-8') as f:
		head = json.loads(f.readline())
	report.d['version'] = head.get('kame')
	return bool(head.get('kame')), 'KAME %s, %d bytes' % (head.get('kame'), os.path.getsize(journal_path()))


def load_journal():
	if len(Root()['Drivers']):
		return False, 'the driver list was not empty'
	loadJournalDump(TLS.xscrthread, journal_path())
	if not wait_for(lambda: len(Root()['Drivers']) > 0, 5):
		return False, 'no driver came back'
	time.sleep(0.5)
	return values_of(Root()['Drivers']['P1'])


def python_driver():
	"""A driver written in Python, taking data."""
	drv = Root()['Drivers'].createByTypename('TestRandom', 'R1')
	drv['Interface']['Control'] = True
	seen = set()
	wait_for(lambda: seen.add(str(drv['X']['Value'])) or len(seen) > 5, 5)
	drv['Interface']['Control'] = False
	return len(seen) > 5, '%d different readings' % len(seen)


os.makedirs(DIR, exist_ok=True)
report = Report()
report.item('python', python_works)
try:
	import numpy
	report.d['numpy'] = numpy.__version__
except ImportError:
	report.d['numpy'] = None #kame.bat brings none.
if STAGE == 'save':
	if report.item('create a driver', create_driver):
		report.item('FileName changes', file_changes)
		report.item('Dump from several threads', dump_race)
	report.item('save a journal', save_journal)
else:
	report.item('open the journal', load_journal)
if report.d['numpy']:
	report.item('Python driver', python_driver)
try:
	report.d['libraries'] = loaded_libraries()
except Exception:
	report.d['libraries'] = []
	report.d['items'].append({'name': 'loaded libraries', 'ok': False, 'detail': traceback.format_exc()})
report.d['done'] = True
report.write()
print('Release check (%s): %s' % (STAGE, 'passed' if all(i['ok'] for i in report.d['items']) else 'FAILED'))
