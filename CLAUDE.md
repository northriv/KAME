# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

KAME is a scientific instrument control and measurement software framework written in C++11/Qt. It provides a plugin-based architecture for controlling laboratory instruments (oscilloscopes, lock-in amplifiers, temperature controllers, magnet power supplies, etc.) with Python and Ruby scripting support. Version 9.2.1.

**Platforms:** macOS, Windows (64-bit), Linux (x86-64) — **Linux is a
supported platform from 8.5** (Qt 6, qmake; verified on Ubuntu 26.04,
including `PREEMPT_RT`), see `INSTALL.linux`.  Two paths have real hardware
behind them there: the Thamway FX2/FX3 USB path (the 8.5 run that found four
crashes) and the usermode NI USB-GPIB driver.  Every other driver is untried
on Linux; the interface layer is exercised hardware-free
(`tools/iftest_serial_gpib.py`).

## Build System

The primary build method on macOS is via **Qt Creator** using `kame.pro` (qmake).

**Adding new files to the build:**
- Core framework / scripts: edit `kame/kame.pro`
- Driver modules: edit `modules/<name>/<name>.pro`
- In `kame/kame.pro`: `SOURCES`/`HEADERS` for C++; `scriptfile.files` for files deployed to `Contents/Resources` (macOS), `$PREFIX/share/kame` (Linux `INSTALLS`) and `$$DESTDIR/resources` (Windows). A new runtime script/doc goes in `scriptfile.files` **and** in `tools/deploy_scripts.bat`'s list.

**Windows script deployment** — qmake deploys `scriptfile.files` on macOS
(`QMAKE_BUNDLE_DATA`) and Linux (`INSTALLS`, plus a copy beside the binary), but
on Windows they are only in `DISTFILES`, which copies nothing. On Windows the
`deployed_scripts.stamp` rule therefore runs `tools/deploy_scripts.bat
<resources-dir>`, and `tools/mkzip.bat` calls the same script when assembling a
release, so a build tree and a release get an identical set.

**Deployed files follow their sources** — the Linux and Windows copies run from
`deployed_scripts.stamp`, which depends on every deployed file (and the plugin's
subdirectories), and sits in `ALL_DEPS`: an edited `.py` is copied on the next
build without relinking. They used to run as `QMAKE_POST_LINK`, so an edit
waited for an unrelated relink. On macOS `QMAKE_BUNDLE_DATA` has a rule per
file, but the plugin is copied as a directory and the rule depended on it alone
(whose time changes only when an entry directly under it is added or removed);
a recipe-less rule spelled `$(DESTDIR)kame.app/...` adds its contents, as one
does for `Info.plist`, whose qmake rule has no prerequisite at all. `$$files()`
skips dot-entries, so the plugin's `.mcp.json` / `.claude-plugin` are named
explicitly — a new dot-entry must be added there. Two traps the Windows copy
cost once:
- Before it existed, `resources/` held only what had been hand-copied there
  once. A missing `kame_mcp_server.py` means there is no MCP server to launch
  at all (`can't open file ...\Resources\kame_mcp_server.py`), and stale
  notebook files silently reverted the orphan-server watchdog and the working
  interrupt/restart overrides.
- The recipe must use `$$system_path()`, **not** `$$shell_path()`: with MSYS on
  PATH qmake decides the make shell is `sh` and `shell_path()` emits
  `/C/Users/...`, which a recipe run under `mingw32-make SHELL=cmd.exe` (how
  this project is built) cannot execute.

`.bat` files under `tools/` are the tracked originals; the copies in a build
directory are disposable.

**Qt discovery lives in `tools/kame-qtenv.bat`**, which `kame.bat` and
`kame-msyspython.bat` both `call`. The `kame-` prefix is load-bearing:
`mkzip.bat` used to package `kame*.bat`, and a plainer name was absent from the
zip, where every launcher then died on its first line. It copies the launchers
by name now, from `tools/`: add a new one to its list. Run it
as `kame-qtenv.bat print` to see what it would choose without launching KAME.
`kame.bat` calls it with `mingw`, which additionally puts Qt's sibling
`mingw_64` kit on PATH for `libgcc_s_seh` / `api-ms-win-core-path`; that kit
holds a second, GCC-built `Qt6Core.dll`, so it is opt-in and always ordered
behind `QTDIR\bin`. The MSYS2 launcher omits it and takes those DLLs from
MSYS2 instead: `C:\msys64\ucrt64`, or a `mingw64` set up before MSYS2 dropped
its packages. `kame.pri` takes the first of the two that has every dependency;
at run time `tools/kame-msysenv.bat` goes by what `kame.exe` was linked against
(`libpython3.x.dll`, and the CRT by the name of Ruby's DLL), never by what is
installed. The MSYS2 launcher keeps `QTDIR\bin` **before** MSYS2's `bin`: MSYS2
has a GCC-built Qt 6 with the same DLL names, and `kame.exe` dies with
0xC0000139 on it.
It replaced an inline search that had three faults worth not reintroducing:
`dir /S/B` from a drive root (a full disk walk per uncached launch — Qt lives at
`<root>\<version>\<kit>\bin`, so two levels of globbing suffice); `set /p`
taking the **first** line, i.e. lexicographic order, which preferred 6.10 over
6.9 only because `6.1` sorts before `6.9` and would equally prefer 6.10 over
6.20 (versions are now folded into one integer key, patch included); and a
`goto start` retry loop that rescanned for ever on a machine with no Qt.
Version text is never matched with `findstr` any more — worth remembering why:
`findstr` has no alternation and its `*` repeats only the preceding element, so
`6.[5-9]` silently missed two-digit minors, which is how `kame-msyspython.bat`
stopped finding Qt 6.10 while `kame.bat` (plain `6.*`) still did.

**The bundled Python comes from `tools/deploy_runtime.py`**, run by MSYS2's own
Python from `mkzip.bat` (or by hand on a build tree): `resources\python3.x` and
the closure of MSYS2 DLLs imported by `kame.exe`, the modules and the library's
`.pyd` files. It reads the version off `kame.exe`'s import table and refuses
another one, and `kame.bat` goes by the `libpython3.x.dll` beside it. Never
write a version into either: the library used to be copied by hand and `kame.bat`
said `python3.12`, which a `kame.exe` linked against UCRT64's 3.14 cannot use.
It also refuses a `kame.exe` that takes `fclose` from Ruby's DLL, i.e. one not
relinked since `-lucrt` went before Ruby in `kame.pro`. A release thus has a copy
of `libpython3.x.dll` beside `kame.exe`, so `xpythonsupport.py` must not tell its
own Python's directories by where that DLL was loaded from.

**Build a Windows release with the oldest Qt it is to run on, and with that
Qt's own compiler** — Qt 6.10 and llvm-mingw 17.0.6 as of 9.2 — not with the
newest kit on the machine. `kame.exe` imports `qt_version_tag_6_<minor>` of the
Qt it was built with, and a newer compiler's libc++ has functions
(`std::__hash_memory`) that the `libc++.dll` in an older Qt lacks. 9.2's first
zip, built with Qt 6.12.1 and clang 22, died with 0xC0000139 on Qt 6.10;
`llvm-objdump -p kame.exe` shows the tag. A newer Qt runs the older build.

**Before a release, run `tools/release_check/`** (its README has the steps) on
what will be handed out: `check_windows_zip.py <zip>` on Windows, `kame_check.py`
inside KAME on macOS and Linux. A launcher added to `tools/`, a deployed script
and a module are taken from the sources by it; nothing has to be listed twice.

Two lines in `kame.bat` had also never executed: `unset PYTHONHOME` (`unset` is
a Unix builtin, so an inherited `PYTHONHOME` survived into the bundled
interpreter and anything it spawns) and a `#`-commented `ldd` line (`#` is not a
cmd comment, so it ran and failed). `rem` is the only comment; `set "VAR="`
clears. `kame-nooverpaint.bat` was deleted rather than ported: it looked for a
Qt5 `mingw_32` kit and passed `--nooverpaint`, which `QCommandLineParser` in
`main.cpp` has not accepted for several major versions and rejects with exit 1.

**macOS dependencies** (via MacPorts under `/opt/local`):
- `gsl`, `fftw3`, `libtool-ltdl`, `zlib`, `libusb`, `eigen3`, `pybind11` (no boost)
- Use genuine Qt (not from MacPorts); Qt5 compatibility module required for Qt 6
- Do NOT enable "Add build library search path..." in Qt Creator's executable environment pane — this causes crashes

Tests live in `kamestm/tests/` and cover the core STM framework: `atomic_shared_ptr_test`, `atomic_scoped_ptr_test`, `atomic_queue_test`, `mutex_test`, `transaction_test`, `transaction_negotiation_test`, `transaction_dynamic_node_test`, `transaction_lookup_memo_test`, and the `transaction_payload_integrity_*` family. `transaction_lookup_bench` (not a testcase) measures the `Snapshot::at()` / `Transaction::operator[]` lookup-memo speedup. Pool-allocator tests live in `kamepoolalloc/tests/` (`alloc_*`).

`USE_KAME_ALLOCATOR` (the CMake test builds' switch between the pool and
`std::allocator`) **defaults ON everywhere**, including Windows — production
runs the pool on every platform (`kame.pri` clears `USE_STD_ALLOCATOR`; the
comment there claiming otherwise was stale), so the tests exercise the path
that ships. On Windows, linking `libkamepoolalloc.dll` is not enough for
that: PE/COFF has no interposition, lld will not export the DLL's
`operator new` (it skips a symbol whose `__imp_` twin libc++'s import library
defines), and the linker drops the import of a DLL whose symbols nothing
references. Until 2026-10-14, 24 of the 25 kamestm test binaries therefore
never loaded the pool and ran the STM on the CRT heap. On Windows kamestm's
tests now compile `allocator.cpp` in (the `kamestm_tests_pool` OBJECT
library), as kame.exe does; kamepoolalloc's own tests either call
`kame_pool_*` (so they import the DLL) or compile it in. Before trusting that
a Windows test binary is on the pool, run `llvm-objdump -p <exe>`: it must
import `libkamepoolalloc.dll`, or else import no `_Znw*` from `libc++.dll`.
With `KAME_POOL_VERBOSE=1` it then prints `[kamepool] Windows free-redirect`
at start-up and `Reserve swap space` when the pool maps its first region.
Only pre-GCC-10 opts out. A POSIX-only test must be guarded:
`alloc_madvise_straddle_repro` uses `sysconf(_SC_PAGESIZE)` and is excluded
with `if(NOT WIN32)`.

**Memory-model verification (C++-derived)** (`kamestm/tests/cds_atomic_shared_ptr/`): GenMC model-checker tests derived from the C++ implementation in `kamepoolalloc/atomic_smart_ptr.h` (relocated from `kamestm/`). Three tests cover `load_shared_`/`release_tag_ref_` concurrency, `load_shared_` vs `compareAndSwap_` races, and multi-thread `compareAndSet` contention. Verifies reference counting safety but not payload values. Requires GenMC v0.16+ built against LLVM 20; see `Makefile` for build instructions. Run with `make run` from the test directory.

**Memory-model verification (TLA+-derived)** (`kamestm/tests/tlaplus/test_*.c`): GenMC tests mechanically generated from the TLA+ specifications. `test_atomic_shared_ptr.c` (Layer 0), `test_stm_commit.c` (Layer 1), `test_bundle_2level.c` and `test_bundle_3level.c` (Layer 2). These verify that the formal specs are realizable under the RC11 memory model.

## Standalone `kamepoolalloc` repository (subtree mirror)

The pool allocator is also published as a self-contained repo,
[`northriv/kamepoolalloc`](https://github.com/northriv/kamepoolalloc) — a
**read-only downstream mirror** of `KAME/kamepoolalloc/`, not an independent
fork.  **Always edit on KAME `master`** (the monorepo is the single source of
truth, including `kamepoolalloc/contrib/MIMALLOC_BENCH_PR.md` and the README
that ships standalone); never commit directly to the standalone repo.

Sync procedure (after the `kamepoolalloc/` changes are on KAME `master`):

```bash
# 1. (Re)generate the subtree-split branch on KAME from the prefix.
git subtree split --prefix=kamepoolalloc -b standalone/kamepoolalloc
git push GitHub standalone/kamepoolalloc       # publish the split on KAME

# 2. Mirror that branch onto the standalone repo's master.
git fetch https://github.com/northriv/KAME.git \
    standalone/kamepoolalloc:standalone/kamepoolalloc
git push https://github.com/northriv/kamepoolalloc.git \
    standalone/kamepoolalloc:master
```

Then tag a release on the standalone repo when cutting a version: an
annotated tag created here on the split commit and pushed to the standalone
repo only (`git push https://github.com/northriv/kamepoolalloc.git
vX.Y.Z`), never to KAME's remote.  The mimalloc-bench `version_kp` pin tracks
the latest tag that closes a defect — v1.3.0 at present: every tag before
v1.2.0 carries the thread-exit use-after-free, v1.2.0 runs larson at
0.4–0.7x of v1.1.0, and the fix of that (once meant to be v1.2.1) was never
tagged; the floor and its reasons are in
`kamepoolalloc/contrib/MIMALLOC_BENCH_PR.md`.  The standalone top-level
`CMakeLists.txt` builds `out/libkamepoolalloc.{so,dylib}` with the full
malloc interpose default-on for `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` use.

## Architecture

### Software Transactional Memory (STM) Framework

The core abstraction is a lock-free, snapshot-based STM in `kamestm/transaction.h` (spun out as the standalone [`kamestm/`](kamestm/) dual-licensed library — see its README; `kame/` accesses it via INCLUDEPATH). All data nodes inherit from `Transactional::Node<XNode>` (via `XNode` in `kame/xnode.h`).

- **`Snapshot<XN>`** — immutable, consistent read view of a subtree, taken in O(1). A `Snapshot` taken *inside* a transaction reads the last **committed** state, not the in-progress `tr` state — use `tr[*node]` to see uncommitted writes within the same transaction. **Caution:** Taking a Snapshot inside a transaction can trigger bundling on the snapshot target's subtree. If the bundle/unbundle changes the PacketWrapper that the transaction's CAS will compare against, the transaction will always fail and retry. This occurs in two situations: (1) taking a Snapshot of a node that is an ancestor of the transaction target (bundling the ancestor absorbs the target's packet), and (2) when a hard link exists (a child with two or more parents), taking a Snapshot or Transaction on one parent triggers unbundle of the other parent's subtree, causing seemingly unrelated transactions to fail. In both cases, no data corruption occurs — the CAS simply never succeeds. Use `tr[*node]` to read within the same transaction scope instead. The hard-link case is formally modelled in `kamestm/tests/tlaplus/BundleUnbundle_hardlink_*.tla` (sibling-parents and root-with-intermediate self-collision variants); see `kamestm/tests/VERIFICATION.md` §5. A bundle-Phase-3 fix (skip child wrappers whose `local.subpackets[c] == nullptr`) is required for correctness when hard-link references coexist with `is_bundle_root` bundles.
- **`Snapshot::isOlderThan(other)`** — temporal ordering via a Lamport clock embedded in `m_serial`. Serial layout: 48-bit monotonic counter in the upper bits, 16-bit thread ID in the lower 16 bits; `SerialGenerator::gen(last_serial)` advances the thread-local counter past `last_serial` before incrementing (Lamport step). `snapshot()` reads the node's PacketWrapper before calling `gen()` and passes its `m_bundle_serial` so the snapshot serial is always greater than the committed state it observes. `bundle()` additionally advances against each child's bundle serial (propagated recursively), and `unbundle()` carries the super-node's serial into the new PacketWrapper. All comparisons use unsigned subtraction reinterpreted as signed, correct as long as the true counter difference is well below 2^47. To compare snapshots at different levels of the hierarchy, project the super-node snapshot down to the sub-node first: `Snapshot<XN>(nodeB, shotA).isOlderThan(shotB)`.
- **`Transaction<XN>`** — optimistic write access with copy-on-write on `operator[]`; commits can fail and are retried:
  - `iterate_commit(lambda)` — retries unconditionally on conflict
  - `iterate_commit_if(lambda)` — commits only when the lambda returns `true`; returning `false` skips the commit and retries unconditionally
  - `iterate_commit_while(lambda)` — retries as long as the lambda returns `true`; returning `false` aborts the loop (gives up)
- **Online insertion** — `insert(tr, child, true)` commits the child to the live tree immediately and makes it accessible via `tr[*child]` within the same transaction. Without the `true` flag, the child is only visible after the transaction commits.
- **`XNode::Payload`** — the data a node holds; subclass this in each driver/node to add fields. Payloads are **copy-on-write**: `Transaction::operator[]` **shallow-copies** the Payload on first write — scalar fields are copied by value, but `shared_ptr` / `local_shared_ptr` members are copied by reference count, so the cloned Payload and every live `Snapshot` **share the same heap object** (the pointee is *not* duplicated). For small scalar fields this is fine. **Large or variable-size heap data** (images, waveforms, masks, buffers) **must** be stored as `shared_ptr<const T>` (or `local_shared_ptr<const T>`): the `const` turns any in-place mutation of the shared pointee into a **compile error**, which is the only thing preventing a silent snapshot-isolation violation — another `Snapshot` holding the same pointer would otherwise observe the change. To publish new data, build it locally then assign a *fresh* pointer (`tr[*node].m_x = make_shared<T>(...)`); older snapshots keep their immutable view. **Do not store mutable heap data as `shared_ptr<T>` (non-const) in a Payload** — a write through it (`tr[*node].m_x->mutate()`) is a latent STM consistency bug. Example: `shared_ptr<const QImage> m_qimage` in `XDigitalCamera::Payload`, `local_shared_ptr<const std::vector<uint32_t>> m_darkCounts` likewise.
  - **Exception — nested STM nodes:** a `shared_ptr<XSomeNode>` kept in a Payload purely as a *navigation handle* (e.g. `XAxis`/`XXYPlot` in `XWaveNGraph`/`XValGraph`) must stay **non-const** — those nodes manage their own isolation through their own Payloads via `tr[*child]`, and `const` would wrongly forbid that. The pointer-to-const rule is for *plain data* pointees only. (Stateful compute objects like `FFT`/`FIR` are made safe a different way: their `exec()` is `const` with per-call scratch, so they too can be `shared_ptr<const T>` — see `kame/math/fft.h`.)
  - **Enforcement** is by convention today (the type system catches mutation through the pointer, but `const_cast` / `mutable` can still circumvent it). A future clang-tidy check or C++26 reflection-based concept could verify mechanically that Payload heap members are pointer-to-const.
- `atomic_shared_ptr` (in `kamepoolalloc/atomic_smart_ptr.h` — relocated there as the single home shared by the STM and the pool allocator) is the lock-free primitive underpinning STM snapshots/commits **and** the pool allocator's lock-free orphan-chunk reclaim chain (a chunk orphaned by an exited thread is pushed onto an `atomic_shared_ptr` chain, adopted/sweep-reclaimed; a re-owned chunk holds a self-referential owner-ref — see `kamepoolalloc/`). It uses a **tagged-pointer** scheme: the lower bits of the heap pointer (guaranteed zero by allocator alignment) store a small local reference counter. `LOCAL_REF_CAPACITY` is the alignment value — it defines the pointer mask, the refcnt mask, and the max refcnt. **Do not use `alignas(N)` or `alignof(Ref)` for this constant.** Use `sizeof(intptr_t)` (non-intrusive) or `sizeof(double)` (intrusive) instead: both equal 8 on 64-bit and reflect the minimum alignment any conforming allocator guarantees. `alignas(N > max_align_t)` on the struct does *not* force `operator new` to honour that alignment pre-C++17, so the lower bits may not be zero — causing silent pointer corruption and rare crashes.
- **Control block modes** (via marker inheritance on `T`):
  - **Default (no marker)**: separate alloc (`new T` + `new gref_<T>`), `weak_refcnt` included — `local_weak_ptr<T>` works out of the box.
  - **`atomic_strictrefonly`**: separate alloc, refcnt only (no `weak_refcnt`). `local_weak_ptr<T>` is a compile error. Saves 8 bytes per control block.
  - **`atomic_emplaced`**: combined alloc (`T` embedded in control block via `make_local_shared<T>`), `weak_refcnt` included.
  - **`atomic_weakable`** (extends `atomic_emplaced`): backward-compat alias, identical to `atomic_emplaced`.
  - All weak-capable control blocks (`gref_<T>`, `gref_weakable_<T>`) inherit from `gref_weak_base_`, which provides the type-erased `refcnt + weak_refcnt + try_promote()` layout used by `local_weak_ptr<T>`.

```cpp
// Read snapshot
Snapshot<NodeA> shot(node);
double x = shot[node].m_x;

// Transactional write
node.iterate_commit([](Transaction<NodeA> &tr) {
    tr[node].m_x += 1;
});

// Online insertion — child accessible via tr immediately
parent.iterate_commit_if([&](Transaction<NodeA> &tr) -> bool {
    if( !parent.insert(tr, child, true)) return false;
    tr[ *child].m_x = 42; // accessible right away
    return true;
});
```

### Driver / Module Architecture

- **`XDriver`** (`kame/driver/driver.h`) — base for all instrument drivers; holds a timestamped `Payload` with `time()` (when the phenomenon occurred) and `timeAwared()` (acquisition start time — when the phenomenon started being measured; for non-real-time analysis, when the record was read); emits `onRecord` and `onVisualization` signals
- **`onVisualization` signal** — `Talker<bool, XDriver*>`; callbacks receive `(const Snapshot&, bool afterRecorded, XDriver*)`. `afterRecorded = !skipped` (i.e. `record()` was called). Do NOT use `time().isSet()` as a proxy — it stays `true` from the previous record across `XSkippedRecordError` cycles. `XRecordError` resets time to zero but still sets `afterRecorded = true`. Connect without `FLAG_AVOID_DUP` or `FLAG_MAIN_THREAD_CALL` unless the callback does Qt UI work.
- Instrument drivers are built as **shared libraries** under `modules/` and loaded at runtime (via ltdl)
- Each module subdirectory contains one or more drivers and registers them with the framework
- Communication with hardware is abstracted in `modules/charinterface/` (serial, TCP, GPIB, USB)
- Drivers are registered with `REGISTER_TYPE(XDriverList, ClassName, "Human-readable label")` — this is what populates the driver selection UI
- `modules/charinterface/usermode-linux-gpib/` — userspace port of the NI USB-GPIB kernel driver (linux-gpib 4.3.6); compiles `ni_usb_gpib.c` essentially unchanged, replacing all kernel APIs via `osx_compat.h` / `win_compat.h` shims (libusb + pthreads / Win32). Supports NI USB-B, USB-HS, USB-HS+, KUSB-488A, MC USB-488 without a kernel module. On macOS this is the only USB-GPIB path on Apple Silicon; on Linux it is used when libgpib is absent (`charinterface.pro` prefers `HAVE_LINUX_GPIB` when the kernel driver's headers are installed). **On Windows every build has both** it and `XNIGPIBPort`, and `createGPIBPort()` takes NI-488.2 where `NI4882.DLL` is found at run time: most users have NI's driver, and libusb cannot open an adapter it holds (`LIBUSB_ERROR_NOT_SUPPORTED`). `ni4882_dll.h` declares what is used, so the build needs nothing of NI's; when it did, 9.2 was built on a PC without NI-488.2 and lost it silently, and NI-DAQmx (`nidaq.pro`, still by `exists()`) likewise. Two deviations from upstream, both marked `/* KAME: … */`: a `kfree()` moved past its last read in `ni_usb_read()` — an upstream use-after-free that is benign in-kernel but not in userspace — and `ni_usb_command()` returning `-EIO` when a chunk makes no progress, where upstream re-sent the same bytes for ever (in the kernel too). Mark any further deviation the same way, so re-basing on a newer linux-gpib stays mechanical (`grep -n 'KAME:'` lists them).

### Key Subsystems

| Directory | Purpose |
|---|---|
| `kame/` | Core framework: XNode, STM, thread/scheduler, scripting glue |
| `kame/driver/` | `XDriver` base, `XPrimaryDriver`, `XSecondaryDriver`, Python driver bridge |
| `kame/analyzer/` | `XAnalyzer`, `XScalarEntry`, `XCalibratedEntry` — extract and calibrate scalar values from driver records — and `XTextWriter` (`textwriter.h`), which writes them out as text |
| `kame/journal/` | The provenance journal, writer and reader together: `XJournal` (the node the tree shows), `XJournalWriter` (subscribes to every node, writes `.kamj`), `XRawStream`/`XRawStreamRecorder` (`rawstream.h` — the `.kamb` the journal owns, and the base the reader shares), `XJournalFile` (reads a `.kamj` back, streaming), `XJournalReader` (the Replay pane's node). Reader and writer live together deliberately: the reader tracks a byte format the writer defines, and adjacency is the cheapest thing keeping them in step. \sa `doc/design/PROVENANCE.md` |
| `kame/math/` | FFT, AR, spectral analysis helpers |
| `kame/script/` | Python (pybind11) and Ruby scripting integration |
| `kame/graph/` | Plotting/graphing framework |
| `modules/charinterface/` | Hardware communication (serial/TCP/GPIB) |
| `modules/<instrument>/` | Per-instrument driver plugins |
| `tests/` | STM/concurrency unit tests |

### Scalar Entry and Calibration

- **`XScalarEntry`** — scalar value extracted from a driver record; holds `value()`, `storedValue()`, `delta()`, `store()`. `driver()` identifies which driver owns it. `isTriggered()` in `Payload` is set when `|value − storedValue| > delta`.
- **`XCalibratedEntry`** (`kame/analyzer/analyzer.h`) — derives a new scalar from an existing `XScalarEntry` via an `XCalibrationCurve`. Exposes a proxy `XScalarEntry` inserted into `XScalarEntryList` only when both source and curve are valid. The proxy uses **`XCalibratedEntry` itself** as its driver (since `XCalibratedEntry` derives from `XDriver`), so `XTextWriter` receives the proxy value via the `CalibratedEntry`'s `onVisualization` signal. Proxy is recreated whenever source or curve changes.
- **`XCalibrationCurve`** (`kame/thermometer/thermometer.h`) — base for all calibration curves. Virtuals `useLogScaleRaw()` / `useLogScaleOutput()` control whether the raw/output axes use log-space for cspline interpolation and the calibration table graph. `XResistanceThermometer` returns `true` for both; `XGenericCalibration` returns `false` for both. `XCSplineCalibrationX<Base>` respects these virtuals.

### Graph Math Tools

- **`XGraphMathTool`** (`kame/graph/graphmathtool.h`) — base for on-graph measurement tools. 1D tools (`XGraph1DMathTool`) operate on axis ranges; 2D tools (`XGraph2DMathTool`) operate on rectangular image regions. Both produce `XScalarEntry` results. Tools are registered via `REGISTER_TYPE(XGraph1DMathToolList, ...)` / `REGISTER_TYPE(XGraph2DMathToolList, ...)`.
- **`XGraph2DMathTool` mask shapes** — each 2D tool has an `XComboNode maskType()` selecting `MaskShape::Rectangle` (default) or `MaskShape::Ellipse` (inscribed within the rectangle). The mask is generated by `XGraph2DMathTool::generateMask()` as a `std::vector<uint8_t>` (empty = no mask / all included). Functors receive the mask as a final parameter; `pixels()` computes the masked pixel count from selection coordinates and mask type.
- **`MaskShape::Arbitrary`** — the mask is stored in `XGraph2DMathTool::Payload::m_mask` and set externally (e.g. by Python via `payload.setMask(list)` / `payload.mask()`). `regenerateMask(tr)` is called automatically when selection coordinates or mask type change; for `Arbitrary`, it is a no-op (preserves the externally-set mask). `pixels()` counts from the stored mask for all shapes (including Ellipse).
- **Adding new mask shapes**: add a value to the `MaskShape` enum, extend `generateMask()`, add the label string in the `XGraph2DMathTool` constructor's `add()` call and in `XQGraph2DMathToolConnector::menuOpenActionActivated()`'s `maskLabels` array, and add an OSO drawing case to `OnScreenRectObject::drawNative()` (see `EllipseTool` for reference).
- **Python 2D math tool functors** receive 7 arguments: `(matrix, width, stride, numlines, coefficient, offset, mask)` where `mask` is a `(numlines, width)` uint8 numpy array. For `Rectangle` mask, an all-ones matrix is passed. Both are zero-copy views of transient C++ buffers, valid only during the call — `np.array(..., copy=True)` anything retained. These functors (and the C++ Sum/Average tools' scalar entries) are the **only quantitative pixel access** from Python; `X2DImagePlot::Payload::to_png()` is the display image (gamma-encoded, 1:1 pixel coordinates) — legitimate for viewing and for binary segmentation / mask generation (rank-based thresholds are gamma-robust), but signal values must not be read from its pixels.
- **On-screen objects** — `OnScreenRectObject::Type::EllipseTool` draws an inscribed ellipse (48 line segments). The OSO type is chosen at creation time in `XGraph2DMathTool::createAdditionalOnScreenObjects()` based on the current mask type; changing the mask clears and recreates OSOs. The highlight overlay uses `OnPlotMaskObject`, which renders the actual mask bitmap as horizontal row-spans (quads), correctly visualising Rectangle, Ellipse, and Arbitrary masks.
- **Connector UI** — `XQGraph2DMathToolConnector` shows a "Mask Shape" submenu for each existing 2D tool with the current selection marked `*`. Mask actions are stored in `m_maskActions` and handled in `toolActivated()`.

### Signal/Listener Pattern

Nodes communicate via `Talker<T>` / `Listener<T>` (in `kame/xnode.h` area). Listeners connect to a `Talker` and receive callbacks within the STM framework, maintaining consistency with snapshots.

### Scripting

- Python scripting uses pybind11; entry point in `kame/script/xpythonsupport.cpp`; runtime support in `kame/script/xpythonsupport.py`
- Ruby scripting entry point in `kame/script/xrubysupport.cpp`
- The `kame` module is **pre-imported** in all script contexts — use `Root()`, `Snapshot()`, `Transaction()` directly (not `kame.Root()`)
- `Root()` returns the measurement root node
- Primary drivers subclass `XPythonDriver<T>` (`kame/driver/pythondriver.h`); secondary drivers subclass `XPythonSecondaryDriver`
- Register Python driver classes with `MyClass.exportClass("TypeName", MyClass, "Label")` — makes them appear in the driver list exactly like compiled drivers
- `Payload.local()` returns a transaction-isolated `dict` deep-copied per snapshot; use it to store Python-side state with the same consistency guarantees as C++ Payload fields
- Payload GC uses a deferred deque + mutex to avoid holding the GIL during snapshot cleanup (GIL-enabled builds); Python 3.13 free-threading (`Py_GIL_DISABLED`) is also supported
- `modules/python/pydrivers.py` — built-in Python driver examples: `Test4Res` (simple 4-terminal resistance with polarity switching) and `Py4Res` (multi-current variant); good reference for writing new Python drivers
- Python interpreter runs in its own OS thread; Qt UI operations must be dispatched via `kame_mainthread(closure)`
- **Executing-cell status publishing** — IPython `pre_run_cell`/`post_run_cell` hooks (registered in `loop_kamepysupport`) write `run Cell In[N]: <first line>` / `idle (Cell In[N] done|ERROR)` into the kernel's `XScriptingThread` Status node and clear stale `Action` on cell start; `sleep()` shows `Ns sleep @Cell In[N]:line L` and restores the cell label on wake via `TLS.cell_status`. During cell N, IPython's `execution_count` has already advanced to N+1 — labels subtract 1. C++ `XScriptingThread::isRunning()` is a **prefix** match on `"run"` to accommodate the suffixed labels.
- Jupyter/IPython kernel embedding is supported when `ipykernel` is available
- **Startup sequence:** only `xpythonsupport.py` is exec'd immediately; `pytestdriver.py` and `pydrivers.py` are collected as deferred scripts via `kame_deferred_scripts()` and executed on the first `kame_pybind_one_iteration()` tick (after the IPython kernel is up). Optional extension files that are absent produce a stderr warning, not a UI error.
- Script thread launch no longer has fixed `sleep()` delays; deferred scripts execute in the global namespace via `exec(script, globals())`
- **GIL startup synchronization** — `FrmKameMain` constructor creates `XMeasure` immediately, which starts the Python thread. Driver modules (including Python modules whose `PyDriverExporter`/`PyXNodeExporter` global constructors need the GIL) are loaded afterward in `main.cpp`. To prevent the main thread from blocking on `gil_scoped_acquire` while the Python thread holds the GIL during heavy imports, `XPython::execute()` releases the GIL and waits on `m_modules_loaded` before running `xpythonsupport.py`. `main.cpp` calls `form->signalAllModulesLoaded()` after the `lt_dlopenext` loop to unblock it.
- **Two of the manual's chapters are md-master.** In `doc/manual/kame-9-en.md`,
  "AI-Assisted Experiment Automation (MCP)" and "Measurement Journal" are
  edited there, NOT in the `.docx` pair outside the repo (which is the master
  for every other chapter). Both change with the code far more often than the
  rest of the manual, and the md is the only version an agent reads, since
  `kame_manual` serves this file. Regenerate the docx from it; never overwrite
  it from a docx conversion. Consequence to keep in mind: the Japanese manual
  lags these chapters until it is regenerated.
  The file was `kame-8-en.md` through 8.6.1; it is `kame-9-en.md` from the
  journal onwards, and the deployment (`scriptfile.files` in `kame.pro`,
  `tools/deploy_scripts.bat`) and the server's two search paths name it.
- **MCP server** (`kame/script/kame_mcp_server.py`) — connects to the embedded IPython kernel via `jupyter_client`, providing AI assistants (Claude Code, etc.) with 11 tools: `kame_api`, `kame_manual` (user's manual TOC / per-section retrieval), `execute_code` (returns text + matplotlib plots as MCP ImageContent), `execute_code_async`/`get_result`/`stop_job` (background thread for long experiments, with `mcp_checkpoint()` progress reporting and cooperative stop), `tree` (recursive node browser with configurable depth, compact indented output), `kame_status`, and `notebook_status`/`notebook_read`/`notebook_edit` (Jupyter contents-API cell editing: the server is located among Jupyter runtime files by the token/workspace-dir KAME records in `~/.kame_kernel_connection.json`; a dedicated second ZMQ connection watches iopub `execute_input`/`status` so the currently executing cell is known even while the kernel is busy — a busy kernel cannot answer `execute_code`; edits clear the cell's outputs, refuse to touch the currently-executing cell, and every edit response instructs the LLM to have the user reload the stale browser tab). Previous helper tools (`read_node`, `set_node`, `read_scalar`, `list_children`, `list_scalars`) were removed as redundant — `execute_code` handles all read/write operations directly. Kernel connection is reused across calls; `%matplotlib inline` is set automatically on first connect. `execute_code_async` runs code in a daemon thread on the kernel — KAME STM operations are thread-safe, but Python-level shared variables should not be read until the job completes. Auto-configured when launching a Jupyter notebook: `xpythonsupport.py` writes `.mcp.json` and `~/.kame_kernel_connection.json` in `launchJupyterConsole()` (notebook path only); both files are cleaned up on exit. **Several KAMEs at once** (a second one to read a journal): `~/.kame.lock`, taken in `main.cpp` before anything writes a per-user file, decides who owns them. A KAME that finds it asks the user — **Lock Mode** or **Recreate Lock File** (a crashed KAME's lock looks exactly like a live one's, so the user, not a pid heuristic, decides; the user's call, 2026-10-30, replacing a pid-liveness/hand-off scheme). In lock mode (`g_bLockMode`, `is_lock_mode()` in Python) KAME writes no session journal, opens its log as `kame-<uid>-<pid>.log` (`kame-<pid>.log` on Windows) — which is why `openDebugLog()` runs from `main()` rather than at static initialization — and neither writes nor removes `~/.kame_kernel_connection.json`, `~/.kame_mcp_url` or the workspace `.mcp.json`. The lock is released by an `atexit` handler, not at the end of `main()`, because Cmd-Q ends in AppKit's `exit()`. Every KAME also writes its own copy, `kame-<pid>.json` in Jupyter's runtime dir (`INSTANCE_INFO`), and exports `KAME_KERNEL_CONNECTION` naming it; its HTTP server, the stdio `.mcp.json` entry and every terminal client it launches (prefixed explicitly on macOS/Linux, since Terminal.app inherits nothing) read that first. The server stays bound while that KAME runs and falls back to the shared file once it has exited, so a session outlives a restart. Tool-generated code uses IPython expression results (bare last-line evaluation) instead of `print()`, because KAME's `MYDEFOUT` wraps print output in HTML via `display(IPython.display.HTML(...))` when a notebook is connected. The `_execute` message handler also filters out `display_data` messages containing HTML object reprs. API reference in `kame/script/kame_python_api.md` is served by the `kame_api` tool. The user's manual lives at `doc/manual/kame-9-en.md` (converted from the official docx; images in `doc/manual/media/`) and is served section-wise by the `kame_manual` tool; the md is deployed next to the server script via `scriptfile.files` in `kame.pro`, with a source-tree fallback path.
- **MCP server interpreter** — the server is a **separate process** and a *client*
  of KAME's kernel (ZMQ via `jupyter_client`), so it need not be — and on Windows
  cannot be — the interpreter embedded in KAME. Three hard constraints, each of
  which produced a silent failure:
  - **Either `mcp` line works from 8.6.1 on** — the docs were unpinned to a
    plain `pip install mcp` when that release shipped (2026-08-28), which is
    the condition the old rule here waited for. **8.6 and earlier are 1.x
    only**, so every place that gives the install line must still name the
    pin for them; do not delete `"mcp<2"` from the docs, only demote it. 2.0
    renamed the class and moved the module
    (`mcp.server.fastmcp.FastMCP` → `mcp.server.MCPServer`) and moved transport
    options from settings into `run()`; the server picks whichever it finds
    (`MCP_MAJOR`, `_serve()`), verified against 1.29.0 and 2.0.0. Two traps if
    you touch this: `Image` is `mcp.server.mcpserver.Image` on 2.x and is *not*
    re-exported from `mcp.server`, and the host/port asymmetry is exact —
    1.x's `run()` takes only `(transport, mount_path)` with host/port as
    settings, 2.x takes them as `run()` kwargs and no longer has them in
    settings. `mcp.types.ToolAnnotations` and the `annotations=` keyword are
    unchanged. The probe in `xpythonsupport.py` accepts either line; a bare
    `import mcp` is still not enough to prove an interpreter usable. A tool
    reaches its request (the client's name, for the tool log) only through
    an injected `Context` parameter on 2.x, which has no `get_context()`:
    `_logged` declares one, `kame_mcp_ctx`, which both lines drop from the
    schema -- not `_kame_mcp_ctx`, since FastMCP refuses a parameter whose
    name starts with `_`.
  - **`kame-mcp-venv`** is the convention. The probe walks up from
    `KAME_ResourceDir` (depths 1..6 — 1 matters on Windows, where `resources` is
    only one level inside the release folder) and prefers it over `python3` and
    the versioned names. The plugin launchers (`bin/kame-mcp-server[.cmd]`) do
    the same walk, or they report "no Python with 'mcp'..." while KAME itself is
    using the venv. All four searches (the notebook launch, the start-up
    pre-check, both launchers) then try the Pydantic AI interpreter recorded in
    `~/.kame_pyai_python`, before the generic names: a uv venv is on no PATH
    they walk, and a second Mac had `mcp` + `jupyter_client` only there, so the
    HTTP server could not start beside a ready venv. The two Python-side
    searches also try the chosen agent's project `.venv` and the notebook
    workspace's (`_pyai_pythons()`), and the Pydantic AI link records whatever
    interpreter it resolved, so the launchers converge on it too. On Windows it must be a real Windows CPython ≥ 3.10:
    `py`/`python`/`python3` are usually the Microsoft Store App-Execution-Alias
    stub, and MSYS2's python cannot host `mcp` at all (no `pip` module, and
    PyPI's `win_amd64` wheels do not match its `mingw_x86_64_ucrt_gnu` or
    `mingw_x86_64_msvcrt_gnu` ABI —
    its `-m venv` also produces `bin/`, not `Scripts/`).
  - **Its environment must be sanitised.** `kame-msyspython.bat` exports
    `PYTHONHOME=C:\msys64\ucrt64` and MSYS2's `PYTHONPATH`; inherited by a real
    CPython those load mingw-built C extensions it cannot open
    (`ModuleNotFoundError: No module named '_socket'`, or a uv venv trampoline
    dying with `No Python at ...`, exit 103). The probe **and** the launch strip
    `PYTHONHOME`/`PYTHONPATH`/`VIRTUAL_ENV`/`PYTHONSTARTUP`.
- **Windows Claude / Codex desktop apps are MSIX packages** — not on PATH, no
  executable under Program Files, and nothing in App Paths or the Uninstall
  registry, so `start "" Claude` opens nothing and a CLI-based launcher reports
  the CLI missing even though the app is installed. Launch them by
  AppUserModelID through the AppsFolder shell namespace
  (`_msix_aumid()` / `_launch_msix()` in `xpythonsupport.py`:
  `explorer.exe shell:AppsFolder\<family>!<appid>`, e.g.
  `Claude_pzs8sxrjxfjjc!Claude`, `OpenAI.Codex_2p2nqsd0c76g0!App`). Ask the OS
  (`Get-AppxPackage`) rather than hardcoding; a plain-exe install has no AUMID
  and must keep the old route. Corollary for **agent sessions running inside
  such a package**: `%APPDATA%`/`%LOCALAPPDATA%` writes are redirected into
  `Packages\<pkg>\LocalCache\`, so anything installed there (a uv-managed
  Python, a venv, npm globals) works in-session yet is invisible to KAME — put
  dev artifacts under a real path, and do not trust an in-container green test
  for a path-dependent Windows result.
- **Agent plugin** (`kame/script/plugin/`) — packages the MCP server plus a `kame-measurement` skill so both load in any directory, not only the notebook workspace where `launchJupyterConsole()` writes `.mcp.json`. The one directory is **dual-format**: Claude Code reads `.claude-plugin/plugin.json` + `.mcp.json`, while root `plugin.json` + `mcp.json` conform to the cross-vendor **Agent Plugins 1.0.0** spec (agent-plugins.org, validated against its published schemas) that Codex/ChatGPT/Cursor/Copilot/Kiro/VS Code support; `skills/` is shared by both. For Codex, repo-root `.agents/plugins/marketplace.json` makes `codex plugin marketplace add <repo-or-path>` + `codex plugin add kame@kame` work (verified: installs as kame@kame 1.0.0, whole directory cached). Repo-root `.claude-plugin/marketplace.json` makes `/plugin marketplace add northriv/kame` work; `claude --plugin-dir kame/script/plugin` loads it in place during development (verified: the skill appears as `kame:kame-measurement`). **Zero-install path:** KAME's `kame:claude-cli` quick-launch link passes `--plugin-dir` automatically — `_kame_plugin_dir()` in `xpythonsupport.py` prefers the deployed `<Resources>/plugin` (kame.pro copies `script/plugin` there, and to `$PREFIX/share/kame/plugin` + beside the binary on Linux) and falls back to the source tree; not on Windows, whose sessions would otherwise greet every launch with an MCP error from the POSIX-sh server launcher. Installing **copies only the plugin directory**, so nothing may be referenced with `../` — hence `bin/kame-mcp-server` (POSIX sh) locates `kame_mcp_server.py` and an interpreter carrying `mcp`+`jupyter_client` at run time (`KAME_MCP_SERVER` / `KAME_MCP_PYTHON` override), rather than duplicating the server. Plugin tools are namespaced `mcp__plugin_kame_server__<tool>`. **Rule placement:** core instrument-safety rules stay in the server's `instructions` string because every MCP client sees them (Pydantic AI injects them only with `include_instructions=True`, and `MCPToolset` defaults it to **False** — the agent KAME ships passed nothing, so until 2026-09 its model never saw the rules; build the toolset through `kame_pydantic_ai._toolset()`, which also sets `tool_error_behavior='failed'` so a KAME tool error does not spend pydantic-ai's one-per-tool retry budget); the skill carries the longer procedures for Claude Code only — keeping the core in one place also keeps cross-vendor model comparisons fair.

### Serialization (.kam files)

`.kam` files are Ruby scripts generated by `XRubyWriter` (root entry point `kame/script/xrubywriter.cpp`) and loaded by `XRuby` / `XRubySupport`.

- Nodes with `runtime=true` are written as **comments** and are not restored on load. A node's `runtime=true` flag propagates to all descendants — even `runtime=false` children are commented if any ancestor is `runtime=true`.
- `XListNodeBase` children with `runtime=false` are serialized via `x.last.create(typename, name)` and recreated on load via `createByTypename(type, name)`. The `typename` comes from `getTypename()` and must match the registered key in `XTypeHolder`.
- `XAliasListNode` children are navigated by name (`x.last["name"]` → `getChild(name)`), not re-created.
- **`getTypename()` pitfall for template aliases**: the default `getTypename()` uses `typeid(*this).name()`. For template instantiation aliases (e.g. `using XFoo = XFooX<Functor>`), this returns a mangled name that won't match the registered `XTypeHolder` key. Override `getTypename()` or call `setStoredTypename(type)` inside `createByTypename()` and return it from the override.
- **Python loader (preferred)**: when `USE_PYBIND11` is defined, `.kam` files are routed to `XPython` (`loadKam` in `xpythonsupport.py`) instead of `XRuby`. A minimal translation (strip indentation, `x = Array.new` → `x = _KamStack()`, `x.last` → `x[-1]`, `x.pop` → `x.pop()`) is applied before `exec`. `_KamNode.create()` dispatches to the main thread via `kame_mainthread()` for non-thread-safe lists. This is faster than the Ruby path because `kame_mainthread` uses a dedicated condition variable rather than the Qt event queue. Falls back to Ruby when Python is unavailable.
- **`_KamNode` / `_KamFakeNode`**: `_KamNode` wraps `XNode` for `.kam` access; `_KamFakeNode` silently absorbs operations on nodes that are absent or not downcast to `XListNodeBase` (version-skew tolerance). `cast_to_pyobject` only downcasts to types explicitly registered via `export_xnode<T, XListNodeBase>` — unregistered list types come back as `kame.XNode` and are handled gracefully via `hasattr` guards in `_KamNode.create()`.

## Qt UI (.ui files)

- **No `stretch` property on layouts** — `<property name="stretch">` on a `QBoxLayout` is not valid in Qt's UI parser and silently breaks layout. Control stretch per-widget via `sizePolicy`:
  ```xml
  <property name="sizePolicy">
    <sizepolicy hsizetype="Preferred" vsizetype="Expanding">
      <horstretch>0</horstretch>
      <verstretch>1</verstretch>
    </sizepolicy>
  </property>
  ```
- **Bare layout in QVBoxLayout** — a bare `QLayout` (no wrapping widget) cannot have a size policy set on it; if placed alongside a `QWidget` in a `QVBoxLayout` it will consume all vertical space. Wrap in a `QWidget` if size policy control is needed.
- **Prefer `setEnabled` over `setVisible`** for optional form sections — hiding a widget collapses the layout and makes the form look broken; disabling keeps layout stable and signals inactivity.

### Form style conventions (when generating a new .ui)

Surveyed from all 53 forms in the repo (`kame/forms/`, `kame/graph/`, `modules/**`). Three archetypes recur — pick the matching one and copy its exemplar rather than generating free-form:

1. **Settings panel** (most driver forms) — exemplars: `modules/dcsource/core/dcsourceform.ui` (small, vertical), `modules/motor/core/motorform.ui` (dense). `QMainWindow` + central `QWidget` + top-level `QGridLayout` (`QVBoxLayout` for a simple stack). Rows are `QHBoxLayout`s of label + field + unit label. Section headers are `QGroupBox`es; use a `QToolBox` (accordion) when the same page repeats per channel/loop (`tempcontrolform.ui`). Large action buttons (`RVS`/`STOP`/`FWD`/`HOME`) sit in a row of plain `QPushButton`s.
2. **Graph + controls** — exemplars: `modules/networkanalyzer/core/networkanalyzerform.ui` (controls column right of graph), `modules/nmr/nmrpulseform.ui` (controls left, analysis rows under the graph). Top-level `QHBoxLayout` with two columns: the graph column is a `QVBoxLayout` holding the dump-file row (`m_edDump` line edit + browse `QToolButton` + `m_btnDump` + optional `MATH` tool button) above an `XQGraph`, plus optional analysis rows below; the other column is a `QVBoxLayout` of `QGroupBox`es. `XQGraph` is a promoted custom widget (`<customwidget>`: class `XQGraph`, extends `QWidget`, header `graphwidget.h`; the instance carries `native="true"`), sizePolicy Expanding×Expanding with `minimumSize` width ~300; keep everything else Preferred/Fixed so the graph absorbs all resize.
3. **Many-panel instrument** — exemplar: `modules/dso/core/dsoform.ui`. Central widget = graph + dump row; each control group (`Trigger Setup`, `Trace1`…) is a `QDockWidget` docked around it.

Details, whichever archetype:
- **Margins/spacing**: explicit 2–4 px margins on every layout (4 dominant, 2 for tight inner layouts), spacing 4 — do not rely on `<layoutdefault>`. Initial `geometry` compact: settings panels ~120–350 px wide, graph forms ~600–900 px.
- **Window class by purpose**: driver forms are `QMainWindow` (no `QStatusBar` in the .ui — the C++ ctor calls `statusBar()->hide()`); panes embedded in the main KAME window (`kame/forms/*`) are plain `QWidget`; `QDialog` only for modal dialogs (`graphdialog.ui`, `drivercreate.ui`).
- **Labels**: `QLabel` immediately left of its widget in the same `QHBoxLayout`/grid row, sizePolicy Preferred/Fixed (never Expanding — it steals space from the field). Unit labels (`ms`, `V`, `kHz`, `deg.`) go directly right of the field. `buddy` is not used in this codebase.
- **Alignment**: end vertical stacks with a vertical spacer so controls stay top-aligned on resize. Live readouts are `QLCDNumber` (`m_lcd*`) + unit label; status LEDs are ~40 px wide `QPushButton`s named `m_led*`.
- **Widget naming**: widgets referenced from C++ use `m_<prefix><Name>`: `m_ed` line edit, `m_cmb` combo, `m_ckb` checkbox, `m_btn` push button, `m_tb`/`m_tlb` tool button, `m_spb`/`m_dbl` spin boxes, `m_lcd`, `m_led`, `m_graph`/`m_graphwidget` (XQGraph), `m_lbl` label toggled/retexted from code. Purely decorative labels keep uic default names (`textLabelN`).
- **Always emit `<tabstops>`** listing every interactive widget in visual order — two-thirds of existing forms carry them, and creation order is not a reliable tab order once grids are involved.
- **Visually verify the result** — render the form to a PNG and look at it before finishing (alignment, margins, clipped labels):
  ```bash
  cd tools/uipreview && ~/Qt6/6.10.1/macos/bin/qmake && make   # once per session
  QT_QPA_PLATFORM=offscreen ./uipreview.app/Contents/MacOS/uipreview <form.ui> /tmp/preview.png
  ```
  For forms containing `XQGraph`, substitute it first: `sed 's/class="XQGraph"/class="QWidget"/' form.ui > /tmp/f.ui`. Compare side-by-side with the exemplar rendered the same way.

## Code Conventions

- All exported symbols use `DECLSPEC_KAME` macro
- **Never let a build-file macro change a class's layout.** A data member or
  virtual function behind `#ifdef SOMETHING` in a header is safe only while
  every translation unit agrees on `SOMETHING` — and macros from `.pro`/`.pri`
  do not have to agree, because each target evaluates its own. `kame.pri`
  handed `USE_RUBY` to `libkame` and all 44 module targets while only
  `kame/kame.pro` looked for `ruby.h`; on a Mac without it the app answered
  "no" and everyone else "yes". `shared_ptr<XRuby> m_ruby` behind that macro
  split `sizeof(XMeasure)` by 16 bytes, so the modules' `m_interfaces` landed
  exactly on the app's `m_drivers` — `meas->interfaces()->insert()` from a
  module put an `XInterface` into the *driver* list, and the next
  `static_pointer_cast<XDriver>` walked it. Adding any driver crashed
  (`8bb86a9b6`). A conditional *virtual* does the same to the vtable.
  Two rules follow: a macro that only one target can decide must be defined by
  that target's own `.pro` (`USE_RUBY` now lives in `kame/kame.pro`, and only
  `kame.cpp` / `measure.cpp` / `kame.h` may test it), and a class member must
  never sit inside a conditional — gate the *body* in the `.cpp` instead.
  Guarding a whole class or file is fine: it then either exists or fails to
  compile, rather than silently disagreeing about offsets. Enforced by
  `tools/audit/check_conditional_layout.py`, which derives the risky macro set
  from the build files themselves.
- **Never use `slots`, `signals`, or `emit` as C++ identifiers** (variable / parameter / member / function names) in any header reachable from a Qt translation unit — i.e. anything `kame/` includes, which includes the entire `kamestm/` STM core (`transaction.h` etc.). Qt's `<QObject>` does `#define slots`, `#define signals public`, `#define emit`, so a parameter named `slots` makes `slots[i]` expand to `[i]` — parsed as a stray lambda → `error: expected body of lambda expression`. These build fine in the Qt-free standalone `kamestm/tests/` harness, so the breakage only surfaces when a Qt module (e.g. `modules/levelmeter/`) is compiled. Use a distinct name (e.g. `slotv` for a slot array — see `Snapshot::LookupMemo::find_slow_`/`set`/`archive_`). The uppercase `SLOTS` constant and prefixed names like `s_sleep_slots` / `m_lookup_slots` / `NEGOTIATE_SLEEP_SLOTS` are safe (the macro is the bare lowercase token). To check a header in isolation: `clang++ -fsyntax-only -D slots= -D 'signals=public' -D emit= ...`.
- Node payload fields are public members of the nested `Payload` struct inside each node class
- Prefer `iterate_commit` / `iterate_commit_if` over manual retry loops for transactions
- Time-stamping: use `XTime` from `kamestm/xtime.h`; `m_recordTime` is set by the driver when data is captured
- **Never hold a plain mutex across a `Snapshot`/`Transaction`** when driver threads can acquire that same mutex from *inside* an in-flight transaction. The GUI thread sleeping in STM negotiation while holding the mutex + the driver's Tx (tagged as oldest contender) blocking on the mutex = system-wide STM stall, terminated by the negotiation HANG watchdog (`abort()` after 3×5 s cap hits in `_negotiate_internal`). Observed cycle (2026-07-10 crash): `paintGL` → `OnAxisObject::toScreen()` held the OSO `m_mutex` (and `paintGL`'s draw loops held `m_mutexOSO`) across `Snapshot(*plot)`, vs. `XOpticalSpectrometer::analyzeRaw` → math-tool `placeObject()`/`createOnScreenObjectWeakly()` inside `finishWritingRaw`'s Tx. Fix pattern: copy the mutex-guarded fields (or OSO lists) under a short lock, release, then take the Snapshot / draw (`onscreenobject.cpp`, `graphpaintergl.cpp`). A racing writer only yields a one-frame-stale drawing; `requestRepaint()` redraws.
- **Safe list release** — before calling `list->release(node)`, guard with `Snapshot shot(*list); if(shot.isUpperOf(*node))` to prevent double-release crashes at shutdown (the list may have already cleared the node before the owning object's destructor runs).
- **Snapshot containment check** — use `shot.isUpperOf(*node)` to test whether a node is in a snapshot, **not** `try { shot.at(*node) } catch (NodeNotFoundError &)`. An inner catch masks any `NodeNotFoundError` that an outer catch block was meant to handle. `isUpperOf` is also the correct semantic: it is a direct O(1) containment predicate, not an exception-driven fallback.
- **`QPointer` for widget references in async callbacks** — store `QPointer<QWidget>` (not a raw pointer) when a widget reference is held across asynchronous callbacks (e.g. `Talker`/`Listener` or `TalkerOnce` signals). `QPointer` auto-nullifies when Qt destroys the widget; a raw pointer becomes dangling. Check `if(!m_widget)` before use. Example: `XWaveNGraph::m_btnMathTool` was changed from `QToolButton *` to `QPointer<QToolButton>` to fix a crash during `.kam` loading under concurrent driver creation.
- **`XCalibratedEntry` is a proper `XDriver`** — it lives in `XCalibratedEntryList` (not `XDriverList`) and owns its `XScalarEntry` as a direct child. In `onVisualization` callbacks, `shot.isUpperOf(*entry)` is always true for calibrated entries; no fallback snapshot is needed.
- **`XPointerItemNode::lsnOnListChanged` uses a fresh list snapshot** — when forwarding `onListChanged` to item-level listeners (e.g. combo box connectors with `FLAG_AVOID_DUP`), the method takes a fresh `Snapshot(*list)` instead of reusing the `shot` parameter from the triggering transaction. This is necessary because immediate listeners earlier in the same `onListChanged` dispatch loop may insert new entries (e.g. `XCalibratedEntry` proxy creation during pending-label resolution); the original `shot` would not contain those entries, and `FLAG_AVOID_DUP` deduplication would discard the newer event that does.
- **`weak_ptr::lock()` null check** — always check the return value of `weak_ptr::lock()` before dereferencing. In particular, `m_entries.lock()` in `XValGraph` and `XCalibratedEntry` can return `nullptr` during shutdown; dereference without a guard crashes.
- **`kame_mainthread` GIL scope** — the GIL release in `kame_mainthread` must be scoped to only the blocking wait (`talk` + condition wait). Python object operations (`status.is()`, `PyErr_SetString`) before and after the wait require the GIL.
- **Nested transaction for child-node init in constructors** — when a node constructor creates child nodes with non-transactional `create<T>(name, runtime)` and needs to initialize them (e.g. populating `XComboNode` items), do **not** use the outer `tr_meas` transaction passed from `createByTypename()`. The child is inserted outside that transaction's scope and `tr_meas` cannot see it, causing the transaction to stall (especially during `.kam` loading). Instead, use a nested `iterate_commit` on the node's own subtree:
  ```cpp
  // WRONG — stalls during .kam loading:
  MyNode::MyNode(..., Transaction &tr_meas, ...) :
      m_combo(create<XComboNode>("Combo", false)) {
      tr_meas[ *m_combo].add({"A", "B"});  // tr_meas can't see m_combo
  }
  // CORRECT — use own transaction:
  MyNode::MyNode(..., Transaction &tr_meas, ...) :
      m_combo(create<XComboNode>("Combo", false)) {
      iterate_commit([=](Transaction &tr){
          tr[ *m_combo].add({"A", "B"});
      });
  }
  ```

### Driver-authoring rules (from the 2026-07 crash audits — check EVERY new/modified driver against all six)

Rules 1, 3, 4, and 6 — plus the Payload pointer-to-const rule from the STM
section — are enforced mechanically by `tools/audit/run_audits.sh`
(node-name collisions, iterate_commit side effects, pybind GIL, UI-touching
listeners, non-const Payload pointees, build-macro-dependent class layout) —
run it after touching any driver; it
also runs as a pre-commit hook (enable once per clone:
`git config core.hooksPath .githooks`) and in CI (`.github/workflows/audit.yml`).
Pre-existing findings are grandfathered in `tools/audit/stm_closures.baseline`
(ratchet: counts may only go down; regenerate with `--update-baseline` after
fixing some). Suppress a reviewed false positive with `// audit-ok: <reason>`.

`run_audits.sh` also runs `tools/audit/check_no_dcas.sh`, which guards
**kamepoolalloc's no-DCAS invariant**: the allocator deliberately supports
hosts where `atomic<uint64_t>` is *not* lock-free (RV32, ARMv5/v6, MIPS32,
i386/i486), where a 64-bit atomic becomes a **locked** libatomic call — one in
a free path silently destroys lock-freedom. Two phases: the
`KAME_FORCE_UINT32_BITMAP` fallback in `allocator_prv.h` still compiles, and a
`-m32 -march=i486` compile of `allocator.cpp` exports no `__atomic_*_8`
(CMPXCHG8B is i586/Pentium+, **not** i486 — so an i486 build is the cheapest
mechanical probe for this without RV32/ARMv6 hardware). Phase 2 needs
`gcc-multilib g++-multilib` and skips with a notice when absent (macOS always
skips it) — a skip is not a failure. It costs ~20 s, so the pre-commit hook
runs it only when `kamepoolalloc/` is staged; set `KAME_AUDIT_SKIP_NO_DCAS=1`
to skip it by hand. **New counters in `allocator.cpp` must be pointer-width**
(`rt_counter_t`), not `unsigned long long` — this check caught the §75 RT
counters after they put a CMPXCHG8B loop into `deallocate_chunk`. A counter
that genuinely needs 64 bits (`g_alloc_size_histo`, bumped per allocation)
must say so in a comment and accept that it cannot build on a no-DCAS host.

1. **`iterate_commit` closures must be idempotent** — the closure re-runs on every CAS
   retry. Never perform a non-rollbackable side effect inside: no `free`/`delete`/
   `fftw_free` of pointers read from committed state (the failed commit rolls the
   *pointer* back but not the *free* → double free on retry; `90b92913d`), no hardware
   I/O, no `gErrPrint`/nested `trans().talk()` (fires once per retry), no conditional
   writes to ref-captured locals read after commit unless they are reset at the TOP of
   the closure (`4dcf84649`: a latched `skipped` flag silently dropped records).
   Allocate/free/print/IO **before or after** the transaction; inside, only read
   `tr`/`shot` and assign.
2. **pybind11 Payload bindings must survive the "nothing recorded yet" state** —
   Python/MCP can call any binding at any moment, including before the first record and
   between `XSkippedRecordError` commits. Validate shared_ptr non-null, container size
   against the exact index arithmetic, and dimensions nonzero, then throw
   `std::runtime_error`/`std::out_of_range` (pybind11 → clean Python exception). Never
   let a null deref, empty-vector `operator[]`, or Eigen dimension assert reach the C
   level — that aborts the whole process from the Python thread (`8ebf656a8`,
   `d5aefdc46`). If a Payload has a user-provided constructor, EVERY scalar member must
   be in its init list (a fresh Payload without one is value-initialized; with one,
   omitted scalars are indeterminate — XDSO `m_numChannels` fed 0/0 → SIGFPE).
3. **Node name strings must be unique among siblings and match the accessor spelling** —
   `create<>("Name")` collisions leave the later sibling unreachable via Python/.kam/
   NodeBrowser, and when both are `runtime=false` they corrupt .kam round-trips
   (`ebe414df6`: two "AnalysisMethod" siblings). After adding a driver, grep its
   `create<` calls for duplicates and typos.
4. **Never enter STM negotiation while holding the GIL** — `Snapshot`/`Transaction`
   construction, `commit`, and `iterate_commit` in a pybind binding need
   `py::call_guard<py::gil_scoped_release>` (or a manual scoped release): Python driver
   overrides and math-tool functors acquire the GIL from *inside* in-flight
   transactions, so GIL-held negotiation deadlocks the STM (HANG watchdog abort) —
   the GIL is just another "plain mutex" for the rule above (`d5aefdc46`).
   So do calls that commit inside — `createByTypename()`, a list's
   `release()`, `insert(child)` — whose listeners start transactions of their
   own; `insert(tr, child)`, whose check for cycles takes a `Snapshot` of a child
   that is in use elsewhere;
   and a closure run through `kame_mainthread` is no exemption, since the
   main thread holds the GIL while it runs it (the 2026-11-02 abort: a chart
   made for a new 2D math tool's entry negotiated against a driver thread
   waiting for the GIL in `~PyFunc2DMathTool`).
   Exception to the call_guard form: a `py::init` factory returning a holder
   (`shared_ptr<N>`) must release inside the lambda instead, because pybind11
   registers the returned holder within the guarded call and that registration
   needs the GIL (`export_xnode` in `kame/driver/pythondriver.h`). A by-value
   return (`Snapshot`) is registered after the guard and may use call_guard.
5. **Poll loops and handles must tolerate concurrent close** — back off (`msecsleep`)
   in the `catch(XInterfaceError&)` path of any `while(!terminated)` poll loop, and
   null-check any device handle before passing it to a C API that asserts instead of
   returning an error (libusb: `4cdc728c6`, `9c1e9e40f`). Also never call interface
   I/O from inside a transaction lambda — it takes the interface mutex, which converts
   ~30 currently-safe lock sites into the deadlock class above.
6. **Listener callbacks doing Qt UI work need `Listener::FLAG_MAIN_THREAD_CALL`** —
   without it the callback runs inline on the committing thread, and Python/MCP
   commits fire it on the scripting thread: any `m_form->` access, `xqcon_create`,
   or widget method call is then a cross-thread Qt call (UB/crash; `b6d5f7e6b`:
   tempcontrol connector rebuild, XMicroCAM QTextDocument access). Pair with
   `FLAG_AVOID_DUP` unless every event matters. Conversely, callbacks that only do
   STM/interface work should NOT take the flag (adds main-thread latency).
   `FLAG_AVOID_DUP` is legal **only** together with `FLAG_MAIN_THREAD_CALL`
   (and `FLAG_DELAY_*` only with `FLAG_AVOID_DUP`): `Listener`'s constructor
   asserts it, and on clang `KAME_LISTENER_FLAGS_CHECK` (a `diagnose_if` on
   `Talker::connect`/`connectWeakly` in `kamestm/transaction_signal.h`) turns a
   constant violation into a compile error. A lone `FLAG_AVOID_DUP` once
   compiled, passed the audits, and aborted KAME when its driver was created.

## Ohtaka (ISSP supercomputer) operating rules

When this Claude session is running on the Ohtaka login node (System B at ISSP, U-Tokyo), the login node is a **shared resource** and benchmarks/long jobs must NOT execute there directly. The pool allocator and STM stress / soak tests are the workloads most likely to harm shared interactivity if mis-run.

- **Working directory** — confine all work to `~/kame-claude/` (clone, builds, scratch). Do not touch other users' files or the system module tree.
- **Never run bench/test workloads on the login node** — wrap with `srun --exclusive` (or the appropriate `sbatch` job script) on a compute node. This applies to `ctest`, `bench_compare.sh`, `alloc_*_test`, the STM transaction tests, and any multi-threaded soak. The login node is fine for `cmake -B`, `cmake --build` (small parallelism), `git`, file edits, and reading test output.
- **Benchmark methodology** — for any number reported back to the user or written into a README:
  - Run on a compute node via `srun --exclusive` (one job per measurement).
  - Take **median of 5+ runs**; record min/max alongside.
  - Confirm node sanity before measuring: `lscpu --extended`, `dmesg | tail`, `numactl --hardware`.
  - Note the SLURM partition, node ID, governor (`/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`) and turbo state in the commit message or README footnote — Ohtaka results are only meaningful with that provenance.
- **Profiling: no perf — use VTune** (verified 2026-06-10): `perf` is not installed on Ohtaka (neither login nor compute nodes; `kernel.perf_event_paranoid=2`), so there are no PMU counter numbers (insns/cycles must be derived from disassembly + rate). Instead use **VTune 2023 user-mode sampling**, which works on the EPYC compute nodes:
  - `source /opt/intel/oneapi/vtune/latest/vtune-vars.sh || true` — source **without `set -u`** (the vars script trips on unbound variables and kills the wrapper script).
  - Collect inside the srun job: `vtune -collect hotspots -result-dir <dir> -- env LD_PRELOAD=<lib> <bench> ...`. Do NOT pass `-knob sampling-interval=...` (rejected by hotspots on 2023.0); default interval needs ≳20 s of runtime (e.g. 3G bench_loop iters) for a usable sample count.
  - The result dir gets a `.<hostname>` suffix appended (e.g. `vtune_kame64.c15u02n4`). Reporting is fine on the login node: `vtune -report hotspots -result-dir <dir>.<node> -format text`. Function-level only — `-source-object` asm view fails because the bench tree builds without `-g` (RelWithDebInfo flags emptied, see below).
- **No destructive ops on shared paths** — never `rm -rf` outside `~/kame-claude/`. No `module load`/`module unload` chains that leak environment to the user's shell — wrap each session in its own subshell.
- **Multi-Claude coordination** — when an Ohtaka Claude session runs in parallel with a cloud Claude session, the Ohtaka session specializes in: (a) absolute-number benchmarks, (b) perf-event profiling, (c) long soak / many-thread STM tests, (d) updating READMEs/tables with the resulting numbers. The cloud session keeps doing code edits, TLA+, GenMC, doc structure. Both rebase frequently from `origin/master` to keep merges trivial; flag any in-flight feature branch in the commit message.
- **Local environment specifics** (discovered 2026-06-10):
  - The benchmark checkout lives at `~/kame` (a symlink to `~/KAME`); the main test/bench build tree is `~/kame/build/tests` (configured from `tests/`, producing `kamestm-tests/` and `kamepoolalloc-tests/` subdirs).
  - That tree is built with **clang** from `~/llvm-install/bin/clang++` (CMAKE_BUILD_TYPE=RelWithDebInfo, `-O3 -DNDEBUG`) — NOT GCC. The system `/usr/bin/g++` is GCC 8 (el8) and too old for this codebase (`[[unlikely]]` etc. fail). Any "Linux benchmark" result from this tree is a **clang** number; don't attribute layout effects to GCC.
  - SLURM partition for benches: `i8cpu` (AMD EPYC 7702, 128 cores, 8 NUMA nodes, `THP=always`, no cpufreq governor exposed; node names like `c15uNNnN`). Typical invocation from `build/tests`: `srun -p i8cpu --time=00:30:00 --exclusive ../../kamepoolalloc/tests/bench/bench_compare.sh --build-dir kamepoolalloc-tests --mimalloc ~/mimalloc-bench/extern/mi3/out/release/libmimalloc.so --jemalloc ~/mimalloc-bench/extern/je/lib/libjemalloc.so --threads 128`.
  - `srun` is wrapped by `/home/system/bin/check_usage`, which mangles multi-line `bash -c '...'` arguments (syntax error at `do`). Put multi-command payloads in a script file and `srun` the file. The script must be `chmod +x` — srun `execve()`s it directly (Permission denied otherwise).
  - **CMake flag pitfall for experiment trees**: the main tree was configured with `CMAKE_CXX_FLAGS_RELWITHDEBINFO` **emptied**, so it compiles at plain `-O3` (no `-g`). A fresh `cmake -B` with only `-DCMAKE_CXX_FLAGS=...` gets the default `-O2 -g -DNDEBUG` appended *after* the user flags — the trailing `-O2` silently overrides `-O3`. Any A/B tree must replicate the base cache exactly: `-DCMAKE_CXX_FLAGS_RELWITHDEBINFO="" -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -lpthread" -DUSE_KAME_ALLOCATOR=ON` plus the experiment define inside `CMAKE_CXX_FLAGS`. Sanity check: `libkamepoolalloc.so` ≈ 0.8 MB (0.6 MB in June 2026; code has been added since — `README_BENCH_OHTAKA.md` §1); ≈ 2.1 MB means `-g` leaked in and the tree is `-O2`. (The 2026-06-10 ring-era trees `build-cfifo`/`build-l0`/`build-gateoff` under `~/kame-claude/` all had the `-O2 -g` append — A/Bs *among* them were fair, but any arm compared against the main tree was -O2-vs--O3 confounded.)
  - Compile-flag A/Bs follow the same interleave rule: ONE bench binary (from the base tree), alternate `LD_PRELOAD` of the two trees' `libkamepoolalloc.so` per run inside one srun job — see `~/kame-claude/stash_bench.sh` / `mi_ab.sh` for the template.
  - 16 KiB results vary up to ±20% across nodes/runs even with `--exclusive`; for any A/B claim, run both arms **interleaved in one srun job on one node** (same bench binary, alternate preloads) and compare medians.
  - **cmake side-tree flags gotcha** (discovered 2026-06-10, stash A/B): configuring a fresh A/B tree with plain `cmake -DCMAKE_CXX_FLAGS="-DSOME_FLAG=1" -DCMAKE_BUILD_TYPE=RelWithDebInfo` still appends the default `CMAKE_CXX_FLAGS_RELWITHDEBINFO="-O2 -g -DNDEBUG"` AFTER your flags — the `-O2` silently overrides the main tree's `-O3`. Pass `-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=""` (mirroring the main tree's cache) and confirm parity by comparing `.so` sizes against the main tree. The ring-era side builds (`build-cfifo`/`build-l0`/`build-gateoff`) were all `-O2`: their side-vs-side A/Bs are self-consistent, but do NOT compare them against main-tree (`-O3`) numbers.
  - `git push` to GitHub fails on the login node (no credential helper, no gh, no SSH key) — leave commits local and tell the user to push. Under heavy login-node load even `git pull` can stall — prefer `scp` of a `git format-patch` file + local `git apply` for small handoffs.