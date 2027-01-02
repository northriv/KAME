# kamestm

[![License: Apache-2.0 OR GPL-2.0+](https://img.shields.io/badge/License-Apache--2.0_OR_GPL--2.0%2B-blue.svg)](#license)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)]()
[![Platforms](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows%20(MinGW%20%2B%20MSVC)-lightgrey)]()
[![arXiv](https://img.shields.io/badge/arXiv-2608.12024-b31b1b.svg)](https://arxiv.org/abs/2608.12024)

Lock-free software transactional memory (STM) primitives — the
snapshot/transaction core from the [KAME](https://github.com/northriv/KAME)
measurement framework, extracted as a stand-alone, **predominantly
header-only** library: templates in headers plus three small support
translation units (`threadlocal` / `xthread` / `xtime`).

**Paper:** the design, its 16 years of measurement-platform service and the
formal verification are described in K. Kitagawa, *Formally Verified
Lock-Free Software Transactional Memory for Scientific Measurement*,
[arXiv:2608.12024](https://arxiv.org/abs/2608.12024) (2026) — see
[Citing](#citing).

**Guarantee:** from 9.2 beta on, no lost update, consistent snapshots, and progress
of every transaction, for any number of threads and any acyclic graph that
changes while it is used — proved in Lean 4 for a model of the code, under the
conditions in [What is guaranteed](#what-is-guaranteed-from-92-beta-on).

**What it is for.**  Shared **tree-structured** state with many concurrent
writers and readers, where a reader may hold an immutable subtree snapshot
for as long as it likes — a plot redrawing from one, an analysis pass, a
script inspecting the tree.  It offers O(1) snapshot acquisition, atomic
publication of a whole subtree, and oldest-wins arbitration under
contention, none of which lock the live tree.  If your shared state is a
flat set of independent variables, a conventional STM (or plain atomics)
will serve you better; the tree, the retained snapshots and the
subtree-consistency guarantee are what this one buys.

Dual-licensed under your choice of **Apache 2.0 OR GPL-2.0-or-later**
so it embeds cleanly into permissive / proprietary projects (Apache
path) or links into GPLv2-only projects such as KAME itself (GPL path).

**Production-stable in KAME** — the STM core has been the foundation of the
KAME node tree in continuous research-lab use since around 2010 (its
`atomic_shared_ptr` engine dates to 2006).  Builds and passes the standalone
test suite on macOS clang, Linux gcc/clang (64-bit + 32-bit),
Windows MinGW64 + lld, and Windows MSVC.

**Try it** (builds the standalone suite of 28 tests; see
[Build / Use](#build--use) to consume the library from your own project):

```bash
cmake -S tests -B build && cmake --build build && ctest --test-dir build
```

## What's in here

The library provides the **snapshot + transaction-commit core** of the KAME
STM design.  It builds on the **atomic primitives — `atomic.h`,
`atomic_mfence.h`, and `atomic_smart_ptr.h` (the tagged-pointer lock-free
`atomic_shared_ptr` / `local_shared_ptr` that is the engine under every
Snapshot) — which live in [`kamepoolalloc/`](../kamepoolalloc)**, their single
shared home (shared with the pool allocator), and are included header-only here
(no `libkamepoolalloc` link; see [Dependencies](#dependencies)).

| Header | Role |
|---|---|
| `atomic_queue.h` | Lock-free MPMC queue |
| `xthread.h` + `xthread.cpp` | `XMutex` / `XCondition` / `XRecursiveMutex` wrappers around `std::mutex` |
| `xwaitcell.h` | `XWaitCell` — timed wait-on-address, the primitive a losing transaction parks on. **Mutex-less** on macOS (`__ulock_wait`) and Linux (`futex(FUTEX_WAIT_PRIVATE)`); portable mutex + condvar fallback elsewhere (see [Realtime behaviour](#realtime-behaviour)) |
| `threadlocal.h` + `threadlocal.cpp` | `XThreadLocal<T, Tag>` with deterministic per-thread teardown |
| `xtime.h` + `xtime.cpp` | Monotonic time helpers used by Lamport-clock serial numbers |
| `transaction.h`, `transaction_impl.h`, `transaction_signal.h` | The STM core: `Snapshot<XN>`, `Transaction<XN>`, `Node<XN>`, `Talker<...>`.  Include `transaction.h`; the one source file that instantiates your node class also includes `transaction_impl.h` |
| `transaction_definitions.h`, `transaction_detail.h` | Compile-time settings, and what `transaction.h` is built on: priorities, wait budgets, thread-local state |
| `transaction_negotiation.h`, `transaction_neg_impl.h` | [Collision negotiation](#collision-negotiation): who retries now and who waits |
| `transaction_journal.h` | Optional: a bounded, ordered record of committed changes, which the application fills from its listeners |
| `fast_vector.h`, `support.h` | A small vector with inline storage; symbol-visibility macros for a build without the rest of KAME |

Out of scope (lives in `kame/` proper): `XNode`, the higher-level
node hierarchy on top of `Transactional::Node`.  Pull-out of that
layer is tracked separately.

## The STM model

KAME's core data model is a lock-free, snapshot-based STM (`transaction.h`).
All instrument data lives in a tree of `Node<XN>` objects; reads and writes are
expressed as **snapshots** and **transactions** rather than locks.

```
Node<XN>
 └─ Linkage  ──atomic_shared_ptr──▶  PacketWrapper
                                          └─ Packet
                                              ├─ Payload   (user data)
                                              └─ PacketList (child packets)
```

**Reading — O(1) snapshot:**

```cpp
Snapshot<NodeA> shot(node);         // atomic load, no lock
double x = shot[node].m_x;
```

**Writing — optimistic transaction with automatic retry:**

```cpp
node.iterate_commit([](Transaction<NodeA> &tr) {
    tr[node].m_x += 1;             // copy-on-write on first access
});                                 // retried automatically on conflict
```

**How commits work:**

1. `Transaction` saves `m_oldpacket` at construction.
2. `operator[]` clones the payload (copy-on-write) on first write, stamping it with a unique serial.
3. `commit()` does a single CAS on `Linkage`; if `packet != m_oldpacket` a conflict is detected and the transaction retries.
4. Listeners receive deferred events only after a successful commit — no intermediate states are visible.

`iterate_commit_while(lambda)` lets the caller abort the retry loop (return `false` from the lambda to stop), enabling conditional transactions.

> **Caution:** Taking a nested `Snapshot` inside a transaction can trigger bundling, which may cause the transaction's CAS to always fail. This is not a data corruption issue but a liveness issue — the transaction retries indefinitely. This occurs when the `Snapshot` target is an ancestor of the transaction target, or when hard links exist (a child with two parents) and a `Snapshot` on one parent's tree interferes with the other. Use `tr[*node]` instead of a nested `Snapshot` in these situations.
>
> The hard-link case is formally modelled in `tests/tlaplus/BundleUnbundle_hardlink_*.tla` (seven topology/pattern variants, incl. the conditional nested-sub-bundle gate-scope model); see `tests/VERIFICATION.md` §5.

**Transactions inside a closure.**  The code of a transaction may run others, on nodes
outside its own tree.  Each of these commits by itself: if the outer one is tried again,
its code runs again with all that is inside, and what the inner ones have committed stays.
Inside a transaction of priority `NORMAL` or `HIGHEST`, the inner ones take over its start
time and its rank against other transactions, whatever the thread's priority is by then.
Threads that nest the same nodes in opposite orders therefore do not wait for each other for
good, as they could up to 9.2 beta.  It also means that the inner ones go before every
transaction of the same priority that has started after the outer one, for as long as that
runs.  Keep such code short.  And do not change the thread's priority in there: how the inner
ones tag and wait follows the priority at that moment, not their rank.  In 9.2 and 9.2.1 this
could stop a node for good: where the outer one was of low priority, and an inner one of
higher priority had started in the same microsecond and tagged the same node, the tag of the
inner one stayed there, and other threads could not write to that node any more.

## Lock-free atomic shared pointer

The O(1) snapshot reads and CAS-based commits above require a shared pointer that is itself lock-free. `atomic_shared_ptr` (in `kamepoolalloc/atomic_smart_ptr.h`, introduced in January 2006 as part of the 2.0-beta3 rewrite) provides this. It is a custom implementation of what C++20 calls `std::atomic<shared_ptr>`.

The core technique embeds a small **local reference counter** in the low bits of the pointer to the reference-control block — bits guaranteed zero by allocator alignment. `acquire_tag_ref_()` atomically increments this local counter via CAS to "pin" the pointer for reading; `release_tag_ref_()` decrements it. Between these two calls, even if another thread swaps the pointer, the object cannot be freed because the local count is non-zero. A separate **global reference counter** in the control block tracks long-lived ownership (copies held across scopes). Setters transfer any outstanding local count to the global counter before swapping, so `release_tag_ref_()` can fall back to decrementing the global counter if the pointer changed.

For types that inherit `atomic_countable` (`Payload`, `Packet` and `PacketWrapper` do), the global reference counter is stored inside the object itself (**intrusive counting**), eliminating a separate heap allocation per shared-pointer instance. Non-intrusive types get an external control block (`atomic_shared_ptr_gref_`).

**Comparison with standard-library implementations (as of late 2024):**

| Implementation | Technique | Lock-free? |
|---|---|---|
| libstdc++ (GCC) | Spinlock on internal table | No — vulnerable to priority inversion |
| MSVC | Lock bit + `WaitOnAddress` | No — blocking under contention |
| libc++ (Clang) | Not yet implemented | N/A |
| KAME (2006–) | Tagged-pointer CAS | Yes — lock-free reads and writes |

The CAS primitives and memory barriers delegate to `std::atomic` and `std::atomic_thread_fence` (`kamepoolalloc/atomic.h` / `atomic_mfence.h`). The earlier hand-written x86 / PowerPC / ARM assembly fences have been removed in favour of this portable C++17 path.

## Bundling

One CAS commits a whole subtree because of *bundling*: a parent packet absorbs
the packets of its children in several CAS steps, and then a single atomic
pointer holds the entire subtree.  An `m_missing` flag marks a packet that does
not have the latest packets of its children; the next `Snapshot` of that node
bundles them again.

## Collision negotiation

When transactions collide, `ScopedNegotiateLinkage::_negotiate()` lets the
*oldest* one win and makes the others wait, so that they do not go on
disturbing each other.

* **Age.**  A transaction carries one stamp, `m_started_time`, for all its
  retries: start time in µs, priority class and thread id.  The earlier start is
  the older; within the same µs, the smaller thread id is.
* **Tags.**  With `Snapshot::tag_as_contender()` a transaction writes its stamp
  into the slot `m_transaction_started_time` of a linkage: on its own node from
  the start, elsewhere after it has collided there.  As a rule only an older
  transaction overwrites a tag.  There are four exceptions.  A lower priority
  never overwrites a `HIGHEST` tag, however old it is itself.  `HIGHEST` takes
  over the privileged stamp of a lower priority that it has been stuck behind
  for 100 µs (`KAME_STM_PREEMPT_WINDOW_US`).  And for the first 100 µs of its
  life, a transaction with privilege goes before an older one without.  The
  fourth is an expired stamp, see below.
* **Waiting.**  A plain tag makes a younger transaction wait for a time that
  grows with the difference in age.  It backs off, then **parks** on a timed
  wait-on-address (`XWaitCell`, mutex-less on macOS and Linux; see
  [Realtime behaviour](#realtime-behaviour)).  `HIGHEST` never parks: it only
  spins, behind an older `HIGHEST`.
* **Privilege.**  A *Reserved* stamp keeps every younger transaction waiting
  until the stamp is gone (`fair_mode_blocks_me`).  A transaction turns its tags
  into such stamps once the livelock probe finds that it owns all of them and
  still keeps retrying.  After `KAME_STM_CLAIM_ALL_RETRIES` (64) retries, passes
  of the loops inside one attempt included, it places one on every linkage
  *before* it reads it, as a `HIGHEST` transaction does from the start on nearly
  all of them.
* **Expiry.**  Only the privilege of the low priorities (`LOWEST`,
  `UI_DEFERRABLE`, `SCRIPTING`) expires, about 50 ms after its transaction
  started.  Any transaction whose own stamp has not expired may then overwrite
  the stamp.  That of `NORMAL` and `HIGHEST`, which measurement and drivers use,
  never expires, and an expired transaction does not overwrite it, however old
  it is itself.
* **Release.**  `drop_tags_n_privilege()` clears a transaction's own stamps, by
  CAS: at the commit, in `~Transaction()`, and when a stand-alone `Snapshot`
  is complete.

TLC checks this for livelock in the Layer-2 `BundleUnbundle_*_LLfree` specs,
exhaustively for the thread counts and tree shapes listed in
[tests/VERIFICATION.md](tests/VERIFICATION.md) §3; the tag of a linkage is the
`priorityTag` of a node there.  (`KAME_PER_LINKAGE_PRIVILEGE=0` keeps the
privilege in one global slot, `s_privileged_tidstamp`, instead, and has no
`KAME_STM_CLAIM_ALL_RETRIES`.)

## Comparison with other STM designs

*The following comparison was drafted with AI assistance (Anthropic Claude) and technically reviewed and verified by the maintainers.*

Most widely-used STMs (GHC/Haskell `TVar`, Clojure `Ref`/`dosync`, ScalaSTM) are **flat**: the unit of transaction is a set of independent transactional variables. KAME's STM is instead **tree-structured** — the entire instrument node tree is the shared state, and snapshots are always subtree-consistent. This difference drives several design choices:

| Aspect | Flat STMs (Haskell, Clojure, ScalaSTM) | KAME STM |
|---|---|---|
| Conflict granularity | Per-variable | Per-packet (subtree root) |
| Read model | `readTVar` / `deref` inside transaction | `Snapshot` (outside) or `tr[*node]` (inside) |
| Consistency scope | The read/write set actually accessed, tracked dynamically (not declared up front) | Entire subtree, guaranteed by bundling |
| Commit log | Redo log or write set | Copy-on-write + CAS on single `Linkage` |
| Retry primitive | `retry` / `orElse` (Haskell) | `iterate_commit` / `iterate_commit_while` |
| Blocking | `retry` suspends on read-set change | No data-structure locks; a repeatedly-colliding Tx yields/parks to the privileged (oldest / highest-priority) Tx |
| Memory management | GC | Lock-free `atomic_shared_ptr` (ref-counted) |
| Cost of an atomic multi-object commit | Per-variable logging, paid at commit | **p50 ≈ 439 ns + 94.5 ns × nodes**, measured to 17 nodes; free in the tail, where 17× the nodes costs 1.6× the worst case ([below](#realtime-behaviour)) |
| Hard real-time suitability | Limited (GC pauses) | No GC pauses, and a declared wait budget puts a chosen ceiling on the ordinary wait path — **measured** on a `PREEMPT_RT` host, MAX − budget = 3–7 µs at the shipped 20 ms budget (the host's own floor being 219 ns, measured), 38.3 M commits with zero over 3 ms at a 1 ms budget ([below](#realtime-behaviour)). Still not hard-RT in a strict WCET sense: CAS retry *counts* are not bounded, and the budget cannot bound the wait behind a live privilege holder — that one is the deployment's to bound, with core isolation |

**Compared to Hardware Transactional Memory (Intel TSX/RTM):** HTM aborts on cache-line conflicts regardless of logical independence, and has strict capacity limits. KAME's STM aborts only on semantic conflicts (packet identity change), tolerates large read sets, and degrades gracefully to age-ordered privileged-Tx negotiation (the colliding losers yield to the oldest transaction) rather than falling back to a global lock.

**Compared to TinySTM / NOrec (C libraries):** Both use a global version clock and keep a read/write log per transaction, but differ on per-object metadata — TinySTM uses per-object version locks, whereas NOrec deliberately keeps *none* (it validates the read set by value against the global clock; the name is "No Ownership Records"). KAME avoids the read log entirely — a `Snapshot` is just an immutable pointer, so reads outside a transaction require no transactional read-set logging (O(1) acquisition). The trade-off is that KAME's write path must clone the payload upfront (copy-on-write), whereas log-based STMs defer that cost to commit time.

**What makes KAME's design distinctive** is the *bundling* protocol: rather than tracking which variables a transaction touched, it tracks whether the packet at the subtree root has been replaced since the transaction started. This is efficient for KAME's access pattern (many readers of a stable tree, infrequent writes from acquisition threads) but would be coarser than necessary for workloads with many independent fine-grained variables.

## Realtime behaviour

**A commit's ordinary wait path has a ceiling you choose.**  Declare a wait
budget (`ScopedWaitBudget`; KAME sets 20 ms from
`XPrimaryDriver::downstreamWaitBudgetUS()`) and every ordinary wait inside the
commit is clipped to it.  The **sole exception** is the wait behind a live
privileged peer, which is exempt by design and bounded instead by the holder's
scheduling delay — [below](#the-one-wait-the-budget-cannot-clip), and the
reason core isolation is item 1 of the deployment recipe.  Measured
MAX − budget is **3–7 µs** from 20 ms down to 1 ms, and a 300 s stress run at a
1 ms budget closed 38.3 M commits with zero over a 3 ms deadline — that run is
a *separate* configuration from the table below, which is at the shipped 20 ms
budget; its 38.3 M is not those rows' sample count.  Keep the
budget well above the 300 µs deadline-spin reserve — at or below it the
committer never sleeps, and the deferrable tiers starve (measured −94 % /
−98 % at a 200 µs budget).

Read every number below as an **observed maximum under a tested
configuration**, never as a WCET: the budget bounds *time* on the ordinary
path, the model checking proves *starvation-freedom*, and neither yields a
retry-count bound for a deployment — the three are set side by side in
[Note: retry counts vs time](#note-retry-counts-vs-time).

**Measure the host before quoting any number here.**
`tests/rt_measure.sh floor` runs both instruments with the preconditions
enforced: `tests/latency_floor` (the floor of a timed loop; this host spans
67.9 µs bare → 17.0 µs isolated → **219 ns** under PM-QoS) and `rtla
osnoise` (how long the OS takes the CPU away from a spinning thread; here
50 ms of noise per minute bare → **19–21 µs, C-state exits are essentially
all of it** — so a MAX at or under ~19 µs is not separable from the machine,
while p50–p99.999 are *dominated by* the STM path: one 19 µs hole a minute
cannot lift 1000 commits out of 10⁸ above 7 µs.  Dominated, not free of it —
those holes land inside commits too; what the arithmetic excludes is their
*setting* those percentiles).  `rtla hwnoise` must itself run under
PM-QoS or it re-measures C-states; it has not yet produced a reproducible
firmware figure on this host, so no claim is made about a firmware floor.

Results, PREEMPT_RT i5-7500, isolated core, `SCHED_FIFO`, per-thread
pinning, the pool's realtime contract honoured, plain `Release` build
(**not** `KAME_STM_NEG_DIAG`, whose pass timer puts two clock reads per
bundle inside the measured path).  Three runs each, worst-of-three:

| workload | p50 | p99.9 | p99.999 | **MAX** |
|---|---|---|---|---|
| HIGHEST, 5-node commit, peers writing into the same subtree (3 × 300 s) | 896 ns | 3.07 µs | 7.17 µs | **14.8 µs** |
| the same commit with no peer on its subtree (3 × 60 s) | 896 ns | 1.28 µs | 1.28 µs | **1.84 µs** |
| NORMAL under the 20 ms budget (3 × 120 s) | 896 ns | 2.10 ms | 12.6 ms | **20.01 ms** |

**Reproduce with `sudo tests/rt_measure.sh latency <binary>`** — its
`ROW=1|2|3` presets are exactly the three lines.  The script is the
configuration below wrapped so it cannot be half-applied: it pre-flights
`/dev/cpu_dma_latency` and `RLIMIT_RTPRIO` and refuses rather than degrade
to `SCHED_OTHER` with live C-states, pins the governor and restores it, and
rejects a `KAME_STM_NEG_DIAG` binary.  By hand:
`tests/transaction_priority_mixed_test` under `tests/with_pmqos`,
`KAME_MIX_OS_FIFO=1 KAME_MIX_OS_PIN=1`, `taskset` onto the isolated pair,
at the DEFAULT `KAME_MIX_LEAVES=4` (that default *is* the 5-node commit;
raising it changes which phenomena occur, not just their size).  Rows 2
and 3 add `KAME_MIX_DISJOINT=1` / `KAME_MIX_ACQ_NORMAL=1`.

**Read every figure as its histogram bucket, not as a number.**
`latency_hist.h` reports the bucket's upper edge at 4 buckets per octave, so
adjacent-edge differences (768 vs 896 ns; 1.05 vs 1.31 ms) can reflect a
true shift of nanoseconds across a boundary.  Rows 1–2 repeat to the digit
across their three runs; row 3 repeats through p99 and scatters past it
(p99.9 1.31 / 1.31 / 2.10 ms) — a 0.1 % percentile sitting on the shoulder
of the 0.054 % budget-clip population is a poorly conditioned statistic,
and MAX stays pinned to the budget in every run.  Sub-bucket p50 movements
observed across revisions remain unexplained and are treated as noise; the
running record is [`design/RT_READINESS.md`](design/RT_READINESS.md).

A percentile appears here only when the run has the samples to carry it:
`latency_hist.h` prints one only if at least **10 commits fall beyond it**
(`n × (1 − p) ≥ 10`), so a quoted p99.999 means ≥ 1 M warm commits in that
run — every row above quotes one, and an absent percentile is one the harness
refused rather than one omitted here.  The harness reports the exact warm `n`
on its latency line, and `rt_measure.sh` records it per run in
`provenance.txt` with the CPU model and the thread/core split.

Three facts a deployment can act on:

* **Composability is cheap and does not set the tail.**  The median is
  linear in the commit's node count — **p50 ≈ 439 ns + 94.5 ns × nodes**,
  measured to 17 nodes within 2 % — while 17× the nodes moves the worst
  case only 1.6×.
* **Contention is the tail, and the lever is topological.**  Rows 1 and 2
  differ only in whether peers touch the committed subtree: **8× in MAX**
  (14.8 vs 1.84 µs), 2.4× at p99.9, and the uncontended runs put not one
  commit past the slow threshold.  A root-scope `Snapshot` or `Transaction`
  bundles every subtree beneath it — a subtree with no bundling of its own
  still pays for its parent's — so keep other threads, and root-scope
  operations above all, off the deadline-bearing subtree.
* **The contended remainder is the snapshot assembling a consistent view
  under fire** — bundle rebuilds at ~2 µs a pass while peers dirty the
  subtree.  What bounds it in practice: a HIGHEST tag *is* a Reserved
  privilege claim, planted on scope entry *before* the view is taken (with
  a `seq_cst` fence between the two — the guarantee is StoreLoad, which
  the release CAS that plants the tag does not give on ARM64), and no
  lower-priority tagger ever overwrites it (Rule 0c).  Measured effect of
  the shield: slow commits 62 → 15 per 900 s (5.4σ), organic privilege
  grants ~30×, +4–6 % throughput, no tier paying.  The result is an
  *observed* maximum, not a WCET.  The how and the dead ends live in
  [`tests/transaction_priority_mixed_test.cpp`](tests/transaction_priority_mixed_test.cpp)
  and `design/RT_READINESS.md`.

### The configuration

1. **Isolate the deadline-bearing thread** (`isolcpus`), everything else
   together on the housekeeping cores.
2. **`SCHED_FIFO` only on top of (1)** — alone it preempts the very peers it
   then waits behind, a measured priority inversion.
3. **A wait budget sized to the deadline**, kept well above the 300 µs
   reserve.
4. **`kame_pool_prewarm()` from that thread** before the time-critical
   section — the unwarmed first commit measured ~400 µs.
5. **`kame_pool_set_realtime_thread(KAME_RT_STRICT)` on that thread** — a
   commit frees cross-thread whenever a peer allocated on its subtree, and
   an ungated free batches ~1000 deep with one unlucky free paying the whole
   flush (3.5× of the slow-commit population until set).  KAME itself does
   not yet mark the thread; see [`kamepoolalloc`](../kamepoolalloc)'s
   contract.

### The one wait the budget cannot clip

The wait behind a **live privileged peer** is exempt by design — privilege is
the completion guarantee (it never expires above the LOW band), so waiting
the holder out is correctness.  Its bound is the holder's scheduling delay,
which is what configuration (1) is for: unpinned, MAX sticks at 12–13 ms
whatever the budget; pinned, the exemption never shows above the budget.

### HIGHEST, and its precondition

Everything above the first table row runs at NORMAL.  `Priority::HIGHEST`
additionally never parks and is immune to fair-mode, so each of its commits
landing inside a privileged peer's closure re-runs that closure.  Its
ceiling therefore has a precondition: **HIGHEST commit rate × longest peer
closure ≪ 1** — negligible at µs closures, divergent past the meeting point
(22 ms closures against a flat-out churner: 1.1 → 15.5 re-runs per commit).
KAME runs acquisition at NORMAL + OS elevation because its analysis closures
are ms-scale; use HIGHEST only where the precondition is a design property.

### No lock on the negotiation route

A losing transaction parks on `XWaitCell` (`xwaitcell.h`), and on macOS and
Linux the park is **mutex-less** — `__ulock_wait` / `futex(FUTEX_WAIT_PRIVATE)`
on a generation word.  The portable fallback's `std::mutex` has no priority
inheritance, so a high-priority committer could wait behind a preempted
low-priority one, unbounded once a medium thread interposes; removing the
mutex removes the question.  Throughput is measurably identical (the sleep
path is reached in 0.0001–0.05 % of commits).  Force the fallback with
`-DKAME_XWAITCELL_ULOCK=0` / `-DKAME_XWAITCELL_FUTEX=0`; `xwaitcell_test`
covers all three backends.

### Note: retry counts vs time

The model checking proves **starvation-freedom**, not a retry-count bound —
the right way around for a user, since the budget bounds *time* on the ordinary
wait path and
measured attempts sit at 1.002 mean / 5 worst.  A finite bound exists for
each checked configuration; none is established for a deployment, whose
arrival stream never drains.  "Retries are not bounded" means that, not
"retries can diverge": a losing transaction escalates to a privileged stamp
every peer must yield to — when the livelock probe says so, and after 64
retries in any case.  That escalation is the *divergence* argument, not
the common case: it fires a few times per million
commits, because a short CAS race resolves first.  Details in
[tests/VERIFICATION.md](tests/VERIFICATION.md).

## Formal verification

### What is guaranteed, from 9.2 beta on

From the tag `RELEASE_9_2_BETA1` on, this STM guarantees the two properties below,
under the conditions listed after them, for **any number of threads, nodes and
transactions** and for **any acyclic graph that changes while it is used**: a node
may have several parents (hard links), and `insert()` (online too) and `release()`
run together with everything else.

- **Safety.**  No update, insertion or release is lost or done twice: the tree is
  always what the successful commits give when run one at a time, in order.
  Every `Snapshot` shows the tree at one moment.
- **Progress.**  Every transaction ends, with a commit or with an exception that
  its own actions cause.  One that does not change the shape, nor gives up
  by itself, ends with a commit.

Both are theorems in Lean 4, checked by machine, with no bound on any size:
[tests/lean](tests/lean/README.md).  The conditions for both:

1. **The theorems are about models written from `transaction_impl.h`**, not about
   the C++ program.  That the two agree was checked by reading them side by side
   and by running both, not proved.  The models leave out the order of children
   and the destruction of nodes.
2. **The layer below is taken as correct**: `atomic_shared_ptr`, and that all
   threads see changes to shared memory in the same order.  TLC and GenMC check
   it for finite cases (Layer 1 and GenMC, below).
3. The program keeps to the [Limits](#limits).

For progress also:

4. **The oldest transaction gets its way in the long run.**  The negotiation is
   there for this, but the proof takes it for granted.  TLC checks the
   negotiation for finite cases (Layer 2, below).  In 9.2 beta itself, another
   thread that comes in at exactly the wrong moment every time can prevent it; this
   was seen only in a test made for it.  Later versions have a rule against that
   (`KAME_STM_CLAIM_ALL_RETRIES`).  From 492c6f259 on, the rule also covers the nodes that
   only a transaction which `insert()` runs inside another one looks at, and from 74b321e83 on
   such a transaction is always as old as the one around it.
5. **Threads keep running.**  No lock is held during a transaction, but one of
   priority `NORMAL` or `HIGHEST` that has claimed privilege on a node keeps it until
   it ends.  If its thread is stopped for good, others that need that node wait
   for good.  In this respect the STM is weaker than the textbook definition of
   lock-free.
6. **Equal priority: all `NORMAL`, or all `HIGHEST`.**  Where transactions of higher
   priority keep a node busy all the time, those of lower priority make no progress.
   This is intended.  Among those of low priority (`LOWEST`, `UI_DEFERRABLE`,
   `SCRIPTING`), condition 4 need not hold: privilege expires there
   ([Expiry](#collision-negotiation)), that of the oldest one included.  Such a
   transaction can be made to throw if it still retries after 10 s
   (`setStarvationHandler()`).
7. The transaction's own code comes to an end, with all that runs inside it, and takes
   no nested `Snapshot` of the kind the Caution further up warns of.  The models have no
   transactions inside others, but for those that `insert()` runs; that other ones go on
   too was tested, not proved.  Nor have they a nested `Snapshot` of more than one node.
8. **What a try does depends only on what it sees in the tree**: the values, and which
   nodes are below which, in its `Snapshot` and in the nodes that it inserts online.  The
   code may look there first, and then choose what to write, to insert and to release.
   If it also chooses by something else (the time, a random number), safety holds, but
   progress is not proved, as the tries could differ for ever.  `insert()` itself looks
   at more, the numbers that keep cycles out, and may raise some of them in a
   transaction of its own.  That is part of the theorem.
9. **Two kinds of code are left out of the theorem on progress.**  Safety holds for them.
   - Code that catches an exception of `insert()` and goes on with the same try.  That
     `insert()` may have raised some of the numbers before it threw, and where only a link
     that the same try has released leads back, it depends on them whether it throws at
     all.  If the code then inserts something else instead, it can fail for ever, even on
     one thread.  If it goes on in the same way in either case, all random transactions
     have ended, but this is not proved.
   - A try that inserts a node online, releases a child of that node, inserts the same
     child there again online, and then inserts something below that child.  Here too, all
     random transactions have ended, but this is not proved.

There is no bound on the time or the number of retries.

**Versions before 9.2 beta, 9.1 included, do not have these guarantees.**  Work on the
proofs turned up defects in `insert()`, `release()` and `atomic_smart_ptr.h`, some
of which lose an update in rare cases, and one in the negotiation: two transactions
that start in the same microsecond could keep each other from ending.  All are
fixed.  Those in the STM are
[listed](tests/lean/README.md#4-defects-found-on-the-way) with what it takes to
meet them; for `atomic_smart_ptr.h`, see commits ff32ef28c, 849484ff3 and 7878ee39d.
None of those in the STM was seen with a tree in which each node has one parent
and whose shape stays the same.

### Model checking (TLA+), and what each part covers

The STM *protocol* is formally specified and exhaustively model-checked with
TLA+ / TLC for the documented finite thread counts and tree topologies — this
is model checking of the protocol model, not a proof of the C++ implementation
for arbitrary deployment sizes, compiler mappings, or real-time WCET.
The [paper](https://arxiv.org/abs/2608.12024) presents this verification in
full, including the spec-to-C++ fidelity argument; this section is the
repository-level map of the specs themselves.  The Lean proofs came after the
paper, and are not in it.

- **Layer 1 — `atomic_shared_ptr`:** tagged-pointer CAS protocol with local/global reference counting, drain release, and `scoped_atomic_view` ([spec](tests/tlaplus/atomic_shared_ptr.tla)). Safety only — the bare primitive is intentionally *not* livelock-free.
- **Layer 2 — bundle/unbundle + commit:** 2-/3-level subtree bundling with a livelock-free privileged-TID negotiate mechanism, static and dynamic (online insert/release) ([2-level](tests/tlaplus/BundleUnbundle_2level_LLfree.tla), [3-level](tests/tlaplus/BundleUnbundle_3level_LLfree.tla), [dynamic](tests/tlaplus/BundleUnbundle_2level_LLfree_dynamic.tla)). Exhaustively model-checked **safe + livelock-free** without `CONSTRAINT` (the LL-free design makes the state space naturally finite — no artificial bound); the largest single exhaustive run reaches **~641 M distinct states** (3-level all-root, 15 h on the ISSP ohtaka supercomputer), over a billion across the LL-free configurations combined. (Raw state counts are **spec-version-specific** — they shift as the spec evolves, so cross-version comparison isn't meaningful; see [tests/VERIFICATION.md](tests/VERIFICATION.md) §3–§4 for the current-spec figures.) These are exhaustive results for the checked configurations (fixed thread counts and tree shapes), not an unbounded ∀-thread proof. The property is `<>AllDone` over a *draining* workload, so it is starvation-freedom, **not** a bound on retry counts — [Realtime behaviour](#note-retry-counts-vs-time) sets the two side by side.
- **Hard-link topologies:** multi-parent / one-child races that reproduce and fix a production abort via a Phase-4 reachability gate and a Phase-3 skip-Null fix (`tests/tlaplus/BundleUnbundle_hardlink_*.tla`).
- **Any number of threads, any shape:** the [Lean 4 proofs](tests/lean/README.md) of what is guaranteed above.  Beside the two theorems named there, they show that a transaction writes only to its own copies and that `insert()` never makes a cycle, and have the paper's Layer 2 invariants for the same model.

**Slide decks** — start at the **coverage overview** ([EN](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc/slides_overview_en.html) · [JA](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc_ja/slides_overview.html)), a hub linking every layer with a full coverage matrix. Individual decks (each with a Japanese counterpart under `doc_ja/`): [Layer 1](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc/slides_layer1_en.html), [Layer 2 base](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc/slides_layer2_en.html), [Layer 2 LLfree](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc/slides_layer2_LLfree.html), [3-level](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc/slides_layer2_LLfree_3level_en.html), [dynamic](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc/slides_layer2_LLfree_dynamic_en.html), [hard-link](https://northriv.github.io/KAME/kamestm/tests/tlaplus/doc/slides_hardlink_en.html).

C11 translations of each layer are verified with [GenMC](https://github.com/MPI-SWS/genmc) under the RC11 memory model: TLA+-derived tests (`tests/tlaplus/test_*.c`) and C++-derived protocol tests (`tests/cds_atomic_shared_ptr/`).

## Limits

**Threads per process: 65,535.**  Every thread that uses the STM takes a 16-bit
id (`ProcessCounter`), and ids are never given back.  Do not start more threads
than that in one run; reuse them (a pool) if the program would.  Counting on,
the ids start again from 1, and then

* a new thread can produce a transaction serial that an earlier thread with the
  same id had used.  If a payload with that serial is still in the tree, the new
  transaction takes it for its own copy and writes to it in place: the live
  tree and the `Snapshot`s that share the payload change without a commit;
* `isMainThread()` is true in the thread that gets id 1, the main thread's.

Nothing detects this.  It has been seen only in a program written to show it.

**No cycles.**  A node may have several parents, but must not be below itself.
`insert()` throws `std::invalid_argument` if it would be.

Several transactions may be about to make a cycle together, such as one that
inserts B into A, and another that inserts A into B.  `insert()` may return true
in each of them, as none sees what the others have not committed.  But not all
can be committed: `commit()` fails for one of them, and `insert()` throws when
that one tries again.  From `iterate_commit()` and the like the exception comes
out, and that transaction has changed nothing.  Up to 9.2 beta all of them could be
committed, without any error, and a `Snapshot` of the cycle overflowed the stack.
That there is never a cycle is proved for the model, for any number of threads and
nodes ([tests/lean](tests/lean/README.md), `KameNum`).  That the model of `insert()`
does what the C++ does was checked by reading, and with random transactions.

* Usually this costs one comparison.  Each node has a number, at first the time
  when it was made, and a child has a larger one than its parent.  A node that is
  older than its new parent is given a new number, and so are the nodes below it
  as far as needed.  Transactions on them that are under way fail and start
  again, even if there would be no cycle.
* To turn a parent and its child around, release the child in one transaction,
  and insert the other way round in the next.  Both in one may throw: a node
  that the transaction has released may be out of its reach until the commit
  (`NodeNotFoundError`), and if the node to insert is not below the root of the
  transaction, the old link still counts (`std::invalid_argument`).
* The exception may be caught inside the closure.  The transaction then goes on
  without that insertion, and can be committed (from 7c1caa38e on; before, the numbers
  could be out of order after that, and a cycle could pass).  Up to 9.2.1, a later
  `insert()` of the same try could take the failed one for done, and throw where there
  was no cycle.  That such a transaction
  ends is not proved: see condition 9 [above](#what-is-guaranteed-from-92-beta-on).

**A projected `Snapshot` can list a shared child whose value is on another branch.**
With `Snapshot part(parent, whole)`, `part.isUpperOf(child)` can be true even when
the child's payload is stored under another parent outside `part`. In that case,
`part.at(child)` throws `NodeNotFoundError`, and `part[child]` terminates the program
because it is `noexcept`. Use `whole.at(child)` to read the value at the original
snapshot time. A fresh `Snapshot(parent)` may see a later update or removal.
`tr.newTransactionUsingSnapshotFor(supernode)` returns the larger snapshot and uses
the projected snapshot for `tr`, where `tr[child]` can throw `NodeNotFoundError`.

**A committed `Transaction` is finished.**  Do not write through `tr[node]`
after `tr.commit()` returned true: the payload is the live one by then.  Start
another `Transaction`; one made from the `Snapshot` that `iterate_commit()`
returned is fine.

**A `Transaction` ends in the thread that has made it.**  Commit it there, or destroy it
there.  Each thread keeps count of its own ones, for the sake of transactions inside others.
If another thread ends one, those counts stay wrong in both: of priority `NORMAL` or
`HIGHEST`, all later transactions of the first thread may have the start time of that one,
and go before everybody else's.  In Python, mind exceptions: one that leaves
`for tr in Transaction(node):` holds `tr` in its traceback, and may be passed on to another
thread (a `Future` does so).  A `Snapshot` may go to any thread.

**A `Snapshot` made from a `Transaction` that has begun to write is not a fixed one.**
`Snapshot s(tr)` shares the copies that `tr` has made, and `tr` goes on writing to them
in place, so that `s` changes with it.  Make it before the first write, or use the one
that `iterate_commit()` returns.

## Dependencies

- C++17 toolchain — gcc 9+, clang 10+, **and MSVC (cl)**.  The standalone
  tests build and pass on macOS clang, Linux gcc/clang
  (64-bit + 32-bit), Windows MinGW64 + lld, and Windows MSVC (cl 19.51).
  Nothing in the library is POSIX-only; the one platform-gated *test*
  feature is `transaction_priority_mixed_test`'s OS-scheduling arm
  (`#if defined(__linux__)`, and `SKIPPED` rather than silently green
  when the process may not set `SCHED_FIFO`).
  The MSVC build needs no opt-in flag: kamestm already used
  `std::atomic` / `thread_local` and carried `_MSC_VER` branches for
  the few primitives (popcount, fences, rdtsc); commit `60cfc7dc`
  added the last portable shim (`ctz_u64` mirroring `popcount_u64`)
  and rewrote the function-local `constexpr` constants nested lambdas
  use as `static constexpr` so MSVC accepts them inside `if constexpr`
  (C2131 / C3493).
- [`kamepoolalloc`](../kamepoolalloc) — sibling library providing
  `Transactional::allocator<T>` and the lock-free pool used by every
  Snapshot allocation (benchmarkable against the usual field as `kp` in
  [mimalloc-bench](https://github.com/daanx/mimalloc-bench)).  It is **also the single home of the Layer-0 atomic
  primitives** (`atomic.h` / `atomic_mfence.h` / `atomic_smart_ptr.h` —
  `atomic_shared_ptr` / `local_shared_ptr`), which `transaction.h` includes
  HEADER-ONLY (no `libkamepoolalloc` runtime link is needed for them).  The
  STM core includes
  `kamepoolalloc/allocator.h` via the consumer's INCLUDEPATH; falling
  back to `std::allocator` requires defining `USE_STD_ALLOCATOR`
  before including `transaction.h`.  (`kamepoolalloc`'s own MSVC
  build is default-on — opt OUT via `KAME_DISABLE_POOL_MSVC` — so
  unless explicitly disabled, MSVC users get the live pool here too.)

## Build / Use

With CMake, `kamepoolalloc` next to `kamestm` (only its headers are needed):

```cmake
add_subdirectory(kamestm)
target_link_libraries(your_target PRIVATE kamestm::kamestm)
```

Or install both under one prefix, and use
`find_package(kamestm CONFIG REQUIRED)` in place of `add_subdirectory`:

```bash
cmake -S kamepoolalloc -B build-pool && cmake --build build-pool && cmake --install build-pool --prefix <prefix>
cmake -S kamestm -B build-stm -DKAMESTM_BUILD_TESTS=OFF && cmake --build build-stm && cmake --install build-stm --prefix <prefix>
```

Without CMake, add both directories to the include path and compile
`kamestm/threadlocal.cpp`, `kamestm/xthread.cpp` and `kamestm/xtime.cpp` into
your target.  `kamestm.pro` builds the library with qmake.

## Tests

Built by the `tests/` CMake scaffold and run with `ctest`
(`cmake -S tests -B build && cmake --build build && ctest --test-dir build`):
**28 registered tests**, plus four programs that are built but deliberately not
registered, because their numbers depend on the machine and on command-line
arguments: the two `transaction_payload_integrity_*mixed_test` throughput
drivers, `transaction_latency_bench` and `latency_floor`.
Five layers, from primitive to whole-protocol:

**Primitives** — the lock-free building blocks, exercised directly:

| test | covers |
|---|---|
| `atomic_shared_ptr_test` | tagged-pointer `local_shared_ptr` load / store / CAS / swap under contention; `local_weak_ptr::lock()` against the end of the last strong reference, and what is seen after it gave null; a `scoped_atomic_view` moved into a `local_shared_ptr` while another thread takes over its tag |
| `atomic_scoped_ptr_test` | single-owner scoped pointer + `local_weak_ptr` promotion |
| `atomic_queue_test` | lock-free MPMC queue |
| `mutex_test` | the `std::mutex` / `shared_mutex` wrappers |
| `xwaitcell_test` | the timed wait-on-address primitive negotiation parks on — the ordinary timeout, `usec == 0` meaning poll rather than forever, the lost-wakeup window, a real cross-thread wake, and eight sleepers none stranded. Passes on all three backends, so a compile-time backend choice cannot drift unnoticed |
| `fast_vector_test` | union discipline of `fast_vector<T,N>` — the inline array and the heap vector are union'd, so any method reaching for the inactive member is UB |

**STM functional** — concurrent transactions on the node tree:

| test | covers |
|---|---|
| `transaction_test` | simultaneous transactions on tree-structured objects |
| `transaction_dynamic_node_test` | transactions that **insert / remove / swap** node links concurrently |
| `transaction_negotiation_test` | transactions of *different periodicities* — the slow loop never commits unless the fast loop yields to it via the privileged-Tx negotiation (`ScopedNegotiateLinkage::_negotiate()`: the older/starved Tx escalates to a privileged Reserved tag and the fast loop parks) |
| `transaction_journal_test` | the bounded ring of `transaction_journal.h`: whatever does not fit is counted, a full ring refuses a record, the order across a wrap |
| `transaction_lookup_memo_test` | the memo of the last payloads looked up by a `Snapshot` or a `Transaction`: the same payloads as a fresh lookup gives, the clone after a write, and nothing of a node that has been released |

**Payload-integrity stress** — Synchrobench-style mixed-contention throughput
drivers that fill every payload with a per-writer **sentinel** and re-check it
on each read, so any torn / lost / stale commit is caught immediately:

| test | shape |
|---|---|
| `transaction_payload_integrity_test` | single node |
| `transaction_payload_integrity_mixed_test` | mixed read/write contention |
| `transaction_payload_integrity_3level_test` | `Grand → Parent → Child[N]` (one leaf per thread) |
| `transaction_payload_integrity_3level_mixed_test` | 3-level + a tunable fraction of grand-scope (cross-level) commits |

The `3level_mixed` driver takes `seconds threads max_payload cross_ratio` and
reports commits/s; because it is dominated by small per-payload allocations it
also doubles as the STM-workload allocator benchmark (vs `kamepoolalloc`).

**Negotiation, priority and realtime** — who wins a collision, whether the
loser is ever pinned, and how long the winner takes.  The white-box tests
build with `-fno-access-control` because privilege claims are probe-gated, and
equal start times are a matter of chance: neither can be manufactured
deterministically through the public API:

| test | covers |
|---|---|
| `transaction_wait_budget_test` | a `ScopedWaitBudget` commit finishes within budget + slack (the slack covers OS scheduling and post-expiry retries — everything the library deliberately does not model) |
| `transaction_starvation_test` | the starvation bound on revocable (LOW-band) priorities; the production default (10 s, `KAME_STM_LOWPRIO_STARVE_MS`, arming after `KAME_STM_LOWPRIO_STARVE_MIN_RETRIES = 2` retries) is exercised by *not* firing in the uncontended arm |
| `transaction_sleep_in_tx_test` | debug-only detector for `msecsleep()` inside a Transaction (built `-UNDEBUG`, or it would pass having checked nothing) |
| `transaction_priv_strip_test` | white-box: `tag_as_contender`'s Rule 0 — HIGHEST strips a stuck foreign non-HIGHEST privilege stamp |
| `transaction_highest_older_wins_test` | white-box: a `HIGHEST` commit is held by the privileged stamp of an older `HIGHEST`, and completes once it is gone; a plain tag, or the privilege of a lower priority, does not hold it.  A NORMAL commit is held by such a stamp, too |
| `transaction_priv_expiry_test` | white-box: the expiry rules on the negotiation predicates themselves, both agreeing consumers |
| `transaction_priv_pin_test` | the behavioural net over the same fix: **no thread may ever be pinned for a watchdog-class stretch**, keeping a 2026-07-30 field crash (SIGABRT via the negotiation HANG watchdog) as a regression |
| `transaction_once_test` | an update reaches the tree once, and only by a commit: a `Transaction` made from a `Snapshot` copies before it writes, and a listener that runs out of memory does not make `iterate_commit` run the closure of a committed transaction again |
| `transaction_listener_test` | a `FLAG_AVOID_DUP` listener ends with the newest of the events that wait for it, in whatever order the threads talk, and hears of the next one after a registration that ran out of memory |
| `transaction_insert_release_test` | `insert()` and `release()` against a `bundle()` or a commit that another thread runs in the middle of them: no update is lost, and nothing uncommitted shows. Also `release()` beside a hard link, and an `insert()` of a node that is in the list already, or that would make a cycle, which throws `std::invalid_argument`; and Snapshots of a node while its former parent is destroyed. The other thread cuts in at every allocation of the library in turn, by way of the test's own `operator new` (not built on Windows, where the pool's is in the executable already) |
| `transaction_insert_cycle_test` | `insert()` by several transactions that would make a cycle together, on several threads, or nested or side by side on one: one is thrown out, and the others are committed. Also a node that is moved while a leaf is inserted below it, one transaction that inserts and releases several nodes, a value that is written while its node is inserted, one thread alone, whose transaction must not make itself fail for ever, an exception that is caught inside the closure, and threads that do all this at random. The other thread cuts in at every allocation in turn, as above (not built on Windows) |
| `transaction_claim_all_test` | white-box: a transaction ends even if another thread cuts in at every allocation of the library, because after `KAME_STM_CLAIM_ALL_RETRIES` retries it stamps every linkage before it reads it. Also how the retries are counted, and that such a stamp does not displace an older one (not built on Windows, like the test above) |
| `transaction_same_start_test` | white-box: of two transactions that start in the same microsecond, one counts as the older, and takes the tags of the other |
| `transaction_nested_test` | white-box: a transaction inside the closure of another one has the start time and the priority of that, and each clears its own tags; threads that nest the same nodes in opposite orders, or in random ones, all go on, and no update is lost. Also an inner one of another priority that has started in the same microsecond, and a thread at `HIGHEST` whose transaction counts as `NORMAL` |
| `transaction_global_privilege_test` | white-box: with `KAME_PER_LINKAGE_PRIVILEGE=0`, a transaction that has the one privilege slot keeps it until it gives it back: after its commit, or before it waits for an older one |
| `transaction_move_test` | white-box: the tags and the privilege of a transaction are cleared once, by the object that has them, also after a move (Python's `Transaction(node)` is moved) or a copy |
| `transaction_reanchor_test` | white-box: `newTransactionUsingSnapshotFor` must not orphan planted stamps when it re-anchors the snapshot base; and throws `NodeNotFoundError`, which can be caught, if the node has left the supernode |
| `transaction_priority_mixed_test` | the deployment's role mix — HIGHEST acquisition, a budgeted NORMAL downstream, a main-thread UI doing snapshots + structural churn, SCRIPTING — under a stall watchdog (any thread stuck > 5 s = livelock = FAIL). `KAME_MIX_*` add an OS-scheduling arm (`SCHED_FIFO`, pinning from the affinity mask, SCHED_IDLE starvation; Linux, and `SKIPPED` when unprivileged), the cross-subtree `XSecondaryDriver` role, and the record-commit latency distribution with an optional deadline assertion |
| `transaction_nosyscall_highest_test` | the program above once more, for 6 s with `KAME_MIX_NOSYSCALL=1`: on Linux/x86-64 the kernel (seccomp) reports any system call that the acquisition thread makes while at `HIGHEST`; elsewhere that check is skipped |
| `transaction_latency_bench` | the per-commit latency *tail* (not throughput) under four symmetric threads; not registered, because absolute latencies are machine-specific. Pure observation — it times `iterate_commit` from outside |
| `latency_floor` | the same clock and histogram without any STM: what the machine itself adds to the tail; not registered either |

**Formal / memory-model verification** — see *Formal verification* above and
[`tests/VERIFICATION.md`](tests/VERIFICATION.md).  GenMC RC11-model-checks both
the C++ `atomic_smart_ptr` implementation directly
([`tests/cds_atomic_shared_ptr/`](tests/cds_atomic_shared_ptr) — `cds_test_*.c`:
load / CAS / multi-CAS / swap / scoped-weak, plus `_excess` / `_noacquire` edge
variants that caught real refcount bugs) and the TLA+-derived C translations of
each protocol layer ([`tests/tlaplus/`](tests/tlaplus) — `test_*.c`).  The TLA+
specs themselves (`atomic_shared_ptr.tla`, `BundleUnbundle*.tla` incl. 2-/3-level,
lock-free, dynamic, and hard-link variants) are checked with TLC.

## Citing

If this library or its verification artifacts contribute to your work,
please cite the paper:

```bibtex
@misc{kitagawa2026kamestm,
  title         = {Formally Verified Lock-Free Software Transactional Memory
                   for Scientific Measurement},
  author        = {Kitagawa, Kentaro},
  year          = {2026},
  eprint        = {2608.12024},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.other},
  doi           = {10.48550/arXiv.2608.12024},
  url           = {https://arxiv.org/abs/2608.12024}
}
```

## License

**Dual-licensed under your choice of EITHER:**

- **Apache License, Version 2.0** — see [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0).
  Best for embedding into permissive / proprietary projects.
- **GNU GPL, version 2 of the License, or (at your option) any later version**
  — see [LICENSE-GPL-2.0](LICENSE-GPL-2.0).
  Best for linking into GPLv2-only projects such as KAME itself.

Pick whichever license suits your downstream project; see [LICENSE](LICENSE)
for the full dual-grant statement.

Copyright (C) 2008-2026 Kentaro Kitagawa &lt;kitag@issp.u-tokyo.ac.jp&gt;,
The University of Tokyo, ISSP.

Both license grants explicitly require preservation of the copyright
notice and the choice-of-license clause when redistributing this
software, in source or binary form.
