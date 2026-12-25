# A Lean proof of bundle, unbundle, commit, `insert()` and `release()`

`KameDag/` is a model of the STM in Lean 4, written from `kamestm/transaction_impl.h`, and a proof
about it.  The proof has no limit on

- the number of threads, nodes and transactions,
- the shape: a node may have any number of parents (hard links), and `insert()`, `release()` and
  `swap()` change the shape as the program runs,
- what a transaction writes: any function of what it reads.

It covers safety only, and the model, not the C++ program.  TLC, on the specs in
[`../tlaplus/`](../tlaplus), checks finite cases in full, and there also that transactions
finish; this proof has the first without the limits, and not the second.

**It describes KAME from 7cf0a4c6f on.**  Earlier versions have the defects listed in section 4.
Inserting a node twice into the same parent is an exception in the model, and in KAME from 685d53f86 on.

Lean checks the proof.  What it cannot check is

1. whether the rules of the model are what the C++ does, and
2. whether the theorems say what we want to know.

That is for a person to do, and this file is meant to help.  Read `KameDag/Model.lean` (about 720
lines) beside the C++, then `KameDag/Spec.lean` (70 lines), then the statements in
`KameDag/Theorems.lean`.  The other files are the proof; there is no need to read them.

## 1. The model

One access to shared memory is one step.  Between two steps, other threads may take any number.  A
CAS may fail even if nothing has changed.

- The `Linkage` of each node points to a `PacketWrapper`, which either has the node's own packet
  (`hasPriority()`) or says that the packet is in a parent (`bundledBy()`).
- A packet has the payload, the flag `missing`, and a slot for each child: the packet of the child, or
  null.  While `missing` is set, the packets in the slots may be old.
- A node with several parents has its packet in the slot of one of them.  The others have null.
- After `release()`, the packet of the node is in its own wrapper, which still names the old parent.

| Step | What it does | C++ | Model (`step`) |
|---|---|---|---|
| Snapshot | A packet that is not `missing` is the snapshot | `Node::snapshot` | `snapshot` |
| Entry | Use the packet if another thread has completed it; otherwise a CAS to one's own wrapper | `Node::bundle`, before Phase 1 | `enter` |
| Phase 1 | Read the children one by one and collect their packets.  A `missing` child is bundled first.  A child in another parent is taken out of it first | Phase 1, `bundle_subpacket` | `collect`, `disturbed`, `reinserted` |
| Collision | If that other parent is part of the same `bundle()`, the slot becomes null instead | `COLLIDED` | `unbundle` with `collide` |
| Phase 2 | A CAS writes the collected packets, still `missing` | Phase 2 | `collect`, when all are done |
| Phase 3 | For each child that is as it was when collected, a CAS makes its wrapper say that the packet is in the parent.  With a null slot, the wrapper is only replaced with an equal one | Phase 3 | `phase3` with `child` |
| Phase 4 | A CAS clears `missing` if every node of a null slot, at any depth, has its packet elsewhere inside | Phase 4, `allSubReachable` | `phase3`, `Packet.gate` |
| Handing on | An inner `bundle()` with a child that is `missing` or not there may finish still `missing` | `is_bundle_root`, Phase 4 | `phase3` with `leave` |
| Commit | A CAS writes the new packet if the old one is as it was at the snapshot.  `trans(node)` compares the payload alone | `Node::commit` | `commit` |
| Walking up | From a node that is in a parent, up to one that has its own packet | `walkUpChainImpl` | `climb` |
| Checking | On the way back down, check that each wrapper is as it was read, and find the packet | `walkUpChainImpl`, `snapshotForUnbundle` | `check` |
| Taking out | From the top down, a CAS makes each node on the way `missing`, with its own packet; the last CAS is on the node itself | `Node::unbundle` | `unbundle` |
| `insert()`, `swap()` | Change the thread's own copy, and make it and the packets above it `missing` | `Node::insert`, `Node::swap` | `edit` |
| `release()` (1) | Change the thread's own copy, and read the wrapper of the child | `Node::release` | `edit`, `release` |
| `release()` (2) | A commit of the *old* contents in a new packet, so that others who have read the old one fail | the `commit(tr)` in `Node::release` | `commit` with `unload` |
| `release()` (3) | A CAS leaves the last packet in the child's own wrapper | the last CAS of `Node::release` | `unload` |

Two things to look at closely:

- The last CAS of `unbundle()` does not look at the parent.  It is right all the same: if the parent
  was bundled again in between, Phase 3 of that has replaced the child's wrapper, and the CAS fails.
- Between step (3) of `release()` and the last commit, both the child's wrapper and the parent have a
  packet of the child.  The parent's is the latest.  If the last commit fails, nothing was released.

## 2. The theorems

`Spec.lean` says what the transactions do when they run one at a time, with no shared memory and no
threads.  The theorems compare the model with that.  They have no hypotheses.

1. `state_eq_replay`: at any time, every node has exactly one current packet, and its value and its
   children are the result of running the successful commits one at a time, each once, in order.  So no
   update, insertion or release is lost or done twice.
2. `snapshot_eq_replay`: a snapshot shows the values, and which node is where, at one moment after its
   transaction started.
3. `commit_started`: a transaction that was started commits at most once, and none commits without
   having been started.
4. `never_crashed`: no null slot is used as a packet.
5. `can_step`: every thread always has a next step that does not wait for another.  Failing and trying
   again counts as a step, so this is not progress.

**Not said:** that a transaction succeeds some day, how long anything takes, or that the C++ program is
correct.

## 3. Where the model and the C++ differ

The model allows more than the C++ does.  This is harmless, as the theorems then cover more:

- There is no negotiation (priority, waiting).  Waiting only narrows the order of the steps.
- Where the C++ reads shared memory again to choose between going on and starting over, the model
  allows both.  Children are handled in any order.
- The C++ recognizes a collision by `m_bundle_serial`.  In the model a thread may see one whenever the
  child is in another parent.
- Packets are compared by contents, not by pointer.  Where `release()` depends on a packet being a new
  one, the model puts a mark on it (`stamp`).

Taken for granted.  If one of these fails, the theorems do not apply:

- All threads see the changes to shared memory in the same order.  Weak memory is what the
  [GenMC tests](../VERIFICATION.md) are for.
- A wrapper's address is not used again while a thread still holds the wrapper (`atomic_shared_ptr`).
- A transaction writes only to its own copies.  The C++ decides by a serial number whether a payload is a
  copy already; [Limits](../../README.md#limits) says when that goes wrong.
- A transaction that has committed is not run again.

Left out:

- online insertion, `insert(tr, node, true)`, and `eraseSerials`,
- the order of children (`swap()` only sets `missing`), and the destruction of nodes,
- cycles.  The model does not forbid them.  In the C++, `insert()` throws an exception instead of making one,
  which for the model is a transaction that ends without a commit; [Limits](../../README.md#limits) has the
  one case that gets past it.

## 4. Defects found on the way

All of them are fixed.  `transaction_insert_release_test` reproduces each on the version before its fix.

| | When | What happened | Fixed in |
|---|---|---|---|
| A | A transaction writes to a node below its root, and then inserts into that node | The new node is not found from the root (`NodeNotFoundError`) until the next commit there | 8be9434a5 |
| B | Two transactions, from a node and from one above it, release the same child, and one of them has written to it | The write of the one that succeeded is lost, or that of the one that failed stays | 8be9434a5 |
| C | A node is released and put back, and another thread writes to a child of it while the parent is being bundled | The parent shows the old value of that child from then on | 8be9434a5 |
| D | A transaction changes the children of a node and releases that node, and a `bundle()` of the parent reads it before the commit | Something not committed is seen by others | 8be9434a5 |
| E | An online insertion into a node without children, followed by a write to the new node, while another thread writes to it | The commit succeeds, and the write is lost | b9628d700 |
| F | A transaction from above releases a child `C` whose sibling `E` is also a child of `C` | `E` is not found from the parent, and a snapshot from above never ends | 7cf0a4c6f |

A to D and F are in the model as fixed.  **E is not**: online insertion is left out, so that fix rests on
the test alone.  All six need an `insert()` or a `release()`; a tree whose shape stays the same never had them.

One limitation is no defect, but good to know.  Suppose `C` is a child of `P1` and `P2`, and its packet is
in `P1`.  After `P1->release(tr, C)`, `tr[*C]` throws `NodeNotFoundError` in the same transaction, although
`C` is still a child of `P2`.  The values after the commit are right.

## 5. Guarding against mistakes in the model

**A second model.**  `tla/BUDag.tla` has the same rules in TLA+, written separately.  `compare.sh` counts
every reachable state of 21 small configurations with TLC and with Lean's own `step`.  The number of states
and the depth agree in all of them (up to 78,993 states), with no violation.  This says that the two models
are the same, not that they are the same as the C++.

**Broken rules.**  32 variants of the model were made, each with one rule broken.

- For 27, the proof fails and the search finds a violation.  Going back to A, B, C, D or F, and leaving out
  the check of Phase 4, are among them.
- For 3, the proof still holds and the search finds nothing: the entry CAS not checking the wrapper, `release()`
  not checking at the start that the child is in the parent, and an inner `bundle()` allowed to finish
  `missing` always.
- For 2, the proof fails but the search finds nothing: not using the packet left with a node that was inserted
  again, and going on in Phase 3 although the child of a null slot has changed.  Whether these are harmless, or
  need a larger case to show, is not known.

The search checks only that values and children change as the commits say, and that no null slot is used.
Theorem 2 rests on the proof alone.

**A second checker.**  `nanoda`, a checker for Lean proofs written separately from Lean, accepts the proof with
the same three axioms.

## 6. Running it

Lean 4.37.1 is enough; no libraries are used.  In this directory:

```bash
lake build
```

This checks the proof and prints the axioms each theorem uses.  `propext`, `Classical.choice` and
`Quot.sound` are the standard ones of Lean.  `sorryAx` would mean a hole.

```bash
./compare.sh
```

This compares the search with TLC.  It needs Java, and uses `../tlaplus/tla2tools.jar`.  To count one
configuration, run for example `.lake/build/bin/exploreDag -,0,0,12 t1 t2`; the top of `ExploreDag.lean`
explains the arguments.  `-v` before them prints the steps to the first violation, if there is one.
