# A Lean proof of bundle, unbundle, commit, `insert()` and `release()`

`KameDag/` is a model of the STM in Lean 4, written from `kamestm/transaction_impl.h`, and a proof
about it.  The proof has no limit on

- the number of threads, nodes and transactions,
- the shape: a node may have any number of parents (hard links), and `insert()` (online too),
  `release()` and `swap()` change the shape as the program runs,
- what a transaction writes: any function of what it reads.

It covers safety only, and the model, not the C++ program.  TLC, on the specs in
[`../tlaplus/`](../tlaplus), checks finite cases in full, and there also that transactions
finish; this proof has the first without the limits, and not the second.

**It describes KAME from 28262837b on.**  Earlier versions have the defects listed in section 4.
Inserting a node twice into the same parent is an exception in the model, and in KAME from 685d53f86 on.

Lean checks the proof.  What it cannot check is

1. whether the rules of the model are what the C++ does, and
2. whether the theorems say what we want to know.

That is for a person to do, and this file is meant to help.  Read `KameDag/Model.lean` (about 830
lines) beside the C++, then `KameDag/Spec.lean` (70 lines), then the statements in
`KameDag/Theorems.lean` and, for the invariants of the paper, `KameDag/Paper.lean`.  The other files are
the proof; there is no need to read them.

## 1. The model

One access to shared memory is one step.  Between two steps, other threads may take any number.  A
CAS may fail even if nothing has changed.

- The `Linkage` of each node points to a `PacketWrapper`, which either has the node's own packet
  (`hasPriority()`) or says that the packet is in a parent (`bundledBy()`).
- A packet has the payload, the flag `missing`, and a slot for each child: the packet of the child, or
  null.  While `missing` is set, the packets in the slots may be old.
- A node with several parents has its packet in the slot of one of them.  The others have null.
- After `release()`, the packet of the node is in its own wrapper, which still names the old parent.  In the
  middle of an online insertion it is there too, and the wrapper names the parent to be.

| Step | What it does | C++ | Model (`step`) |
|---|---|---|---|
| Snapshot | A packet that is not `missing` is the snapshot | `Node::snapshot` | `snapshot` |
| Entry | Use the packet if another thread has completed it; otherwise a CAS to one's own wrapper | `Node::bundle`, before Phase 1 | `enter` |
| Phase 1 | Read the children one by one and collect their packets.  A `missing` child is bundled first.  A child in another parent is taken out of it first | Phase 1, `bundle_subpacket` | `collect`, `disturbed` |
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
| `release()` of a node inserted online by the same transaction | If its wrapper is as the insertion left it, the node is only taken off the list.  If the transaction has changed the node: an exception.  If another thread has taken it: failure | `inserted_online` in `Node::release` | `release`, `Content.left` |
| Online insertion (1) | Add a null slot to the thread's own copy, and commit the *old* contents in a new packet | the first `renewRoot` in `Node::insert` | `edit`, `commit` with `online` |
| Online insertion (2) | Collect the latest packet of the child: take it out of another parent, bundle it if it is `missing` | `bundle_subpacket(0, …)` | `gather`, `climb`, `enter` |
| Online insertion (3) | Commit the old contents in a new packet once more | the second `renewRoot` | `commit` with `attach` |
| Online insertion (4) | A CAS makes the child's wrapper name the parent, with the packet collected left in it.  The slot gets the same packet, and the transaction goes on reading and writing | the last CAS of `Node::insert` | `attach`, `write` |
| Online insertion, not collected | The slot stays null, as with an ordinary `insert()`, if the child is in the transaction already or was released by it | `is_in_transaction` in `Node::insert` | `gather`, `Tx.placed` |

Three things to look at closely:

- The last CAS of `unbundle()` does not look at the parent.  It is right all the same: if the parent
  was bundled again in between, Phase 3 of that has replaced the child's wrapper, and the CAS fails.
- Between step (3) of `release()` and the last commit, both the child's wrapper and the parent have a
  packet of the child.  The parent's is the latest.  If the last commit fails, nothing was released.
- Between step (4) of an online insertion and the last commit, the child's wrapper names a parent that does not
  list the child.  Whoever takes the child out of there must give the parent a new packet all the same.  Otherwise
  the last commit would not notice (H and M in section 4).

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

`Paper.lean` states the invariants of Layer 2 in the [paper](https://arxiv.org/abs/2608.12024) for this model:

| In the paper | Here | |
|---|---|---|
| `SnapshotConsistency` | `snapshotConsistency` | Also stronger: every packet inside a complete one is the current packet of its node (`inside_latest`) |
| `NoPriorityLoss`, `BundleChainValid` | `bundleChainValid` | |
| `BundleRefConsistency` | `bundleRefConsistency` | |
| `BundledByCorrect` | `bundledByCorrect` | `bundledBy()` names a parent, a former one, or one that the node was to be inserted into online |
| `GrandAlwaysPriority` | `grandAlwaysPriority` | For a node that has never been a child, nor was to be inserted online |
| `TerminalPayloadCheck`, `QuiescentCheck` | `payloadCheck` | At any time, not only at the end |
| `MissingPropagation` (`NoMissingHole`) | `missingPropagation` | **With one parent each only.**  `missing_inside` is the form for several |
| `HardlinkExclusive` | `hardlinkExclusive`, `hardlinkExclusive_inside` | **Among packets that are not `missing` only** |

The last two do not hold word for word when nodes have several parents, neither in the model nor in the C++.  Both
cases are harmless.  With R → A → C and R → C, the packet of A inside a complete one of R may be `missing`: what it
lacks is elsewhere in R.  And a parent that is `missing` may still have an old packet, which is not used.

**Not said:** that a transaction succeeds some day, how long anything takes, or that the C++ program is
correct.

## 3. Where the model and the C++ differ

The model allows more than the C++ does.  This is harmless, as the theorems then cover more:

- There is no negotiation (priority, waiting).  Waiting only narrows the order of the steps.
- Where the C++ reads shared memory again to choose between going on and starting over, the model
  allows both.  Children are handled in any order.
- The C++ recognizes a collision by `m_bundle_serial`.  In the model a thread may see one whenever the
  child is in another parent.
- Packets are compared by contents, not by pointer.  Where `release()` or an online insertion depends on
  a packet being a new one, the model puts a mark on it (`stamp`).

Taken for granted.  If one of these fails, the theorems do not apply:

- All threads see the changes to shared memory in the same order.  Weak memory is what the
  [GenMC tests](../VERIFICATION.md) are for.
- A wrapper's address is not used again while a thread still holds the wrapper (`atomic_shared_ptr`).
- A transaction writes only to its own copies.  The C++ decides by a serial number whether a payload is a
  copy already; [Limits](../../README.md#limits) says when that goes wrong.
- A transaction that has committed is not run again.

Left out:

- `eraseSerials`,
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

| G | Another thread has already inserted the same node into the same parent, and it has been bundled | `insert(tr, node, true)` never returns | 28262837b |
| H | Two transactions insert one node online into two parents, and write to it | Both commits succeed, and the first write is lost | 28262837b |
| I | A node is inserted online, written to, and released in the same transaction, which is then abandoned | Something not committed is seen by others | 28262837b |
| J | A transaction gives `C` a new child, releases `C`, inserts it into the same parent online, and is abandoned | The packet of the new child is nowhere: an assertion fails | 28262837b |
| K | One transaction inserts one node online into two parents, and writes to it after each | One of the two writes is lost.  One thread is enough | 28262837b |
| L | A node is inserted online, its child is written to and released, and another thread has released that child too.  The transaction is abandoned | Something not committed stays | 28262837b |
| M | A transaction inserts a node online and writes to it, and another thread takes a snapshot of that node, or writes to it, at the moment of the commit | The commit succeeds, and the write is lost | 28262837b |

The model has all of them fixed.  All need an `insert()` or a `release()`; a tree whose shape stays the same never
had them.  G to M need more: a node inserted online that is in use elsewhere already, or one that is released in the
same transaction.  KAME itself inserts nodes online that it has just created, and none of the seven was seen there.

One more defect was found by random trees, not by the proof, which says nothing about a snapshot ending:

| | When | What happened | Fixed in |
|---|---|---|---|
| N | Some trees where nodes with several parents are below each other, such as 0-2, 3-4, 0-4, 1-4, 0-3, 2-4 in this order.  One thread and ordinary `insert()` are enough | A snapshot of node 0 never ends | 544e55526 |

What is left of it: under ThreadSanitizer, with 3 to 6 threads on 12 to 16 nodes with most of the possible links, 2 of
144 runs stood still for more than 3 seconds.  None of the runs without it did.

Some limitations are no defects, but good to know:

- Suppose `C` is a child of `P1` and `P2`, and its packet is in `P1`.  After `P1->release(tr, C)`, `tr[*C]` throws
  `NodeNotFoundError` in the same transaction, although `C` is still a child of `P2`.  The values after the commit
  are right.
- A node that a transaction has released cannot be accessed in it even if inserted again online, until the commit.
- A node that a transaction has inserted online and changed, or one below it, can be released only after the commit
  (`std::invalid_argument`).

## 5. Guarding against mistakes in the model

**A second model.**  `tla/BUDag.tla` has the same rules in TLA+, written separately.  `compare.sh` counts
every reachable state of 38 small configurations with TLC and with Lean's own `step`.  The number of states
and the depth agree in all of them (up to 78,951 states), with no violation.  This says that the two models
are the same, not that they are the same as the C++.

**Broken rules.**  49 variants of the model were made, each with one rule broken.

- For 39, the proof fails and the search finds a violation.  Going back to one of A to F, H, I, L or M, and leaving
  out the check of Phase 4, are among them.
- For 3, the proof still holds and the search finds nothing: the entry CAS not checking the wrapper, `release()`
  not checking at the start that the child is in the parent, and an inner `bundle()` allowed to finish
  `missing` always.
- For 7, the proof fails but the search finds nothing.  Whether these are harmless, or need a larger case to show,
  is not known.
  - Not using the packet left with a node that was inserted again.
  - Going on in Phase 3 although the child of a null slot has changed.
  - Leaving out the first commit in the middle of an online insertion.
  - Going on with a null slot when another thread has inserted the same node already.
  - Using the packet left with a node to insert although it is `missing`.
  - Collecting a node that the transaction itself has released, to insert it again.
  - Collecting a node that the transaction itself has inserted online and released, to insert it again.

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
