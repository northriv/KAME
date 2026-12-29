# A Lean proof of bundle, unbundle, commit, `insert()` and `release()`

Four models of the STM in Lean 4, written from `kamestm/transaction_impl.h`, with proofs about them:

- `KameDag/`: no update is lost, and every snapshot is consistent (safety),
- `KameLive/`: every transaction ends, with a commit or an exception (liveness),
- `KameOwn/`: a transaction writes only to its own copies,
- `KameNum/`: `insert()` never makes a cycle, whatever is inserted at the same time.

The proofs have no limit on

- the number of threads, nodes and transactions,
- the shape: a node may have any number of parents (hard links), and `insert()` (online too),
  `release()` and `swap()` change the shape as the program runs,
- what a transaction writes: any function of what it reads.

They are about the models, not the C++ program.  TLC, on the specs in [`../tlaplus/`](../tlaplus), checks
finite cases in full.  Those specs include the negotiation; here one rule about it is taken for granted
instead (theorem 12).

**They describe KAME from 253903f72 on; the first release with it is 9.2 beta (`RELEASE_9_2_BETA1`).**
[What is guaranteed](../../README.md#what-is-guaranteed-from-92-beta-on) sums up what follows from them, and under
which conditions.  Earlier versions have the defects listed in section 4.
Inserting a node twice into the same parent is an exception in the model, and in KAME from 685d53f86 on.
Versions up to 88d6ce369 differ from the model in one place, which is described at the end of section 1.
`KameNum` describes KAME from 7c1caa38e on.

Lean checks the proofs.  What it cannot check is

1. whether the rules of the models are what the C++ does, and
2. whether the theorems say what we want to know.

That is for a person to do, and this file is meant to help.

| | Beside the C++ | Then | The rest is the proof |
|---|---|---|---|
| Safety | `KameDag/Model.lean` (890 lines) | `KameDag/Spec.lean` (80 lines), the statements in `KameDag/Theorems.lean`, and in `KameDag/Paper.lean` for the invariants of the paper | 5,000 lines |
| Liveness | `hit`, `isMine`, `choose`, `collided` and `tick` in `KameLive/Model.lean` (110 lines) | the words for the theorems in the same file (200 lines), and the statements in `KameLive/Theorems.lean` | 11,300 lines; [`KameLive/PROOF.md`](KameLive/PROOF.md) has the outline |
| Own copies | `Act` in `KameOwn/Model.lean` (85 lines) | the statements in `KameOwn/Theorems.lean`, and the last one in `KameDag/Own.lean` | 1,700 lines |
| No cycle | `payload`, `raise`, the code of a transaction (`Own` to `startCode`), `Saw` and `Inside` in `KameNum/Model.lean` (130 lines); for 80 and 81, all of `KameNum/Nested.lean` (145 lines) | `AllCoded` in the first file, and the statements in `KameNum/Theorems.lean` | 1,200 lines |

There is no need to read the proofs.

## 1. The model for safety

One access to shared memory is one step.  Between two steps, other threads may take any number.  A
CAS may fail even if nothing has changed.

- The `Linkage` of each node points to a `PacketWrapper`, which either has the node's own packet
  (`hasPriority()`) or says that the packet is in a parent (`bundledBy()`).
- A packet has the payload, the flag `missing`, and a slot for each child: the packet of the child, or
  null.  While `missing` is set, the packets in the slots may be old.  The number of the node (`m_number`) is
  taken as a part of the payload here; `KameNum` tells the two apart.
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
| Commit | A CAS writes the new packet if the old one is as it was at the snapshot.  `trans(node)` compares the payload alone, and takes the rest from the packet of now | `Node::commit` | `commit`, `Part` |
| Walking up | From a node that is in a parent, up to one that has its own packet | `walkUpChainImpl` | `climb` |
| Checking | On the way back down, check that each wrapper is as it was read, and find the packet | `walkUpChainImpl`, `snapshotForUnbundle` | `check` |
| Taking out | From the top down, a CAS makes each node on the way `missing`, with its own packet; the last CAS is on the node itself | `Node::unbundle` | `unbundle` |
| `insert()`, `swap()` | Change the thread's own copy, and make it and the packets above it `missing` | `Node::insert`, `Node::swap` | `edit` |
| `release()` (1) | Change the thread's own copy, and read the wrapper of the child | `Node::release` | `edit`, `release` |
| `release()` (2) | A commit of the *old* contents in a new packet, so that others who have read the old one fail | the `commit(tr)` in `Node::release` | `commit` with `unload` |
| `release()` (3) | A CAS leaves the last packet in the child's own wrapper | the last CAS of `Node::release` | `unload` |
| `release()` of a node inserted online by the same transaction | If its wrapper is as the insertion left it, the node is only taken off the list.  If not, a commit of the *old* contents in a new packet: if it succeeds, the transaction itself has changed the node, and there is an exception; if another thread has taken the node, it fails | `inserted_online`, `m_inserted_online`, `renewRoot` in `Node::release` | `release`, `Tx.placed`, `Content.left`, `commit` with `raise` |
| Online insertion (1) | Add a null slot to the thread's own copy, and commit the *old* contents in a new packet | the first `renewRoot` in `Node::insert` | `edit`, `commit` with `online` |
| Online insertion (2) | Collect the latest packet of the child: take it out of another parent, bundle it if it is `missing` | `bundle_subpacket(0, …)` | `gather`, `climb`, `enter` |
| Online insertion (3) | Commit the old contents in a new packet once more | the second `renewRoot` | `commit` with `attach` |
| Online insertion (4) | A CAS makes the child's wrapper name the parent, with the packet collected left in it.  The slot gets the same packet, and the transaction goes on reading and writing | the last CAS of `Node::insert` | `attach`, `write` |
| Online insertion, not collected | The slot stays null, as with an ordinary `insert()`, if the child is in the transaction already or was released by it.  There is no commit in the middle then | `is_in_transaction` in `Node::insert` | `commit` with `collide`, `gather`, `Tx.placed` |

Three things to look at closely:

- The last CAS of `unbundle()` does not look at the parent.  It is right all the same: if the parent
  was bundled again in between, Phase 3 of that has replaced the child's wrapper, and the CAS fails.
- Between step (3) of `release()` and the last commit, both the child's wrapper and the parent have a
  packet of the child.  The parent's is the latest.  If the last commit fails, nothing was released.
- Between step (4) of an online insertion and the last commit, the child's wrapper names a parent that does not
  list the child.  Whoever takes the child out of there must give the parent a new packet all the same.
  Otherwise the last commit would not notice (H and M in section 4).

**When `release()` ends at once with an exception.**  To release a child `C` from a parent `P` that lists it is an
exception, without a commit in the middle, if all of these hold (the case `release` of `edit`; the C++ checks the same):

- the slot of `P` has the packet of `C` now,
- in the `Snapshot` of this attempt, the slot of `P` did not have it, and
- this attempt has not inserted `C` into `P` online.

So it is if the packet of `C` has come in with a node above it that was inserted online: `B` is inserted online into the
root `R`, and a child that `B` already had is released from `B` (`P` is `B`).  To be below a node inserted online is not
enough.  If `C` has been a child of `R` as well all along, its packet is in the slot of `R`, and that of `P` is null.  If `P`
has been a child of `R` as well all along, the packet of `C` was in the slot of `P` in the `Snapshot`.  In both cases the
release succeeds, unless another thread gets in the way.

In versions up to 88d6ce369, the C++ read the wrapper of `C` before it threw this exception.  That read can fail if another
thread takes a reference at the same moment, and then `release()` returned `false`, which leads to a retry.  The exception
only came later; no wrong value was seen.  From 76471ca08 on, the C++ throws before the read.

## 2. The theorems

### Safety (`KameDag`)

`Spec.lean` says what the transactions do when they run one at a time, with no shared memory and no
threads.  The theorems compare the model with that.  They have no hypotheses.  Between its insertions and releases,
a transaction can read the payloads and lists in its own packets, write any function of them, and end with an exception if
it does not like what it reads (`Act.write`).

1. `state_eq_replay`: at any time, every node has exactly one current packet, and its value and its
   children are the result of running the successful commits one at a time, each once, in order.  So no
   update, insertion or release is lost or done twice.
2. `snapshot_eq_replay`: a snapshot shows the values, and which node is where, at one moment after its
   transaction started.
3. `commit_started`: a transaction that was started commits at most once, and none commits without
   having been started.
4. `never_crashed`: no null slot is used as a packet.
5. `can_step`: every thread always has a next step that does not wait for another.  Failing and trying
   again counts as a step, so this is not progress; `KameLive` is about that.

77. `code_ran`: whatever a transaction that commits has read in its own packets on the way, and chosen by, is right at the
    commit, with its own changes up to there.  That includes the nodes that it has inserted online, which its `Snapshot`
    does not show.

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

The last two do not hold word for word when nodes have several parents, neither in the model nor in the C++.
Both cases are harmless.  With R → A → C and R → C, the packet of A inside a complete one of R may be `missing`:
what it lacks is elsewhere in R.  And a parent that is `missing` may still have an old packet, which is not
used.

### Every transaction ends (`KameLive`)

`KameDag` allows whatever can be done at each step, which includes trying again for ever.  Here `choose` is the
step that the C++ takes.  The other threads still do anything that `KameDag` allows.

Theorems 6 to 9 and 13 are about a thread `t` that is left alone.  The others may have stopped anywhere, also in
the middle of `bundle()`, `unbundle()` or a commit.

6. `snapshot_ends`: a thread that begins an attempt gets its `Snapshot` after a finite number of steps.
7. `commit_ends`: if the transaction does not change the shape, it goes on to a successful commit.  `can_commit`
   says so in terms of `KameDag` alone.
8. `snapshot_ends_mid`: like 6, from anywhere on the way to the `Snapshot`.
9. `any_ends_mid`: an attempt of any transaction ends, from anywhere: with a commit, with the commit lost, or
   with an exception.

Theorems 10 to 12 are about other threads that go on for ever.

10. `snapshot_or_fought`: if `t` never gets its `Snapshot`, there is a node that `t` looks at again and again,
    and that other threads write to again and again.
11. `ends_or_fought`: the same if a transaction of `t`, of any kind, never ends.
12. `all_end`: **in the long run, all transactions end**, with a commit or an exception, and those that do not
    change the shape always with a commit (`plain_commits`).  This takes one rule of the negotiation for granted
    (`Yields`): if all transactions older than that of `t` have ended and that of `t` does not, the others some
    day stop writing to the nodes that `t` looks at again and again.  How often they go first until then does
    not matter.
13. `again_ends`: any transaction that a thread alone repeats ends after a finite number of steps, with a commit
    or an exception, whatever `release()`s and online insertions it has.  It does not lose for ever.

Theorems 74 and 75 are 11 and 12 for code that looks at its `Snapshot` first, and then chooses what to write, to insert
and to release (`Code.looks`).  In 11 to 13 only the values written may depend on what is read.

74. `looks_or_fought`: if no transaction that `t` runs with this code ever ends, there is a node that `t` looks at again
    and again, and that other threads write to again and again.
75. `all_codes_end`: in the long run, all of them end, with a commit or an exception, and with a commit if the
    transaction does not change the shape.  The rule taken for granted is that of 12.

The code has to do the same whenever its Snapshots show the same.  Once the others do not write any more to the nodes
that `t` looks at, all its Snapshots do show the same, so that it makes the same choice from there on.

An exception means that the transaction cannot go on with the rest of its changes, given what this attempt has read: a
path that leads nowhere, inserting a node twice into one parent, releasing a node that it has inserted online and
changed, and so on.  In the last case the C++ throws after a commit in the middle has succeeded; if that commit is lost,
it is not an exception.  After another thread has changed something, the same transaction may succeed: releasing a node
that is not a child is an exception, but not once somebody has inserted it.

A step that loses to another thread, and so leads back to the beginning of the attempt, is not an end.  `Lost` lists
those steps.  The end (`Over`) is a commit that succeeded, or any other step that leads to `idle`.  Two theorems in
`KameLive/Local.lean` are about this list:

- `idle_why`: a step that leads to `idle` is a commit, or a loss, which writes nothing to shared memory, or an exception
  as above.  A loss is never one of the other two.
- `lost_iff`: a step that leads to `idle` is a loss if and only if, whatever the rest of the changes were, it would write
  nothing, lead to `idle`, and have the event `.silent`, i.e. neither take the `Snapshot` nor be the last commit.  The
  event matters: a step that takes the `Snapshot` can end with an exception at once, as when the transaction releases a
  node that is not a child.  That step writes nothing either, but it is not a loss.

`idle_why` alone does not show that the list is right: it can still hold if some exceptions are listed as losses.  The
condition in `lost_iff` does not mention `Lost`, so the list follows from the definition of the steps alone, and there is no
need to hold it beside the C++.  Both speak only of steps that the model has.  Whether the model has all that the C++ does
is for a person to check.

The definition was corrected twice on 2026-12-28.  The first did not look at which step was taken, and counted some
losses as ends in transactions with `release()` or online insertion.  For those, 11 and 12 said less than is written
here.  The second listed the exceptions, and missed two cases, both after a step that leaves out collecting the child of
an online insertion (`.collide`).  That took nothing from the theorems.  As far as can be told from the code, no run of
the C++ gets to these two.

Hypotheses: the shape has no cycle (theorem 71); the C++ lists every child; and a CAS does not fail if the wrapper is the
expected one.  In 11 to 13, the transaction does not try to insert online its own root or a node above it
(`Sound`); the C++ throws an exception for that, which the model does not have.  It also makes the same insertions,
releases and writes at every try.  In 74 and 75, neither of these is needed as it stands: what a try does is a function
of the values and lists that its `Snapshot` shows, and `Sound` is only needed once there is the `Snapshot`.  In 10 to 12,
74 and 75, `t` moves again and again, and the order of the children stays the same.  6 and 7 also need that the next serial is not in use
yet; for the others this is proved.

### A transaction writes only to its own copies (`KameOwn`)

In the other two models a packet is a value, and a write makes a new one.  The C++ writes in place to what the
same transaction has copied before, and tells such a copy only by its `m_serial`.  In this model the objects
(`Packet`, `PacketList`, `Payload`) have addresses.

14. `seen_fixed`: what can be reached from shared memory, or from the snapshot of another thread, never changes.
15. `others_fixed`: nor do the unfinished packets of other transactions.
16. `serial_private`: what can be reached from the `m_packet` of a transaction and has its serial is not visible
    to anybody else.
17. `written_once`: an object written to in place is at one place only in `m_packet`, so that one write does not
    change two places.
18. `KameDag.gathered_free` (`KameDag/Own.lean`): nothing in the child collected for an online insertion was
    written by the transaction itself.

The rule for online insertion (`fill`) has the condition that nothing in the child has the serial of the
transaction.  That is theorem 18, with `α` read as a value together with the serials on it.  A person has to
check that the two fit together.

These are all the places where the C++ writes in place:

| C++ | What is written to | `Act` |
|---|---|---|
| `reverseLookupWithHint`, `forwardLookup` | The packets on the path; copied first if the list has another serial | `touch`, `missing`, `down` |
| `reverseLookup` | The packet found; copied first if the payload has another serial | `copy`, `same` |
| `Transaction::operator[]` | The payload; copied first if it has another serial | `clone`, `write` |
| `insert()`, `release()`, `swap()` | The list, which is always copied first | `edit` |
| `release()` | `missing` of the root | `root` |
| `insert()`, online | The slot for the child collected | `fill` |
| `commit()` of a `SingleTransaction` | The packet, which gets the present list | `adopt` |
| `bundle()`, `unbundle()`, commits in the middle | Only what they have just made, whatever the serial | `make` |

### No cycle (`KameNum`)

Each packet has a number (`m_number`), and that of a child is larger than that of its parent.  `insert()` compares the
two, and raises the number of the child first if needed (`raiseNumber()`).  In terms of `KameDag`, the number is a part
of the payload, and to raise it is to write to the node.  Theorem 1 therefore holds for the numbers as well.

69. `number_grows`: the number of a node never decreases.
70. `child_larger`: at any time, the number in the current packet of a child is larger than that in the current packet
    of its parent.
71. `no_cycle`: so there is no cycle at any time.  This is the hypothesis "the shape has no cycle" of theorems 6 to 13, 74, 75, 80 and 81.
72. `single_careful`: a value written by a `SingleTransaction` leaves the numbers as they are now.
73. `insert_right`: if nothing is changed by others meanwhile, `raiseNumber()` meets the new parent, and `insert()` throws
    for this reason, if and only if there would be a cycle.  (`insert()` throws for another reason if the node is on the
    list of the parent already.)  If the number of the child is the larger one already, the parent is not below it, and
    there is no need to look.  `raiseNumber()` ends, and leaves the numbers in order.
76. `raises_end`: a transaction raises the numbers of the nodes that it looks at a finite number of times, however often
    it fails and tries again, if nobody else changes them any more.
78. `coded_careful`: if the transactions of a run are made of what `insert()`, `release()`, `swap()`, writing, and
    `raiseNumber()` do (`AllCoded`), each commit treats the numbers with care (`AllCareful`).  This includes an `insert()`
    that throws, and whose exception the program catches to go on.
79. `never_cycle`: **nodes are made without children, and from there on nobody ever makes a cycle.**

Hypotheses of 69 to 71: at the start, the numbers are in order, as they are while no node has a child; and `AllCareful`.
79 needs neither.  What is left is `AllCoded`, which says what the code is, and that is for the reader to compare with the
C++.  It is not empty: `KameDag` alone knows nothing of numbers, and there a new node can be given an older child without
raising it, and this commits in three steps.  `insert()` does not do that.  These are the places to compare:

| C++ | Model |
|---|---|
| `Node::raiseNumber`, how it goes down | `raise` |
| `raiseNumber` in the packets of the transaction.  For a node that is not in there, it calls itself in a transaction inside; `raise` then has the number after that (`live`) | `raiseCode` |
| `Node::insert`, up to the new entry in the list | `insertCode`, and `Call.ops` of `insert`.  The C++ compares the two numbers first; `raise` does that as well |
| the transaction inside `raiseNumber` | `insideCode`, and `Call.ops` of `raise` |
| an `insert()` that throws while `raiseNumber` goes down, if the program catches this and goes on: the numbers raised up to there stay | `Call.ops` of `tried` |
| `packetSeenBy`, for a node that is not in the packets of the transaction: its number at some moment, or that in the packet that `release()` has left for it | `Saw` |
| writing a payload, `release()`, `swap()`: the numbers stay | `setCode`, `startCode`, `Call.ops` |
| the commit of a `SingleTransaction`, if only the list or the number has changed | `payload`, `Part` |

A number that `insert()` has read outside its tree may be an old one by the time of the commit.  This does no harm, as
it can only have grown (69).  What it has read in its own packets is right at the commit (77).

Theorem 76 is there because `insert()` can make its own transaction fail.  A node that is not in the tree of the
transaction is raised at once, by a transaction inside this one, and what is below that node may be in the tree as well.
The next try then starts from the higher numbers.  This would go on for ever if the node raised led back to the one
whose number it was raised from: by the lists of now, which others still see, and what this try has inserted up to there,
the pair that it is about to insert included, even if it has released a link between.  `insert()` throws an exception in
that case (`leadsBackTo()`), and this is a hypothesis of 76 (`Inside`).  Before 7a8713dd3 it did not, before 070ead3f6 it left
out the pair that it was about to insert, and before ed8d93f2e it did not look if the try had released nothing: AB, AC and AD in
section 4, found while this and theorem 80 were proved.  What the try inserts later
does not count.  With `R` → `Q`, `R` → `Y` and `X` → `Y`, a transaction may insert `X` into `Q`, release it, and insert `Q` into
`Y`: the first call raises `X`, which does not lead to `Q` yet, and the second try commits.

#### The transactions inside `insert()`

In the model, a transaction inside that of `t` is one of another thread.  For theorem 74 it is one of the others, so that
74 says nothing about a transaction that is disturbed by those inside it.  This is what 80 and 81 are for.  `Fam` is `t`
together with the threads for the transactions inside.

80. `nested_or_fought`: theorem 74 with the transactions that `insert()` runs inside.  If no transaction that `t` runs with
    its code ever ends, there is a node that `t` or a transaction inside it looks at again and again, and that threads
    outside write to again and again.
81. `all_nested_end`: theorem 75 with these.  **In the long run, all of them end**, with a commit or an exception, and with
    a commit if the transaction does not change the shape.  The rule taken for granted is that of 12 and 75, for `t` together
    with the transactions inside it.

This is why it ends.  Once the threads outside do not write any more to the nodes that `t` and the transactions inside it
look at, only the latter change anything, and they change nothing but numbers.  Which nodes a try inserts where depends on
payloads and lists alone, and is the same every time from there on.  By 76 the numbers soon stay as they are.  After that no
transaction inside commits any more, as `raiseNumber()` starts one only if the number is too small, and theorem 74 applies.

The hypotheses are in `Nests` (`KameNum/Nested.lean`), and this is the place to compare with the C++:

| C++ | `KameNum/Nested.lean` |
|---|---|
| the closure given to `iterate_commit()`: a function of what the `Snapshot` shows, and of what the try sees later, outside or in nodes that it has inserted online | `Closure`, `does` |
| which nodes are inserted where does not depend on the numbers.  No program can read `m_number`, but see below | `Blind` |
| what a `Snapshot` shows, and what the packet of a node inserted online shows | `Reads` |
| the recursion of `raiseNumber()`: which node is raised from which, and by how much | `Way` |
| `raiseNumber()` for a node that is not in the packets: `packetSeenBy()`, `leadsBackTo()`, `iterate_commit()` | `Raises` |
| the outer transaction stands still while one inside runs | `within`, `still` |
| each transaction inside ends, by 74, and a try has a finite number of them | `commits`, `finite` |

What the transactions inside do is only said for a try in which no thread outside interferes (`Undisturbed`), as it is for
`t` in 74 (`Calm`).

Not covered:

- transactions, or a `Snapshot` of more than one node, that the program itself runs inside its closure.  Those can be anything.
- a try that inserts a node online, releases a child of that, inserts the same child there again online, and then inserts
  something below that child.  `Reads` does not say what the packet of the child shows in this case.  Safety includes it.
- code that catches an exception of `insert()` and goes on with the same try.  Safety includes it (78 and 79), 80 and 81 do not:
  - `Raises` has no place for a transaction inside that commits in the course of an `insert()` that then throws, nor for one that
    commits after a `tried`, that is, for a later `insert()` of the same try.  Both happen.
  - It need not be `Blind`.  If the parent is below the node only by a link that this try has released, `insert()` throws if the
    number of the node has to be raised, and does not otherwise.
  - If such code then inserts something else instead, it can go on for ever.  An example on 8 nodes, on one thread: each try
    raises the numbers that make the next one take the other way.  It did not end in 100,000 tries, and does in one if it
    takes the same way each time.
  - If it goes on in the same way in either case, no example is known that does not end, and there is no proof either.

**Not proved here:** that the rule holds for the transactions inside as well.  In the C++, one takes over the start
time of `t` (priority `NORMAL` or `HIGHEST`; before 74b321e83 only once `t` had tagged a node, which can fail where an older
transaction has).  But it clears its own tags when it ends.  Before 492c6f259 no tag stayed on a node that only the transactions inside looked at, so that others
could go on writing there; no example is known where `t` did not end for that.  From 492c6f259 on, `t` itself looks at all these
nodes before it starts a transaction inside (`livePacket()`), and after 64 retries it tags each of them first, with priority.
`transaction_claim_all_test` tests it.  Two transactions that raise the numbers of each other in turn come to an
end in the same way, the older one first; `transaction_insert_cycle_test` tests it.

**Not said by any of the four:** how long anything takes, or that the C++ program is correct.

## 3. Where the models and the C++ differ

`KameDag` allows more than the C++ does.  This is harmless, as the theorems on safety then cover more:

- There is no negotiation (priority, waiting).  Waiting only narrows the order of the steps.
- Where the C++ reads shared memory again to choose between going on and starting over, the model
  allows both.  Children are handled in any order.
- The C++ recognizes a collision by `m_bundle_serial`.  In the model a thread may see one whenever the
  child is in another parent.
- Packets are compared by contents, not by pointer.  Where `release()` or an online insertion depends on a
  packet being a new one, the model puts a mark on it (`stamp`).  One case is left where the C++ throws an
  exception and the model goes on: releasing a node inserted online whose contents were changed and changed
  back.

Taken for granted.  If one of these fails, the theorems do not apply:

- All threads see the changes to shared memory in the same order.  Weak memory is what the
  [GenMC tests](../VERIFICATION.md) are for.
- A wrapper's address is not used again while a thread still holds the wrapper (`atomic_shared_ptr`).
- No two attempts have the same serial.  [Limits](../../README.md#limits) says when that goes wrong.
- A transaction that has committed is not run again, nor written to.
- A `Transaction` that has begun to write is not copied into a `Snapshot` by value.  The two would share the
  copies that it goes on writing to ([Limits](../../README.md#limits)).  Nothing in KAME does so.
- For theorem 12, the rule `Yields`.  It is meant for transactions that are all of priority `NORMAL`, or all `HIGHEST`; the
  privileged tags of lower priorities expire.  It was not proved for the C++, but tried with KAME c18e9dd35:
  - With the tag of an old transaction on a node, and 2 or 4 threads that keep starting new ones, there was at
    most one write to that node later than 0.02 s after the tag, in 80 runs of 0.1 s.  A tag could be lost in a
    race; it was in 1 of 80 other runs, where it was set only once.  A transaction sets it again whenever it
    tries again.  After 9.2 beta, it is placed by a CAS, and not lost in this way.
  - With 1 or 3 threads that keep committing to a node in the middle, a thread took 30 million snapshots of the
    node below in 10 s.  The slowest took 25 ms.
  - **An exception, up to 9.2 beta:** if the node in the middle is replaced every time just before the snapshot
    checks it again, the snapshot did not end in the 10 s of the trial.  `walkUpChainImpl` did not tag a node
    that it found changed on the way.  This needed another thread that comes in at exactly that moment every
    time, and was not seen without arranging it.  In later versions a transaction that has retried 64 times tags every node before
    it looks at it (`KAME_STM_CLAIM_ALL_RETRIES`), and the snapshot ends (`transaction_claim_all_test`).

Left out:

- the order of children (`swap()` only sets `missing`), and the destruction of nodes,
- the exception of `insert()` where there would be a cycle.  `KameDag` allows cycles, and `KameNum` shows that the C++
  does not make them.  For the models, a transaction with this exception is one that ends without a commit.  So is
  each transaction that raises a number and fails, or is run inside another one,
- transactions inside the code of others: in the model a thread runs one at a time.  `transaction_nested_test` tests them,
- progress of a transaction that chooses what to do by anything but the values and lists that its `Snapshot` shows, such
  as the time, a random number, or what it reads from a node that it has just inserted online.  In the model the list of
  insertions, releases and writes (`Tx.tree`) is fixed when the transaction starts.  After an attempt that lost, any other
  transaction may start, so each attempt can be taken for one that does what it chose; before the `Snapshot` its steps are
  the same whatever it is.  The theorems on safety cover all such transactions in this way, whatever they choose by.
  Theorems 74 and 75 say it in Lean (`History.Runs`), for those that choose by the `Snapshot`.

## 4. Defects found on the way

All of them are fixed.  `transaction_insert_release_test` reproduces each up to S and X on the version
before its fix, and `transaction_insert_cycle_test` Z and AA to AE.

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
| S | B inserts `a` online, and its `bundle()` renews the wrapper of a child `c` of `a`.  Another transaction, which has written to `c`, has done the commit in the middle of `release()` of `c`, but not yet the CAS after it.  B releases `c` at that moment | Something not committed is seen by others | 253903f72 |

The models have all of them fixed.  All need an `insert()` or a `release()`; a tree whose shape stays the same
never had them.  G to M and S need more: a node inserted online that is in use elsewhere already, or one that is
released in the same transaction.  KAME itself inserts nodes online that it has just created, and none of the
eight was seen there.  S is in 28262837b and later versions only: it came with the fix of G to M.

Three more are about snapshots and commits that never succeed.  No value is wrong.  Random trees showed N, and the work on
`KameLive` O and R:

| | When | What happened | Fixed in |
|---|---|---|---|
| N | Some trees where nodes with several parents are below each other, such as 0-2, 3-4, 0-4, 1-4, 0-3, 2-4 in this order.  One thread and ordinary `insert()` are enough | A snapshot of node 0 never ends | 544e55526 |
| O | A thread is in the middle of a snapshot from above a node `c` with three parents.  Another thread releases `c` from one of them, inserts that parent somewhere else, takes a snapshot there, and releases it again | The snapshot never ends, even if the other thread does nothing more | c18e9dd35 |
| R | A transaction inserts a node online, releases another, and inserts a parent of the first online, such as 2 into 0, 3 from 0, 1 into 0 with 1-2 and 0-3 | Its commit fails however often it is tried.  One thread is enough.  In 28262837b and later versions only | 253903f72 |

KAME does not do what R needs either.

One is in the negotiation, which the models leave out: it broke the rule that theorem 12 takes for granted.  Random
trees showed it.  `transaction_same_start_test` reproduces it.

| | When | What happened | Fixed in |
|---|---|---|---|
| W | Two transactions start in the same microsecond, and both need nodes with several parents | Neither counts as the older.  Each keeps the tags of some of the nodes, and both go round in `bundle()`, for seconds or longer.  No value is wrong | f0b3dce97 |

Before the fix, 6 of 576 runs under ThreadSanitizer, with 3 to 6 threads on 12 to 16 nodes with most of the possible
links, stood still for more than 20 seconds; after it, none of 1152.  Without ThreadSanitizer, some operations took 2
to 4 seconds before, and none more than 0.05 seconds after.  With one parent for each node, W was not seen, even with a
clock that made such starts common.

And seven are in the check for cycles.  X, Z and AA were found by reading.  `KameNum` was made after that; in its terms, AA is
a commit that is not a `Part` (`old_commit`).  AB, AC and AD were found by comparing the hypotheses of theorems 76 and 80 with the C++, and AE when a remark about
code that catches the exception of `insert()` was followed up.
One thread is enough for all but AA:

| | When | What happened | Fixed in |
|---|---|---|---|
| X | A transaction from `R` inserts `A` into `M`, and then `V` into `A`, where `M` is a child of both `R` and `V`, and `V` has the packet of `M` | `insert()` throws only in the next attempt, as this one cannot commit.  A third `insert()` in the same attempt can overflow the stack | 3309af66b |
| Z | A transaction inserts `C` into `B`, releases `B` from `A`, and inserts `B` into `C` | No exception.  If it commits, there is a cycle, and a `Snapshot` of it overflows the stack | 65c8632df |
| AA | A `SingleTransaction` writes to a node, and before its commit `insert()` raises the number of that node | The commit puts the old number back.  From there on, insertions that make a cycle can pass.  In 65c8632df only | bd8fbe3ba |
| AB | `insert()` finds a node with too small a number, and a node below it is in the tree of the transaction as well.  Either it goes on to nodes whose numbers are large enough, or the node leads back, by a link that this attempt has released, to the one whose number it is raised from | The transaction makes itself fail at every try, and never ends.  From 65c8632df on | 7a8713dd3 |
| AC | The same, but the way back to that node ends with the very pair that `insert()` is about to make.  With `R` → `A`, `B`, `C` and `D` → `A`: insert `D` into `C`, `B` into `A`, release `B` from `A`, and insert `C` into `B` | The same.  From 7a8713dd3 on; before, AB | 070ead3f6 |
| AD | A transaction makes a cycle by two insertions, and releases nothing.  The first one raises a node outside, below which there is a node of its own tree.  With `R` → `A`, `B`, `C` → `A` and `D` → `B`, and the nodes made in the order `C`, `D`, `A`, `B`, `R`: insert `D` into `A`, and `C` into `B` | The second `insert()` should throw.  It does not, as it looks only below nodes whose numbers are small enough, and those in its own packets are not up to date.  The transaction makes itself fail at every try, and never ends.  From 65c8632df on | ed8d93f2e |
| AE | `insert()` throws half way down in `raiseNumber()`, and the program catches this and commits.  With `R` → `P`, `A`, `W` and `W` → `P`: release `P` from `W`, insert `W` into `A`, release `W` from `R`, and insert `A` into `P` | The numbers of the upper nodes have been raised, and those below not: `A` has a larger one than its child `W`.  Inserting `A` into `W` is not seen to make a cycle then, and a `Snapshot` of it overflows the stack.  Seen in 070ead3f6 and later | 7c1caa38e |

Up to 31a76da26, two transactions that inserted two nodes into each other at the same time could both be committed.
This was known, and written down as a limit.  The numbers were brought in against it (65c8632df).

And one is in a constructor that the models leave out.  `transaction_reanchor_test` reproduces it; one thread is enough:

| | When | What happened | Fixed in |
|---|---|---|---|
| Y | `Snapshot(node, shot)`, or `newTransactionUsingSnapshotFor(supernode)`, after `node` has been released from the part of the tree that the snapshot shows | The constructor was `noexcept`, so that `NodeNotFoundError` could not be caught, and the program ended | d19d776cc |

What is left from W: under ThreadSanitizer, an operation on such trees still takes seconds now and then, 5.5 seconds at
most so far.  All of them ended.

Some limitations are no defects, but good to know:

- Suppose `C` is a child of `P1` and `P2`, and its packet is in `P1`.  After `P1->release(tr, C)`, `tr[*C]`
  throws `NodeNotFoundError` in the same transaction, although `C` is still a child of `P2`.  The values after
  the commit are right.
- A node that a transaction has released cannot be accessed in it even if inserted again online, until the
  commit.
- A node that a transaction has inserted online and changed can be released only after the commit
  (`std::invalid_argument`).  That `insert()` has raised its number counts as a change.  So can a child whose packet
  has come in with a node above it that was inserted online, changed or not (the exact condition is at the end of
  section 1).
- `Snapshot(node, shot)`, the part of a larger snapshot, may lack a child that has another parent outside that part
  ([Limits](../../README.md#limits)).  The theorems are about snapshots taken from a node itself.

## 5. Guarding against mistakes in the models

**A second model.**  `tla/BUDag.tla` has the same rules in TLA+, written separately.  `compare.sh` counts
every reachable state of 38 small configurations with TLC and with Lean's own `step`.  The number of states
and the depth agree in all of them (up to 83,101 states), with no violation.  This says that the two models
are the same, not that they are the same as the C++.

The commit before the exception in `release()` (section 1) was added to both models on 2026-12-26.  Before, they ended
with the exception at once.  Six more configurations where it happens agree too (up to 14,102 states).

Until 2026-12-28 the search in Lean told numbers of 256 and more apart only by their last 8 bits, and could take two
states for one.  The numbers in the 38 configurations are far smaller; counted again after the fix, all agree.  The
proofs do not use the search.

**Broken rules.**  49 variants of `KameDag` were made, each with one rule broken.  (This was before two rules
were added: that Phase 3 only checks a null slot if the child has its tag already, and that an online insertion
of a node that is in the transaction makes no commit in the middle.)

- For 39, the proof fails and the search finds a violation.  Going back to one of A to F, H, I, L or M, and
  leaving out the check of Phase 4, are among them.
- For 3, the proof still holds and the search finds nothing: the entry CAS not checking the wrapper, `release()`
  not checking at the start that the child is in the parent, and an inner `bundle()` allowed to finish
  `missing` always.
- For 7, the proof fails but the search finds nothing.  Whether these are harmless, or need a larger case to
  show, is not known.
  - Not using the packet left with a node that was inserted again.
  - Going on in Phase 3 although the child of a null slot has changed.
  - Leaving out the first commit in the middle of an online insertion.
  - Going on with a null slot when another thread has inserted the same node already.
  - Using the packet left with a node to insert although it is `missing`.
  - Collecting a node that the transaction itself has released, to insert it again.
  - Collecting a node that the transaction itself has inserted online and released, to insert it again.

The search checks only that values and children change as the commits say, and that no null slot is used.
Theorem 2 rests on the proof alone.

**Liveness.**  The programs for this are not in this repository.

- One thread did 18,000 random sequences of operations in the model and in the C++, with `release()` and online
  insertions.  The number of times around the loops of `bundle()`, the number of attempts, how each ended and
  the values read were the same in 17,963.  The other 37 are the case of section 3 where the C++ throws an
  exception and the model goes on.  Both end.  The model with the commit before the exception in `release()` gives the
  same results.  On 2026-12-28 the model was corrected not to change the serial of a node in a step that writes nothing
  (`ser_written`).  Before and after that, it gives the same results for another 18,000 sequences.
- The other threads were stopped anywhere, and one went on alone, about 470,000 times.  It always ended, after
  at most 4 attempts.  For 41 larger ones there is no result, as the model takes too long to compute.
- 22 variants, each with one definition or rule changed: the proof fails for all of them.  So it does for four in which
  a hypothesis of 74 is left out or weakened.

**Own copies.**  Random steps of `Act`, about 530,000 runs, violate none of 14 to 17.  With one rule changed,
such as writing without looking at the serial or using a serial twice, 12 of 13 variants do.  The one that does
not only keeps a packet that is not used any more.

**Numbers.**  In 35,907 random graphs with 2 to 10 nodes, one `insert()` of the C++ and `raise` gave the same: the same
numbers for all nodes, or the exception, or no need to look.  In 14,635 of them it was the exception.  In ten variants
of the model, each with one rule changed, such as raising a child to the number of its parent and not to one more, or
writing the number of the snapshot (AA), the proof fails.  So it does in four where a hypothesis of 76 is left out.  With
7a8713dd3, another 32,319 graphs gave the same in the model and in the C++.

With 070ead3f6, random transactions of up to four insertions and releases on 3 to 7 nodes were run, and each `insert()` of those that
committed was compared with `insertCode`: what the transaction had in its packets before, the numbers outside, and its own
numbers afterwards.  All 63,121 agree.  In 3,477 of them numbers of its own were raised, and in 2,836 a node outside was below
one inside.

What the hypotheses of 76 and 79 are for was checked in Lean.  Two nodes, one of them raised and then inserted, make a run
that satisfies 79.  Without `Saw`, a run of six steps commits a cycle.  For 76, the example above (`R`, `Q`, `X`, `Y`)
satisfies `Inside` with the lists at that call, and does not with those at the end of the try.  Without the last condition
of `Inside`, or if what was inserted and released is forgotten (`hw`), numbers can rise for ever.

One thread ran 10.4 million random transactions of 2 to 9 insertions and releases on 6 nodes with 070ead3f6.  All ended within
60 tries.  In 7a8713dd3, 142 of 8 million did not (AC), and in the version before that, 314 of 1.6 million (AB).
None of these tried to make a cycle on purpose.  Of 1.8 million that did so now and then, 4 did not end with 070ead3f6 (AD).
With ed8d93f2e all of them ended, and the results were the same otherwise.

Another 1.2 million went on after an exception of `insert()`, half of the time with another insertion instead.  With ed8d93f2e,
8 of those committed left a child with a smaller number than its parent (AE), and with 7c1caa38e none.  All ended.

Of 9.6 million that always went on in the same way after an exception, with 7c1caa38e, on one thread and 6 nodes, 2.1 million
were committed after one.  All ended, and all left the numbers in order.

Of 1.9 million that began with the other case left out of 80 and 81 (a node inserted online, a child of it released and inserted
there again online, and something inserted below that child), on one thread and 6 nodes, 170,000 were committed, the others
threw, and all ended.

For 80, the hypotheses were held beside the C++ by checks put into `raiseNumber()`: which node is raised from which and by how
much, that a transaction inside changes something if and only if the number was too small, and that everything below its root
is in its own tree.  In 3.3 million transactions inside, on one thread and on two, none of them failed.  In Lean, a run of nine
steps, in which one inside commits, satisfies all of `Nests`.

**A second checker.**  `nanoda`, a checker for Lean proofs written separately from Lean, accepts the proofs with
the same three axioms.  It was not run again after 2026-12-28: `KameNum`, and the changes of `commit` (`Part`) and of
`Act.write` in `KameDag` that came with it, are checked by Lean alone.

## 6. Running it

Lean 4.37.1 is enough; no libraries are used.  In this directory:

```bash
lake build
```

This checks the proofs, in a few minutes, and prints the axioms each theorem uses.  `propext`,
`Classical.choice` and `Quot.sound` are the standard ones of Lean.  `sorryAx` would mean a hole.

```bash
./compare.sh
```

This compares the search for `KameDag` with TLC.  It needs Java, and uses `../tlaplus/tla2tools.jar`.  To count
one configuration, run for example `.lake/build/bin/exploreDag -,0,0,12 t1 t2`; the top of `ExploreDag.lean`
explains the arguments.  `-v` before them prints the steps to the first violation, if there is one.
