# Outline of the liveness proof

What a person has to check is in `Model.lean` and `Theorems.lean`.  This is for whoever has to change the proof.

## Part 1: a thread alone ends (theorems 6 and 7)

**Theorem.**  Wherever the other threads have stopped, if the shape has no cycle, a `Snapshot` that one thread begins
and goes on with alone is there after a finite number of steps.  This is about one begun after the others stopped; the
next part is about the rest.

Notation (`L` is one thread with shared memory):

* `par a`: the parent that the wrapper of `a` names; `none` if `a` has its own packet
* `Kept a`, a *gap*: `par a = some p`, but the current packet of `p` does not have that of `a` (a `release()` left it
  with `a`).  κ is the number of gaps
* `Home a`: going up from `a` leads, without a gap, to a node that has its own packet and the tag of the present
  attempt
* μ: the sum over all nodes of 0 for `Home`, 1 for a node with its own packet, and 2 for the others
* `rk`: a number that always decreases from parent to child (there is no cycle)

What always holds within an attempt, except just before `enter`:

* T2: if a tagged `a` is in a parent, it is `Home`
* It is `COLLIDED` if and only if the child to collect is `Home`, and this is known before anything is taken out

What holds from the beginning of `bundle(x)` to just before Phase 4, or to where it gives up:

1. No node becomes a gap, and none stops being `Home`.  μ does not increase.  If κ decreases, so does μ
2. If a child is taken out of another parent (`moved`), μ decreases
3. It gives up only if κ has decreased
4. If κ and `moved` stay the same, the only wrappers that changed are that of `x` and those of tagged nodes that are
   in a parent.  Their parent is the one before, or has a rank up to that of `x`
5. If κ stays the same,
   * the wrapper of a node with its own packet that is `Home` and has a larger `rk` than `x` does not change, nor does
     `par` of the nodes below it
   * the nodes that became `Home`, and `x`, are *closed*: all their children are `Home`
   * a tagged node with its own packet was one before, or is `x`

What decreases, in lexicographic order: μ at the beginning of the pass, `rk x`, the position, the number of children
not yet collected, and the present μ.  The position: from the second pass on, that of the child that Phase 3 finds
changed moves forward with every pass.  Only children that the Phase 3 before has attached are entered again, and
those come before the one that had changed.

The whole `Snapshot`: an attempt ends, and if it fails, κ has decreased.  At Phase 4 of the root, all nodes that are
`Home` are closed, and only the root is tagged and has its own packet.  So every node of a null slot is somewhere in
the packet of the root.

| File | |
|---|---|
| `Home`, `Step` | κ and μ, and the single steps of the C++ |
| `Climb`, `Detach`, `Cut`, `Walk` | Going up through the parents, and taking out from the top down |
| `Frame`, `Collect` | What holds during a pass, and collecting one child |
| `Finish`, `Pass`, `Act` | The whole of Phases 1 to 4, and one pass after another |
| `Root`, `Commit` | The outermost `bundle()`, one attempt after another, and the commit |

## From the middle (theorems 8 and 9)

**Theorem.**  Wherever a thread is in its attempt, if the others stop, it gets its `Snapshot` after a finite number of
steps.  This is false before c18e9dd35 (O in section 4 of [`README.md`](../README.md)).

In a `bundle()` begun before the others stopped, neither T2 nor what is said above about `Home` and κ holds: another
thread may have replaced what is above a node tagged by this one.  So only μ is used, and everything is said under the
condition that μ is still the value K of the beginning of the pass.  For a pass begun before the others stopped, K is
μ + 1.  Then the condition is false, and nothing is assumed.  Once μ has decreased, nothing needs to be said.

* From just after its entry, `bundle(x)` gets to just before Phase 4, or μ decreases and it gives up (`acts_all`, by
  induction on `rk x`)
* A `bundle()` that remembers a wrapper that is not there any more goes through its children and gets to where it
  gives up (by induction on the number of children not done)
* Going up, checking and taking out end, because the length or the depth decreases
* These are put together beginning with the outer `bundle()` (`Up`, `Col`).  If the outermost one gives up, a new
  attempt begins, and part 1 applies

What holds whatever the other threads have done (`Loc`): all serials are below `fresh`; there are as many
`num_detached_org` as `bundle()`s in progress; if the wrapper remembered for a child says that it is in this node, its
packet is complete.

| File | |
|---|---|
| `Same` | What does not change while μ does not |
| `Gather`, `Loop` | Collecting one child, Phases 1 to 3, and one pass after another |
| `Local` | What every step preserves inside one thread |
| `Resume` | From each place in the middle to the `Snapshot`, or to the beginning of a new attempt |
| `Mid` | The states after several threads have moved.  From every place, the attempt ends |

## Transactions that change the shape (theorems 9 and 13)

**Theorem.**  A transaction with `release()`s and online insertions, too, ends after a finite number of steps if one
thread alone repeats it: with a commit or with an exception.  This is false before 253903f72 (R in section 4 of
`README.md`).

That one attempt ends (theorem 9) is an induction on the number of changes left.  The difficult part is that it does
not lose for ever.  Even a thread alone can lose: if the child to insert online is linked below the root through a
gap, taking it out of there replaces the wrapper of the thread's own root.

* As long as the root is as it was, every commit in the middle succeeds, and so do the CAS of `release()` and the one
  that attaches a child (`Work`)
* If the root was replaced, there is one gap without a tag less (`Online`).  This attempt loses
* An attempt that loses leaves the children that it has inserted as gaps, so κ need not decrease.  Therefore a gap `b`
  has the weight 2^i, where `i` is the index of the change that inserts `b` first (`Weight`)
  * Only children inserted so far are left as gaps.  The sum of their weights is 2^0 + … + 2^(j-1) < 2^j
  * The gap that went was a child not inserted yet, so its weight is at least 2^j
  * So the sum of the weights decreases whenever it loses (`Whole`)
* By induction on this sum, it loses only a finite number of times (`Again`)

Inserting a node above the root would make a cycle, and the C++ throws an exception.  The model does not have this
exception, so it is assumed that the transaction does not try (`Sound`).

| File | |
|---|---|
| `Online` | Collecting the child: the root is as it was, or there is one gap without a tag less |
| `Weight` | The weight of the gaps, and what holds during an attempt |
| `Work` | The changes one by one: a commit, an exception, or a loss with less weight |
| `Again` | The repetition.  `Comes` means "happens some day" |

## Part 2: the other threads go on (theorems 10 to 12, 74 and 75)

**Theorem.**  If `t` moves again and again, but never gets its `Snapshot`, or its transaction never ends, there is a
node that `t` looks at again and again, and that other threads write to again and again.

In other words, if the others some day stop writing to the nodes that `t` keeps looking at, `t` ends.  They may write
to the other nodes for ever.  Up to here, nothing about the negotiation is used.

The proof, by contradiction:

1. Suppose that there is no such node.  There are finitely many nodes, so from some step T0 on, each is one that `t`
   does not look at any more, or one that the others do not write to any more.  The former are left out.
2. From the step T1 on, when `t` has looked at each of the latter once more, the nodes that `t` looks at are always
   `Calm`.  So `t` takes only the steps of `loop`.
3. Beside this, let `t` move alone from the state at T1.  By part 1, and by the part about the shape, this ends after
   a finite number of steps.
4. The two runs are always the same in the nodes that `t` looks at (`Sim`).  They differ only in the contents of the
   nodes left out, and in how the new wrappers and serials are numbered.
   * A step has the same result under other numbers (`Rename`).  The stamps that commits in the middle put on packets
     are renamed, too (`Stamp`)
   * Nodes that are not in `Uses` do not matter for a step (`Near`)
5. So `t` ends in the real run, too, which is a contradiction.

| File | |
|---|---|
| `Stamp` | What is done with packets is the same when their stamps are renamed |
| `Rename` | A step is the same when the wrappers and serials are renamed |
| `Near` | Nodes not looked at do not matter for a step |
| `Follow` | How the real run and that of the thread alone match |
| `Crowd` | T0 and T1, theorems 10 and 11 |
| `Plain` | A transaction that does not change the shape has no exceptions |
| `Look` | Code that looks at its `Snapshot` to choose what it does: theorems 74 and 75 |
| `Family` | The same for several threads together, which may take any step: for theorem 80 in `KameNum` |

**All of them end (theorem 12).**  Given the long-run rule `Yields`, this is theorem 11 and induction from the oldest
on.  Who goes first for a short time is a matter of optimization, and is neither in the model nor in the hypotheses.

**Code that chooses (theorems 74 and 75).**  Suppose again that there is no such node, and that no transaction of `t`
ends.  After T1:

1. `t` is `idle` again and again.  Otherwise it stays inside one transaction, and theorem 11 applies to that one.
2. From an `idle` moment on, let `t` move alone beside the real run, as above, but with whatever transaction it starts in
   the real run.  Alone, it commits nothing, so by theorem 2 each of its Snapshots shows the world of that moment.  Those
   of the real run show the same: they differ only in how wrappers and serials are numbered.
3. So the code does the same at every try.  This is one transaction repeated, and theorem 11 applies.

**With the transactions inside (theorems 80 and 81, `KameNum/Settle.lean`).**  Suppose that there is no such node for `t` and the
transactions inside it (the family), and that no transaction of `t` ends.

1. From some step on, the threads outside do not write any more to the nodes that the family looks at.  Beside the real
   run, let only the family move (`Family`).  Whatever it reads is the world of this second run at some moment of the
   same try.
2. If `t` stays inside one try for ever, the transactions inside come to an end, and theorem 74 applies.
3. Otherwise the world of the second run changes by nothing but the commits of the transactions inside.  They leave
   payloads and lists as they are, so that each try inserts the same nodes in the same places.
4. A number that a transaction inside raises to is at most that of a node above, read in the same try, and a constant
   more.  With `leadsBackTo()`, this is what theorem 76 needs, so that the numbers stay as they are from some step on.
5. A commit of a transaction inside makes a number larger.  So there are none after that, and the code does the
   same at every try.  Theorem 74 applies.

That the negotiation of the C++ keeps to `Yields` was not proved, but tried (section 3 of `README.md`).
