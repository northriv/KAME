------------------------------- MODULE BUDag -------------------------------
(***************************************************************************)
(* Bundle, unbundle and commit on nodes that may have several parents      *)
(* (hard links), while nodes are inserted, released and moved, after       *)
(* kamestm/transaction_impl.h as of KAME 28262837b.  FIX marks what was    *)
(* wrong in an earlier version.  One step is one shared access, every CAS  *)
(* may fail, no negotiation.  Written to be compared with                  *)
(* ../KameDag/Model.lean: TLC and Lean's own search must reach the same    *)
(* number of states.                                                       *)
(*                                                                         *)
(* Par[x] is the set of parents of node x at the start, with nothing       *)
(* bundled yet.  Prog[t] is the sequence of transactions of thread t:      *)
(*   <<"t", x, ops>>  add 1 to every node seen from x, then do ops         *)
(*   <<"m", x, ops>>  write nothing, then do ops                           *)
(*   <<"s", x, ops>>  trans(x): add 1 to x alone                           *)
(* An op is <<"i"|"o"|"r", path, c>> (insert c, insert it online, release  *)
(* it) or <<"w", path>> (swap) at the node the path leads to from x, or    *)
(* <<"p", S>>: add 1 to the nodes in S.                                    *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, TLC

CONSTANTS N, Par, Threads, Prog

VARIABLES link, pc, local, at, nid
vars == <<link, pc, local, at, nid>>

Nodes == 0 .. N - 1

(* ---- packets: value, missing, stamp (0: none), and one entry a child ---- *)
Null == [null |-> TRUE]
None == [none |-> TRUE]
Kids(q) == DOMAIN q.sub
Has(q, c) == c \in Kids(q) /\ q.sub[c] # Null
Mark(q, b) == [q EXCEPT !.m = b, !.s = 0]
Slot(q, c, r) == [q EXCEPT !.s = 0, !.sub = (c :> r) @@ @]
RECURSIVE In(_, _)                                         \* the nodes with a packet in x's packet q
In(q, x) == {x} \cup UNION {In(q.sub[c], c) : c \in {d \in Kids(q) : q.sub[d] # Null}}
RECURSIVE Holes(_)                                         \* the children without one, at any depth
Holes(q) == {c \in Kids(q) : q.sub[c] = Null}
            \cup UNION {Holes(q.sub[c]) : c \in {d \in Kids(q) : q.sub[d] # Null}}
Stale(q) == Mark(q, Kids(q) # {})                          \* FIX: a new packet even without children

RECURSIVE Follow(_, _)                                     \* the packet at the end of a path
Follow(q, path) == IF path = <<>> THEN q
                   ELSE IF Has(q, Head(path)) THEN Follow(q.sub[Head(path)], Tail(path)) ELSE None
RECURSIVE Replace(_, _, _)                                 \* FIX: every copy on the way is missing
Replace(q, path, r) == IF path = <<>> THEN r
    ELSE Mark(Slot(q, Head(path), Replace(q.sub[Head(path)], Tail(path), r)), TRUE)
RECURSIVE Renew(_, _, _)                                   \* FIX: not the root's packet alone
Renew(q, path, k) == IF path = <<>> THEN [q EXCEPT !.s = k]
    ELSE [q EXCEPT !.s = k, !.sub[Head(path)] = Renew(@, Tail(path), k)]
RECURSIVE Plus1At(_, _, _)                                 \* x's packet q with 1 added to the nodes in T
Plus1At(q, x, T) == IF In(q, x) \cap T = {} THEN q
    ELSE [v |-> IF x \in T THEN q.v + 1 ELSE q.v, m |-> q.m, s |-> 0,
          sub |-> [c \in Kids(q) |-> IF q.sub[c] = Null THEN Null ELSE Plus1At(q.sub[c], c, T)]]
RECURSIVE Plus1(_)
Plus1(q) == [v |-> q.v + 1, m |-> q.m, s |-> 0,
             sub |-> [c \in Kids(q) |-> IF q.sub[c] = Null THEN Null ELSE Plus1(q.sub[c])]]

Own(q) == [wid |-> nid, own |-> TRUE, p |-> -1, q |-> q]
Ref(p, q) == [wid |-> nid, own |-> FALSE, p |-> p, q |-> q]

Init ==
    /\ nid = 1
    /\ link = [x \in Nodes |-> LET K == {c \in Nodes : x \in Par[c]} IN
                 [wid |-> x - N, own |-> TRUE, p |-> -1,
                  q |-> [v |-> 0, m |-> K # {}, s |-> 0, sub |-> [c \in K |-> Null]]]]
    /\ pc = [t \in Threads |-> "idle"]
    /\ local = [t \in Threads |-> None]
    /\ at = [t \in Threads |-> 1]

Cur(t) == Prog[t][at[t]]
Single(t) == Cur(t)[1] = "s"
X(t) == Cur(t)[2]
Set(t, r) == pc' = [pc EXCEPT ![t] = r.pc] /\ local' = [local EXCEPT ![t] = r.l]
To(p, l) == [pc |-> p, l |-> l]
Goto(t, p, l) == Set(t, To(p, l))
Idle(t) == Goto(t, "idle", None)
Put(x, w) == link' = [link EXCEPT ![x] = w]
Same == UNCHANGED <<link, at>>
Done(t) == at' = [at EXCEPT ![t] = @ + 1]

(* ---- insert, release and swap, up to the first shared access ---- *)
(* all: the changes of the transaction, rest: those still to be done.  Has c been inserted online here? *)
Placed(all, rest, path, c) == \E i \in 1..(Len(all) - Len(rest)) : all[i] = <<"o", path, c>>
RECURSIVE Edit(_, _, _, _, _)
Edit(all, x, old, new, ops) ==
    IF ops = <<>> THEN To("commit", [old |-> old, new |-> new, then |-> None])
    ELSE LET op == Head(ops)
             r == IF op[1] = "p" THEN new ELSE Follow(new, op[2])
             was == Follow(old, op[2])
             There(q) == Replace(new, op[2], q)
         IN IF r = None THEN To("idle", None)
            ELSE IF op[1] = "w" THEN Edit(all, x, old, There(Mark(r, TRUE)), Tail(ops))
            ELSE IF op[1] = "p"
            THEN IF op[2] \subseteq In(new, x) THEN Edit(all, x, old, Plus1At(new, x, op[2]), Tail(ops)) ELSE To("idle", None)
            ELSE IF op[1] = "o"
            THEN IF op[3] \in Kids(r) THEN To("idle", None)
                 \* for the second time: the entry stays null
                 ELSE IF Placed(all, ops, op[2], op[3]) THEN Edit(all, x, old, There(Mark(Slot(r, op[3], Null), TRUE)), Tail(ops))
                 \* online: two commits that change nothing, before c is read and before it is attached
                 ELSE To("commit", [old |-> old, new |-> old, then |-> [job |->
                          [old |-> old, new |-> There(Mark(Slot(r, op[3], Null), TRUE)), path |-> op[2],
                           c |-> op[3], ops |-> Tail(ops)]]])
            ELSE IF op[1] = "i"
            THEN IF op[3] \in Kids(r) THEN To("idle", None)
                 ELSE Edit(all, x, old, There(Mark(Slot(r, op[3], Null), TRUE)), Tail(ops))
            ELSE IF op[3] \notin Kids(r) THEN To("idle", None)
            ELSE LET rest == Kids(r) \ {op[3]}
                     \* FIX: another child's packet may have been below the released one
                     r2 == [v |-> r.v, m |-> rest # {}, s |-> 0, sub |-> [c \in rest |-> r.sub[c]]]
                     new2 == Stale(There(r2))
                 IN IF r.sub[op[3]] = Null THEN Edit(all, x, old, new2, Tail(ops))
                    \* FIX: a node above c was inserted online by this transaction
                    ELSE IF (was = None \/ ~Has(was, op[3])) /\ ~Placed(all, Tail(ops), op[2], op[3]) THEN To("idle", None)
                    ELSE To("release", [old |-> old, new |-> new2, path |-> op[2], c |-> op[3],
                                        keep |-> r.sub[op[3]], ops |-> Tail(ops)])

(* the snapshot is q *)
Got(t, q) == IF Cur(t)[1] = "t" THEN Edit(Cur(t)[3], X(t), q, Plus1(q), Cur(t)[3]) ELSE Edit(Cur(t)[3], X(t), q, q, Cur(t)[3])

(* ---- snapshot ---- *)
Start(t) == pc[t] = "idle" /\ at[t] <= Len(Prog[t]) /\ Goto(t, "snapshot", None) /\ Same

Snapshot(t) ==
    /\ pc[t] = "snapshot" /\ Same
    /\ LET w == link[X(t)] IN
       IF ~w.own THEN Goto(t, "climb", [why |-> [k |-> "snapshot"], todo |-> <<[x |-> X(t), w |-> w]>>])
       ELSE IF Single(t) \/ ~w.q.m THEN Set(t, Got(t, w.q))
       ELSE Goto(t, "enter", [x |-> X(t), w |-> w, up |-> <<>>])

(* ---- bundle; up is the stack of callers, the innermost first; the last may be an online insertion ---- *)
IsJob(up) == "job" \in DOMAIN Head(up)
GiveUp(t, up) == IF up = <<>> THEN Goto(t, "snapshot", None)
                 ELSE IF IsJob(up) THEN Goto(t, "gather", Head(up).job)
                 ELSE Goto(t, "disturbed", [up |-> up])
(* the packet of the child to insert is q, in wrapper w: commit once more, then attach it *)
Ready(t, j, w, q) == Goto(t, "commit", [old |-> j.old, new |-> j.old, then |-> [job |-> j, w |-> w, q |-> q]])
Take(F, c, w, q) == [F EXCEPT !.org[c] = w, !.done = @ \cup {c}, !.new = Slot(@, c, q)]
Top(up, F) == [up |-> <<F>> \o Tail(up)]
Success(t, up, x, w) ==
    IF up = <<>> THEN Set(t, Got(t, w.q))
    ELSE IF IsJob(up) THEN Ready(t, Head(up).job, w, w.q)
    ELSE Goto(t, "collect", Top(up, Take(Head(up), x, w, w.q)))
Begin(x, w) == [node |-> x, sup |-> w, org |-> [c \in Nodes |-> None], new |-> w.q, done |-> {}]

Enter(t) ==
    /\ pc[t] = "enter"
    /\ LET l == local[t]
           w == link[l.x]
       IN \/ w.own /\ ~w.q.m /\ Success(t, l.up, l.x, w) /\ Same
          \/ /\ w = l.w /\ w.own /\ w.q.m
             /\ Put(l.x, Own(w.q))
             /\ Goto(t, "collect", [up |-> <<Begin(l.x, Own(w.q))>> \o l.up]) /\ UNCHANGED at
          \/ l.w.own /\ Goto(t, "collect", [up |-> <<Begin(l.x, l.w)>> \o l.up]) /\ Same
          \/ GiveUp(t, l.up) /\ Same

Collect(t) ==
    /\ pc[t] = "collect" /\ Same
    /\ LET up == local[t].up
           F == Head(up)
       IN \E c \in Kids(F.new) \ F.done :
          LET w == link[c]
              Have(q) == IF q.m THEN Goto(t, "enter", [x |-> c, w |-> w, up |-> up])
                         ELSE Goto(t, "collect", Top(up, Take(F, c, w, q)))
              Detach == Goto(t, "climb", [why |-> [k |-> "collect", up |-> up, c |-> c, w |-> w],
                                          todo |-> <<[x |-> c, w |-> w]>>])
          IN IF F.org[c] = w THEN Goto(t, "collect", Top(up, [F EXCEPT !.done = @ \cup {c}]))
             ELSE IF w.own THEN Have(w.q)
             ELSE IF w.p # F.node THEN Detach
             ELSE IF F.new.sub[c] # Null THEN (IF F.new.sub[c].m THEN Detach ELSE Have(F.new.sub[c]))
             ELSE IF w.q # None THEN (IF w.q.m THEN Detach ELSE Have(w.q))
             ELSE Goto(t, "disturbed", [up |-> up])

Disturbed(t) ==
    /\ pc[t] = "disturbed" /\ Same
    /\ LET up == local[t].up IN
       IF link[Head(up).node] = Head(up).sup THEN Goto(t, "collect", [up |-> up])
       ELSE GiveUp(t, Tail(up))

Phase2(t) ==
    /\ pc[t] = "collect"
    /\ LET up == local[t].up
           F == Head(up)
           w == Own(Mark(F.new, TRUE))
       IN \/ /\ F.done = Kids(F.new) /\ link[F.node] = F.sup
             /\ Put(F.node, w) /\ UNCHANGED at
             /\ Goto(t, "phase3", Top(up, [F EXCEPT !.sup = w, !.new = w.q, !.done = {}]))
          \/ GiveUp(t, Tail(up)) /\ Same

Phase3(t) ==
    /\ pc[t] = "phase3"
    /\ LET up == local[t].up
           F == Head(up)
       IN \/ \E c \in Kids(F.new) \ F.done :
                /\ link[c] = F.org[c]
                /\ Put(c, IF F.new.sub[c] = Null THEN [link[c] EXCEPT !.wid = nid] ELSE Ref(F.node, None))
                /\ UNCHANGED at
                /\ Goto(t, "phase3", Top(up, [F EXCEPT !.done = @ \cup {c}]))
          \/ \E c \in Kids(F.new) \ F.done :               \* a null slot: only a check, without writing
                /\ link[c] = F.org[c] /\ F.new.sub[c] = Null /\ Same
                /\ Goto(t, "phase3", Top(up, [F EXCEPT !.done = @ \cup {c}]))
          \/ Goto(t, "collect", Top(up, [F EXCEPT !.done = {}])) /\ Same
          \/ GiveUp(t, Tail(up)) /\ Same

Phase4(t) ==
    /\ pc[t] = "phase3"
    /\ LET up == local[t].up
           F == Head(up)
           Publish(q) == Put(F.node, Own(q)) /\ UNCHANGED at /\ Success(t, Tail(up), F.node, Own(q))
       IN /\ F.done = Kids(F.new) /\ link[F.node] = F.sup
          /\ \/ Holes(F.new) \subseteq In(F.new, F.node) /\ Publish(Mark(F.new, FALSE))
             \/ /\ Tail(up) # <<>>                         \* not the outermost: it may stay missing
                /\ {c \in Kids(F.new) : Has(F.new, c) => F.new.sub[c].m} # {}
                /\ Publish(F.new)

(* ---- release: a commit that changes nothing, then the child ---- *)
Release(t) ==
    /\ pc[t] = "release" /\ Same
    /\ LET l == local[t]
           w == link[l.c]
           p == IF l.path = <<>> THEN X(t) ELSE l.path[Len(l.path)]
           was == Follow(l.old, l.path)
       IN \/ IF was # None /\ Has(was, l.c)
             THEN /\ IF w.own THEN w.q = l.keep ELSE w.p = p
                  /\ Goto(t, "commit", [old |-> l.old, new |-> l.old,
                         then |-> [p |-> p, c |-> l.c, w |-> w, keep |-> l.keep, new |-> l.new, ops |-> l.ops,
                                   path |-> l.path]])
             \* FIX: inserted online by this transaction, and not changed since: it has its packet already
             ELSE IF ~w.own /\ w.p = p /\ w.q = l.keep
             THEN Set(t, Edit(Cur(t)[3], X(t), l.old, l.new, l.ops))
             \* changed since, or taken by another thread: a commit that changes nothing tells which, then the exception
             ELSE Goto(t, "commit", [old |-> l.old, new |-> l.old, then |-> [raise |-> TRUE]])
          \/ Idle(t)

Unload(t) ==
    /\ pc[t] = "unload"
    /\ LET l == local[t]
           u == l.then
       IN \/ /\ link[u.c] = u.w
             /\ Put(u.c, Ref(u.p, u.keep)) /\ UNCHANGED at
             /\ Set(t, Edit(Cur(t)[3], X(t), l.old, u.new, u.ops))
          \/ Idle(t) /\ Same

(* ---- online insertion: the child's packet first, then the child itself ---- *)
Gathered(t, j, w, q) == IF q.m THEN Goto(t, "enter", [x |-> j.c, w |-> w, up |-> <<[job |-> j]>>])
                        ELSE Ready(t, j, w, q)
Above(t, path) == IF path = <<>> THEN X(t) ELSE path[Len(path)]

Gather(t) ==
    /\ pc[t] = "gather" /\ Same
    /\ LET j == local[t]
           w == link[j.c]
           was == Follow(j.old, j.path)
           Plain == Set(t, Edit(Cur(t)[3], X(t), j.old, j.new, j.ops))      \* as insert() does: the entry stays null
           Detach == Goto(t, "climb", [why |-> [k |-> "online", job |-> j], todo |-> <<[x |-> j.c, w |-> w]>>])
       IN \/ IF was # None /\ Has(was, j.c) THEN Plain       \* FIX: released by this very transaction
             ELSE IF w.own THEN Gathered(t, j, w, w.q)
             ELSE IF w.p # Above(t, j.path) THEN Detach
             ELSE IF w.q = None THEN Idle(t)                 \* FIX: another thread has inserted it here
             ELSE IF w.q.m THEN Detach ELSE Gathered(t, j, w, w.q)
          \/ Plain                                           \* collided: it is elsewhere in this tree
          \/ Idle(t)

Attach(t) ==
    /\ pc[t] = "attach"
    /\ LET l == local[t]
           j == l.job
           r == Follow(j.new, j.path)
       IN \/ /\ link[j.c] = l.w
             /\ IF r = None THEN Goto(t, "crashed", None) /\ Same
                ELSE /\ Put(j.c, Ref(Above(t, j.path), l.q)) /\ UNCHANGED at
                     /\ Set(t, Edit(Cur(t)[3], X(t), j.old, Replace(j.new, j.path, Slot(r, j.c, l.q)), j.ops))
          \/ Idle(t) /\ Same

(* ---- commit ---- *)
Finish(t, x, new, then) ==
    IF then = None THEN Put(x, Own(new)) /\ Idle(t) /\ Done(t)
    ELSE IF "raise" \in DOMAIN then THEN Put(x, Own(Renew(new, <<>>, nid))) /\ Idle(t) /\ UNCHANGED at
    ELSE IF "job" \in DOMAIN then
    THEN LET q == Renew(new, <<>>, nid)
             next == [then EXCEPT !.job.old = q]
         IN Put(x, Own(q)) /\ UNCHANGED at
            /\ IF "q" \in DOMAIN then THEN Goto(t, "attach", next) ELSE Goto(t, "gather", next.job)
    ELSE LET q == Renew(new, then.path, nid)
         IN Put(x, Own(q)) /\ Goto(t, "unload", [old |-> q, then |-> then]) /\ UNCHANGED at

Commit(t) ==
    /\ pc[t] = "commit"
    /\ LET x == X(t)
           w == link[x]
           l == local[t]
       IN \/ /\ w.own
             /\ IF Single(t)
                THEN /\ w.q.v = l.old.v
                     /\ Put(x, Own([w.q EXCEPT !.v = @ + 1, !.s = 0])) /\ Idle(t) /\ Done(t)
                ELSE w.q = l.old /\ Finish(t, x, l.new, l.then)
          \/ /\ ~w.own /\ Same
             /\ Goto(t, "climb", [why |-> [k |-> "commit"] @@ l, todo |-> <<[x |-> x, w |-> w]>>])
          \* online, and the child is already in this tree: no commit, as insert() does
          \/ /\ ~Single(t) /\ l.then # None /\ DOMAIN l.then = {"job"} /\ Same
             /\ LET j == l.then.job IN Set(t, Edit(Cur(t)[3], x, j.old, j.new, j.ops))
          \/ Idle(t) /\ Same

(* ---- up from a node whose value is with its parent, and back ---- *)
Again(t, why) == Set(t, CASE why.k \in {"snapshot", "promote"} -> To("snapshot", None)
                          [] why.k = "commit" -> To("commit", [old |-> why.old, new |-> why.new, then |-> why.then])
                          [] why.k = "online" -> To("gather", why.job)
                          [] why.k = "collect" -> To("disturbed", [up |-> why.up]))

Climb(t) ==
    /\ pc[t] = "climb" /\ Same
    /\ LET l == local[t]
           p == Head(l.todo).w.p
           w == link[p]
       IN \/ ~w.own /\ Goto(t, "climb", [l EXCEPT !.todo = <<[x |-> p, w |-> w]>> \o @])
          \/ w.own /\ Goto(t, "check", [why |-> l.why, todo |-> l.todo, es |-> <<>>,
                                        top |-> [x |-> p, w |-> w, q |-> w.q]])
          \/ Again(t, l.why)

(* the packet of the first node is known: me *)
Arrive(t, why, es, me) ==
    LET go == To("unbundle", [why |-> why, es |-> es, me |-> me]) IN
    Set(t, CASE why.k = "snapshot" ->
                  IF Single(t) \/ ~me.q.m THEN Got(t, me.q)
                  ELSE To("climb", [why |-> [k |-> "promote"], todo |-> <<[x |-> me.x, w |-> me.w]>>])
             [] why.k = "commit" -> IF Single(t) \/ me.q = why.old THEN go ELSE To("idle", None)
             [] OTHER -> go)

Check(t) ==
    /\ pc[t] = "check" /\ Same
    /\ LET l == local[t]
           a == Head(l.todo).x
           w == Head(l.todo).w
           es == Append(l.es, [x |-> l.top.x, w |-> l.top.w, q |-> Stale(l.top.q)])  \* FIX: a released node owns q
           On(q) ==
             LET me == [x |-> a, w |-> w, q |-> q] IN
             IF Len(l.todo) = 1 THEN Arrive(t, l.why, es, me)
             ELSE Goto(t, "check", [l EXCEPT !.todo = Tail(@), !.es = es, !.top = me])
       IN \/ Again(t, l.why)
          \/ /\ link[a] = w
             /\ IF Has(l.top.q, a) THEN On(l.top.q.sub[a])
                ELSE IF ~w.own /\ w.q # None THEN On(w.q)    \* released, or not committed yet: the packet it has
                ELSE Goto(t, "crashed", None)

(* ---- unbundle ---- *)
Unbundle(t) ==
    /\ pc[t] = "unbundle"
    /\ LET l == local[t]
           me == l.me
           e == Head(l.es)
           w == Own(e.q)
           rest == [l EXCEPT !.es = Tail(@)]
           F == Head(l.why.up)
           mine == l.why.k = "collect" /\ e.x = F.node      \* the parent this thread is bundling
       IN \/ /\ l.es # <<>> /\ link[e.x] = e.w /\ Put(e.x, w) /\ UNCHANGED at
             /\ IF ~mine THEN Goto(t, "unbundle", rest)
                ELSE IF F.sup = e.w THEN Goto(t, "unbundle", [rest EXCEPT !.why.up[1].sup = w])
                ELSE Again(t, l.why)
          \/ /\ l.es = <<>> /\ link[me.x] = me.w
             /\ CASE l.why.k = "promote" -> Put(me.x, Own(me.q)) /\ Goto(t, "snapshot", None) /\ UNCHANGED at
                  [] l.why.k = "commit" /\ Single(t) ->
                       Put(me.x, Own(me.q)) /\ Again(t, l.why) /\ UNCHANGED at
                  [] l.why.k = "commit" /\ ~Single(t) ->
                       Finish(t, me.x, l.why.new, l.why.then)
                  [] l.why.k = "online" ->
                       Put(me.x, Own(me.q)) /\ Gathered(t, l.why.job, Own(me.q), me.q) /\ UNCHANGED at
                  [] l.why.k = "collect" ->
                       /\ Put(me.x, Own(me.q)) /\ UNCHANGED at
                       /\ IF me.q.m THEN Goto(t, "enter", [x |-> me.x, w |-> Own(me.q), up |-> l.why.up])
                          ELSE Goto(t, "collect", Top(l.why.up, Take(F, me.x, Own(me.q), me.q)))
          \/ /\ l.why.k = "collect" /\ l.why.w.p # F.node       \* collided: a hard link of this bundle
             /\ Goto(t, "collect", Top(l.why.up, Take(F, l.why.c, l.why.w, Null))) /\ Same
          \/ (IF l.why.k = "commit" /\ l.es = <<>> THEN Idle(t) ELSE Again(t, l.why)) /\ Same

StepT(t) ==
    \/ Start(t) \/ Snapshot(t) \/ Enter(t) \/ Collect(t) \/ Disturbed(t) \/ Phase2(t) \/ Phase3(t)
    \/ Phase4(t) \/ Release(t) \/ Unload(t) \/ Gather(t) \/ Attach(t) \/ Commit(t) \/ Climb(t) \/ Check(t) \/ Unbundle(t)
Next == (\E t \in Threads : StepT(t)) /\ nid' = nid + 1
Spec == Init /\ [][Next]_vars

(* ---- values and children change at a commit only, and as the transaction says ---- *)
RECURSIVE Now(_, _)
Now(L, x) == IF L[x].own THEN L[x].q
             ELSE LET q == Now(L, L[x].p) IN IF Has(q, x) THEN q.sub[x] ELSE L[x].q
World(L) == [val |-> [x \in Nodes |-> Now(L, x).v], kids |-> [x \in Nodes |-> Kids(Now(L, x))]]
RECURSIVE Under(_, _)                                      \* the nodes seen from those in T
Under(K, T) == LET T2 == T \cup UNION {K[y] : y \in T} IN IF T2 = T THEN T ELSE Under(K, T2)
Add(W, T) == [W EXCEPT !.val = [x \in Nodes |-> IF x \in T THEN @[x] + 1 ELSE @[x]]]
RECURSIVE Ops(_, _, _)
Ops(W, x, ops) == IF ops = <<>> THEN W
    ELSE LET op == Head(ops)
             p == IF op[1] = "p" \/ op[2] = <<>> THEN x ELSE op[2][Len(op[2])]
         IN Ops(CASE op[1] = "w" -> W [] op[1] = "p" -> Add(W, op[2])
                  [] op[1] \in {"i", "o"} -> [W EXCEPT !.kids[p] = @ \cup {op[3]}]
                  [] op[1] = "r" -> [W EXCEPT !.kids[p] = @ \ {op[3]}], x, Tail(ops))
Apply(W, tx) == Ops(Add(W, CASE tx[1] = "t" -> Under(W.kids, {tx[2]}) [] tx[1] = "m" -> {} [] tx[1] = "s" -> {tx[2]}),
                    tx[2], tx[3])
Right == World(link') = IF at' = at THEN World(link)
                        ELSE Apply(World(link), Cur(CHOOSE t \in Threads : at'[t] # at[t]))
Atomic == [][Right]_vars
(* a complete packet: a child in it says its value is with the parent, any other is elsewhere in it *)
Settled == \A x \in Nodes : LET q == Now(link, x) IN
    q.m \/ \A c \in Kids(q) : IF q.sub[c] = Null THEN c \in In(q, x) ELSE ~link[c].own /\ link[c].p = x
NoCrash == \A t \in Threads : pc[t] # "crashed"

(* ---- wids and stamps are only compared: count states with each replaced by its rank ---- *)
RECURSIVE QS(_)
QS(q) == IF q = None \/ q = Null THEN {} ELSE {q.s} \cup UNION {QS(q.sub[c]) : c \in Kids(q)}
RECURSIVE RQ(_, _)
RQ(S, q) == IF q = None \/ q = Null THEN q
    ELSE [q EXCEPT !.s = Cardinality({j \in S : j < q.s}), !.sub = [c \in Kids(q) |-> RQ(S, q.sub[c])]]
(* every wrapper and every packet in a thread's variables: the name of a field says what it holds *)
Recs == {"top", "me", "then", "why", "job"}
Seqs == {"up", "todo", "es"}
RECURSIVE LocalWs(_)
LocalWs(l) == UNION {CASE f \in {"w", "sup"} -> {l[f]}
                       [] f = "org" -> {l.org[c] : c \in Nodes} \ {None}
                       [] f \in Recs -> LocalWs(l[f])
                       [] f \in Seqs -> UNION {LocalWs(l[f][i]) : i \in DOMAIN l[f]}
                       [] OTHER -> {} : f \in DOMAIN l}
RECURSIVE LocalQs(_)
LocalQs(l) == UNION {CASE f \in {"old", "new", "keep", "q"} -> {l[f]}
                       [] f \in Recs -> LocalQs(l[f])
                       [] f \in Seqs -> UNION {LocalQs(l[f][i]) : i \in DOMAIN l[f]}
                       [] OTHER -> {} : f \in DOMAIN l}
AllWs == {link[x] : x \in Nodes} \cup UNION {LocalWs(local[t]) : t \in Threads}
Wids == {w.wid : w \in AllWs}
Stamps == {0} \cup UNION {QS(w.q) : w \in AllWs} \cup UNION {UNION {QS(q) : q \in LocalQs(local[t])} : t \in Threads}

RW(I, S, w) == IF w = None THEN None
               ELSE [w EXCEPT !.wid = Cardinality({j \in I : j < w.wid}), !.q = RQ(S, @)]
RECURSIVE RLocal(_, _, _)
RLocal(I, S, l) == [f \in DOMAIN l |->
    CASE f \in {"w", "sup"} -> RW(I, S, l[f])
      [] f = "org" -> [c \in Nodes |-> RW(I, S, l.org[c])]
      [] f \in {"old", "new", "keep", "q"} -> RQ(S, l[f])
      [] f \in Recs -> RLocal(I, S, l[f])
      [] f \in Seqs -> [i \in DOMAIN l[f] |-> RLocal(I, S, l[f][i])]
      [] OTHER -> l[f]]
View == LET I == Wids
            S == Stamps
        IN <<[x \in Nodes |-> RW(I, S, link[x])], pc, [t \in Threads |-> RLocal(I, S, local[t])], at>>
=============================================================================
