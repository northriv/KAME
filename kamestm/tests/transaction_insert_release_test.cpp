/***************************************************************************
        Copyright (C) 2002-2026 Kentaro Kitagawa
                           kitag@issp.u-tokyo.ac.jp

        This file is dual-licensed under your choice of EITHER:

          * Apache License, Version 2.0
            (http://www.apache.org/licenses/LICENSE-2.0, or see
            LICENSE-APACHE-2.0 in this directory)

        -- OR --

          * GNU General Public License, version 2 of the License,
            or (at your option) any later version
            (http://www.gnu.org/licenses/old-licenses/gpl-2.0.html,
            or see LICENSE-GPL-2.0 in this directory).

        Pick whichever license suits your project.  Unless required
        by applicable law or agreed to in writing, this file is
        distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
        CONDITIONS OF ANY KIND, either express or implied
***************************************************************************/
//! Nodes that move while others look: insert(), release(), and a bundle() or a
//! commit that another thread runs in the middle of them.
//!
//! (A) A transaction that has written to a node below its root and then inserts
//!     into it must publish a root packet that is `missing`.  The branch had
//!     been copied by the write, and only a branch copied by the insert() was
//!     marked: the new node was a NodeNotFoundError from the root until the
//!     next commit below it.
//! (B) Two transactions, on a root and on a node below it, release the same
//!     node: one fails, and leaves nothing behind.  The write of the winner was
//!     lost, or that of the loser stayed.
//! (C) A node is released and put back; while the parent is being bundled,
//!     somebody writes below it.  The parent was published as complete with the
//!     value before the write, for good, and ~Node() of the parent never ended.
//! (D) A transaction changes the children of a node, releases the node and is
//!     abandoned.  A bundle() of the parent that had begun earlier took the
//!     packet left at the node for a node inserted again, and made it live.
//! (E) A node is inserted online into a parent without children, and written to
//!     in the same transaction; somebody else commits to the node before that
//!     transaction does.  It succeeded all the same, and its write was lost:
//!     the parent's packet, which commit() compares, was still the same one.
//! (F) A child is released from above its parent, and another child of the same
//!     parent, a hard link, has its packet below the released one.  The parent
//!     was still taken for complete: its other child was a NodeNotFoundError
//!     from the parent, and a Snapshot from above never ended.
//!
//!
//! The others are about online insertion of a node that is in use elsewhere:
//! (G) Another thread has already inserted the node into the same parent: insert()
//!     never returned.
//! (H) Two transactions insert the node into two parents.  Both succeeded, and the
//!     write of one was lost.
//! (I) A transaction inserts the node, writes to it and releases it: others saw the
//!     write before the commit, and also if there was none.  Now an exception.
//!     Without a write, the node is just taken out of the list again.
//! (J) A transaction releases a node, changes its children, puts it back online, and
//!     is abandoned: an assertion failed, and with NDEBUG the change stayed.
//! (K) One transaction inserts the node into two parents: it had two packets in it,
//!     and one of two writes was lost.
//! (L) As (I), for a child of the node inserted.  Now an exception, also without a write, if
//!     the child's packet is in the node inserted; since 2026-12-28 also at a moment when
//!     others hold references to the child's wrapper.
//! (M) While a transaction inserts the node, somebody commits to the node by itself.
//!     Both succeeded, and the write of the latter was lost.
//!
//! And one about Snapshots of nodes with several parents, however inserted:
//! (N) A Snapshot never ended, with nobody else there, for some trees where nodes
//!     with several parents are below each other (0-2, 3-4, 0-4, 1-4, 0-3, 2-4 in this
//!     order).  bundle() of one parent undid what it had just done for another.
//!     Also, it took a time exponential in the depth where every node has two parents.
//!
//! And one that needs two threads, but only the first of them has to go on:
//! (O) While a node with three parents is being bundled for a Snapshot, somebody
//!     releases it from one of them, and moves that parent in and out elsewhere.  The
//!     Snapshot never ended, although nobody else was there any more: unbundle()
//!     renewed the ancestors, and only then told that there was nothing to do.
//!
//! And two about a transaction that inserts online and releases.  Both came with the fix
//! of (G)-(M):
//! (R) It inserts a node online, releases another child of the same parent, and inserts
//!     a parent of the first node online.  It failed for ever, with nobody else there:
//!     release() erased its serial, by which it knew the first node.  Also, it could
//!     not release the first node again.
//! (S) Another transaction, still under way, has changed a node and releases it.
//!     Meanwhile this one inserts the parent online and releases the node, too.  It took
//!     the node for one that it had inserted itself, and left it alone.  The change of the
//!     other one became visible, although its commit failed.  Now an exception, as (L).
//! There is no (P) or (Q) here.
//!
//! And one that is not in transaction_impl.h, but in atomic_smart_ptr.h:
//! (T) A parent is destroyed while others take Snapshots of a node that was its
//!     child, and look for the parent by the weak pointer in the node's packet.
//!     local_shared_ptr::reset() read a count of 1, and then stored 0 and destroyed
//!     the Linkage; a lock() in between was lost, and gave a Linkage that was gone.
//!
//! (A)-(D) found on 2026-12-24 while the Lean model of insert() and release() was
//! written, (E) by the scenarios below, (F) on 2026-12-25 with the model of hard
//! links, and (G)-(M) on the same day with that of online insertion.  In the model
//! with all of them fixed (tests/lean), it is proved that no update is lost and that
//! every Snapshot is the tree at one moment.  That a Snapshot ends is not a part of
//! it: (N) was found on 2026-12-25 by random trees, and (O) on the same day while a
//! proof of that was being prepared.  (R) was found by comparing the model with this
//! library, and (S) while a proof was being written that the fix of (R) is right.  (T) was
//! found on the same day by reading, for a proof about the reference counting.  For
//! (F), (I), (K), (L), (N) and (R), one thread is enough.
//!
//! The others need another thread at one point inside the library.  Every
//! allocation of the thread under test is such a point here: a scenario runs
//! once for each of them, and at that allocation operator new runs the other
//! thread from start to end.  For (S), every deallocation is one, too.
//! For (T), there is no such point: threads just run side by side.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include "xthread.cpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static thread_local long stl_countdown = 0; //0: nobody cuts in.
static std::function<void()> s_cut_in;
static bool s_fired;
static void maybe_cut_in() {
    if(stl_countdown && !--stl_countdown) {
        s_fired = true;
        std::thread th([]{
            //The thread under test does not move meanwhile: no use giving way to it.
            Transactional::ScopedWaitBudget never_wait(0);
            s_cut_in();
        });
        th.join();
    }
}
//! What never ends allocates for ever: it fails here instead of hanging.
static thread_local long stl_allocations_left = 0; //0: no limit.
static void check_endless() {
    if(stl_allocations_left && !--stl_allocations_left) {
        fprintf(stderr, "FAIL: a Snapshot or a commit does not end\n");
        fflush(stderr);
        std::_Exit(1);
    }
}
void *operator new(std::size_t size) {
    maybe_cut_in();
    check_endless();
    if(void *p = std::malloc(size ? size : 1))
        return p;
    throw std::bad_alloc();
}
//! Between the intermediate commit of release() and its last CAS, nothing is allocated.
static bool s_deletions_too = false;
static void free_and_maybe_cut_in(void *p) noexcept {
    std::free(p);
    if(p && s_deletions_too)
        maybe_cut_in();
}
void operator delete(void *p) noexcept {free_and_maybe_cut_in(p);}
void operator delete(void *p, std::size_t) noexcept {free_and_maybe_cut_in(p);}

class LongNode : public Transactional::Node<LongNode> {
public:
    struct Payload : public Transactional::Node<LongNode>::Payload {
        long m_x = 0;
    };
};
template class Transactional::Node<LongNode>;
using Snapshot = Transactional::Snapshot<LongNode>;
using Transaction = Transactional::Transaction<LongNode>;
using Sp = shared_ptr<LongNode>;

static int s_failures = 0;
//! Nodes of a failed run.  ~Node() of an inconsistent tree might never end.
static std::vector<Sp> s_leaked;

static Sp make() {return Sp(LongNode::create<LongNode>());}
static void add(const Sp &node, long x) {
    node->iterate_commit([&](Transaction &tr){ tr[ *node].m_x += x; });
}
static bool listed(const Snapshot &shot, const Sp &root, const Sp &node) {
    if(root == node)
        return true;
    for(int i = 0; i < shot.size(root); ++i)
        if(listed(shot, shot.list(root)->at(i), node))
            return true;
    return false;
}
static constexpr long NOT_FOUND = -1;
//! \a node as seen from \a root.
static long value(const Sp &root, const Sp &node) {
    Snapshot shot( *root);
    if( !listed(shot, root, node))
        return NOT_FOUND;
    try {
        return shot.at( *node).m_x;
    }
    catch (const LongNode::NodeNotFoundError &) {
        return NOT_FOUND;
    }
}

struct Run {
    const char *name;
    long at;
    std::vector<Sp> nodes;
    int variant = 0;
    bool ok = true;
    Sp node() {nodes.push_back(make()); return nodes.back();}
    void expect(const char *what, long got, long expected) {
        if(got == expected)
            return;
        if(ok)
            fprintf(stderr, "FAIL %s (variant %d), place %ld:", name, variant, at);
        fprintf(stderr, " %s = %ld (%ld)", what, got, expected);
        ok = false;
    }
    //! The value of \a node, by itself and from each of \a roots.
    void expect_all(const char *what, const Sp &node, std::initializer_list<Sp> roots, long expected) {
        expect(what, value(node, node), expected);
        for(auto &&root: roots)
            expect(what, value(root, node), expected);
    }
    //! Runs \a f, and \a other at its allocation \a at.
    template <class F>
    void operator()(F &&f, std::function<void()> other) {
        s_cut_in = std::move(other);
        s_fired = false;
        stl_countdown = at;
        f();
        stl_countdown = 0;
    }
    ~Run() {
        if(ok)
            return;
        fprintf(stderr, "\n");
        ++s_failures;
        for(auto &&x: nodes)
            s_leaked.push_back(x);
    }
};
//! Runs \a scenario for every allocation at which the other thread can cut in,
//! and once more without it.
template <class F>
static void sweep(const char *name, F &&scenario) {
    long at = 1;
    for(;; ++at) {
        Run run{name, at};
        scenario(run);
        if( !s_fired)
            break;
    }
    printf("%s: %ld places\n", name, at - 1);
    if(at < 3) {
        fprintf(stderr, "FAIL %s: the other thread hardly ever cut in\n", name);
        ++s_failures;
    }
}

//! (A)
static void insert_after_write() {
    static const char *names[] = {"insert", "write to the parent, insert", "read the parent, insert",
        "write to the root, insert", "insert, write to the parent", "write to a sibling, insert"};
    for(int depth = 1; depth <= 3; ++depth) {
        for(int variant = 0; variant < 6; ++variant) {
            Run run{names[variant], 0};
            Sp root = run.node(), parent = root;
            for(int i = 0; i < depth; ++i) {
                Sp x = run.node();
                parent->insert(x);
                parent = x;
            }
            Sp sibling = run.node(), added = run.node();
            parent->insert(sibling);
            root->iterate_commit_if([&](Transaction &tr) -> bool {
                if(variant == 1) tr[ *parent].m_x = 1;
                if(variant == 2) {const Snapshot &shot(tr); if(shot[ *parent].m_x) return false;}
                if(variant == 3) tr[ *root].m_x = 1;
                if(variant == 5) tr[ *sibling].m_x = 1;
                if( !parent->insert(tr, added))
                    return false;
                if(variant == 4) tr[ *parent].m_x = 1;
                return true;
            });
            run.expect_all("added", added, {root, parent}, 0);
            add(added, 1);
            run.expect_all("added", added, {root, parent}, 1);
        }
    }
}
//! (B)
static void release_twice() {
    // root -> mid -> child.  0: only released, 1: also written to.
    for(int writes = 0; writes < 4; ++writes) {
        for(int order = 0; order < 2; ++order) {
            sweep(order ? "release from the root, and from below" : "release from below, and from the root", [&](Run &run) {
                Sp root = run.node(), mid = run.node(), child = run.node();
                root->insert(mid);
                mid->insert(child);
                add(child, 1);
                Snapshot( *root).size();
                bool done[2] = {};
                auto release = [&](int who) {
                    Transaction tr(who ? *mid : *root);
                    if( !listed(tr, mid, child))
                        return; //The other has been faster.
                    if(writes & (1 << who))
                        tr[ *child].m_x = 5 + who;
                    done[who] = mid->release(tr, child) && tr.commit();
                };
                run([&]{ release(order); }, [&]{ release( !order); });
                run.expect("both released", done[0] && done[1], 0);
                long expected = 1;
                for(int who: {0, 1})
                    if(done[who] && (writes & (1 << who)))
                        expected = 5 + who;
                bool released = done[0] || done[1];
                run.expect("child", value(child, child), expected);
                run.expect("child from mid", value(mid, child), released ? NOT_FOUND : expected);
                run.expect("child from root", value(root, child), released ? NOT_FOUND : expected);
            });
        }
    }
}
//! (B), both released before either is committed.
static void release_twice_in_turn() {
    for(int writes = 0; writes < 4; ++writes) {
        for(int first = 0; first < 2; ++first) {
            for(int first_commit = 0; first_commit < 2; ++first_commit) {
                Run run{"two releases in turn", writes * 4 + first * 2 + first_commit};
                Sp root = run.node(), mid = run.node(), child = run.node();
                root->insert(mid);
                mid->insert(child);
                add(child, 1);
                Snapshot( *root).size();
                std::unique_ptr<Transaction> trs[2];
                bool done[2];
                for(int who: {first, 1 - first}) {
                    trs[who].reset(new Transaction(who ? *mid : *root));
                    if(writes & (1 << who))
                        ( *trs[who])[ *child].m_x = 5 + who;
                    done[who] = mid->release( *trs[who], child);
                }
                long expected = 1;
                bool released = false;
                for(int who: {first_commit, 1 - first_commit}) {
                    done[who] = done[who] && trs[who]->commit();
                    if(done[who] && (writes & (1 << who)))
                        expected = 5 + who;
                    released = released || done[who];
                    //Nothing of a transaction that failed, or is still open.
                    run.expect("child", value(child, child), expected);
                    run.expect("child from mid", value(mid, child), released ? NOT_FOUND : expected);
                }
                run.expect("both released", done[0] && done[1], 0);
                run.expect("child from root", value(root, child), released ? NOT_FOUND : expected);
            }
        }
    }
}
//! (C)
static void write_below_node_put_back() {
    for(int online = 0; online < 2; ++online) {
        sweep(online ? "write below a node put back online" : "write below a node put back", [&](Run &run) {
            Sp parent = run.node(), moved = run.node(), leaf = run.node(),
                sibling = run.node(), nephew = run.node();
            parent->insert(moved);
            moved->insert(leaf);
            parent->insert(sibling);
            sibling->insert(nephew);
            add(leaf, 1);
            Snapshot( *parent).size();
            parent->release(moved);
            // Ahead of the sibling, which has to be bundled after it.
            parent->iterate_commit_if([&](Transaction &tr) -> bool {
                return parent->insert(tr, moved, online) && parent->swap(tr, moved, sibling); });
            add(nephew, 1);
            run([&]{ Snapshot( *parent).size(); }, [&]{ add(leaf, 4); });
            long expected = s_fired ? 5 : 1;
            run.expect_all("leaf", leaf, {parent, moved}, expected);
            parent->iterate_commit([&](Transaction &tr){ tr[ *leaf].m_x += 10; });
            run.expect_all("leaf, after a commit on the parent", leaf, {parent, moved}, expected + 10);
        });
    }
}
//! (D)
static void abandoned_release() {
    sweep("abandoned release", [](Run &run) {
        Sp parent = run.node(), child = run.node(), added = run.node();
        parent->insert(child);
        run([&]{ Snapshot( *parent).size(); }, [&]{
            Transaction tr( *parent);
            tr[ *child].m_x = 7;
            if(child->insert(tr, added))
                parent->release(tr, child);
        }); //never committed.
        run.expect_all("child", child, {parent}, 0);
        run.expect("children", Snapshot( *child).size(), 0);
        run.expect("added", value(parent, added), NOT_FOUND);
    });
}
//! A released node whose packet is missing comes back, here or elsewhere.
static void put_back_missing() {
    for(int online = 0; online < 2; ++online) {
        for(int elsewhere = 0; elsewhere < 2; ++elsewhere) {
            sweep(online ? "put back online a node with a new child" : "put back a node with a new child", [&](Run &run) {
                Sp parent = run.node(), other = run.node(), child = run.node(), added = run.node();
                parent->insert(child);
                parent->iterate_commit_if([&](Transaction &tr) -> bool {
                    tr[ *child].m_x = 7;
                    return child->insert(tr, added) && parent->release(tr, child); });
                Sp to = elsewhere ? other : parent;
                run([&]{
                    to->iterate_commit_if([&](Transaction &tr) -> bool { return to->insert(tr, child, online); });
                }, [&]{ add(added, 4); });
                run.expect_all("added", added, {to, child}, s_fired ? 4 : 0);
                run.expect_all("child", child, {to}, 7);
                run.expect("child from the former parent", value(parent, child), elsewhere ? NOT_FOUND : 7);
            });
        }
    }
}
//! (E)
static void write_after_insert_online() {
    // [root ->] parent [-> sibling]; added -> leaf comes from nowhere, or from another
    // parent, and perhaps gets a new child online as well.
    for(int variant = 0; variant < 16; ++variant) {
        const bool from_above = variant & 1, has_sibling = variant & 2, was_elsewhere = variant & 4, nested = variant & 8;
        for(int other = 0; other < 4; ++other) {
            static const char *names[] = {"insert online and write, against a write to the node",
                "insert online and write, against a write to its child",
                "insert online and write, against a release of its child",
                "insert online and write, against a write to the parent"};
            sweep(names[other], [&](Run &run) {
                run.variant = variant;
                Sp root = run.node(), parent = run.node(), sibling = run.node(), elsewhere = run.node(),
                    added = run.node(), leaf = run.node(), newer = run.node();
                root->insert(parent);
                if(has_sibling)
                    parent->insert(sibling);
                added->insert(leaf);
                if(was_elsewhere) {
                    elsewhere->insert(added);
                    Snapshot( *elsewhere).size();
                    elsewhere->release(added);
                }
                Snapshot( *root).size();
                bool leaf_written = false;
                run([&]{
                    (from_above ? root : parent)->iterate_commit_if([&](Transaction &tr) -> bool {
                        if( !parent->insert(tr, added, true))
                            return false;
                        tr[ *added].m_x += 1;
                        leaf_written = listed(tr, added, leaf); //or released by the other.
                        if(leaf_written)
                            tr[ *leaf].m_x += 1;
                        if(nested) {
                            if( !added->insert(tr, newer, true))
                                return false;
                            tr[ *newer].m_x += 1;
                            tr[ *added].m_x += 1;
                        }
                        return true;
                    });
                }, [&]{
                    switch(other) {
                    case 0: add(added, 100); break;
                    case 1: add(leaf, 100); break;
                    case 2:
                        added->iterate_commit_if([&](Transaction &tr) -> bool {
                            tr[ *leaf].m_x += 100;
                            return added->release(tr, leaf); });
                        break;
                    case 3: add(parent, 100); break;
                    }
                });
                bool left = s_fired && (other == 2);
                run.expect_all("added", added, {root, parent}, (nested ? 2 : 1) + (s_fired && (other == 0) ? 100 : 0));
                if(left) {
                    run.expect("leaf from root", value(root, leaf), NOT_FOUND);
                    run.expect("leaf", value(leaf, leaf), 100 + (leaf_written ? 1 : 0));
                }
                else
                    run.expect_all("leaf", leaf, {root, parent, added}, 1 + (s_fired && (other == 1) ? 100 : 0));
                if(nested)
                    run.expect_all("newer", newer, {root, parent, added}, 1);
                run.expect_all("parent", parent, {root}, s_fired && (other == 3) ? 100 : 0);
            });
        }
    }
}
//! Two threads insert the same node, from the root and from the parent: once only.
static void insert_online_twice() {
    for(int variant = 0; variant < 16; ++variant) {
        const bool from_above = variant & 1, has_sibling = variant & 2, other_online = variant & 4, has_leaf = variant & 8;
        sweep("insert the same node twice", [&](Run &run) {
            run.variant = variant;
            Sp root = run.node(), parent = run.node(), sibling = run.node(), added = run.node(), leaf = run.node();
            root->insert(parent);
            if(has_sibling)
                parent->insert(sibling);
            if(has_leaf)
                added->insert(leaf);
            Snapshot( *root).size();
            int inserted = 0;
            long written = 0;
            auto insert = [&](const Sp &top, bool online, long x) {
                bool done = false, writes = false;
                top->iterate_commit_if([&](Transaction &tr) -> bool {
                    done = !listed(tr, parent, added);
                    if(done && !parent->insert(tr, added, online))
                        return false;
                    writes = !done || online; //Not accessible yet if inserted offline.
                    if(writes)
                        tr[ *added].m_x += x;
                    return true;
                });
                inserted += done;
                written += writes ? x : 0;
            };
            run([&]{ insert(from_above ? root : parent, true, 1); },
                [&]{ insert(from_above ? parent : root, other_online, 100); });
            run.expect("inserted", inserted, 1);
            run.expect("children", Snapshot( *parent).size(), has_sibling ? 2 : 1);
            run.expect_all("added", added, {root, parent}, written);
            if(has_leaf)
                run.expect_all("leaf", leaf, {root, parent, added}, 0);
        });
    }
}
//! Runs \a f in another thread, which does not wait for this one.
template <class F>
static void aside(F &&f) {
    std::thread th([&]{
        Transactional::ScopedWaitBudget never_wait(0);
        f();
    });
    th.join();
}
//! A transaction on \a top that has inserted \a node online into \a parent.
static std::unique_ptr<Transaction> inserted_online(const Sp &top, const Sp &parent, const Sp &node) {
    for(;;) {
        std::unique_ptr<Transaction> tr(new Transaction( *top));
        if(parent->insert( *tr, node, true))
            return tr;
    }
}
//! (G) Another thread has inserted the node here.
static void insert_online_too_late() {
    for(int variant = 0; variant < 8; ++variant) {
        const bool from_above = variant & 1, other_online = variant & 2, bundled = variant & 4;
        Run run{"insert online a node already inserted here", 0};
        run.variant = variant;
        Sp root = run.node(), parent = run.node(), added = run.node();
        root->insert(parent);
        Snapshot( *root).size();
        {
            Transaction tr(from_above ? *root : *parent);
            aside([&]{
                parent->iterate_commit_if([&](Transaction &tr) -> bool { return parent->insert(tr, added, other_online); });
                if(bundled)
                    Snapshot( *root).size();
            });
            run.expect("inserted", parent->insert(tr, added, true) && tr.commit(), false);
        }
        add(added, 1);
        run.expect("children", Snapshot( *parent).size(), 1);
        run.expect_all("added", added, {root, parent}, 1);
    }
}
//! (H) Two transactions insert one node online into two parents.
static void insert_online_into_two_parents() {
    for(int variant = 0; variant < 32; ++variant) {
        const bool look = variant & 1, has_sibling = variant & 2, reverse = variant & 4, from_above = variant & 8, has_leaf = variant & 16;
        Run run{"two transactions insert one node online", 0};
        run.variant = variant;
        Sp root = run.node(), a = run.node(), b = run.node(), added = run.node(), leaf = run.node();
        root->insert(a);
        root->insert(b);
        if(has_sibling) {
            a->insert(run.node());
            b->insert(run.node());
        }
        if(has_leaf)
            added->insert(leaf);
        Snapshot( *root).size();
        long sum = 0;
        auto insert = [&](Transaction &tr, const Sp &parent, long x) -> bool {
            if( !parent->insert(tr, added, true))
                return false;
            tr[ *added].m_x += x;
            return true;
        };
        {
            Transaction tr1( *b);
            bool ok1 = insert(tr1, b, 100);
            if(look)
                aside([&]{ Snapshot( *root).size(); });
            Transaction tr2(from_above ? *root : *a);
            bool ok2 = insert(tr2, a, 1);
            for(int i = 0; i < 2; ++i) {
                if((i == 1) == reverse)
                    sum += (ok1 && tr1.commit()) ? 100 : 0;
                else
                    sum += (ok2 && tr2.commit()) ? 1 : 0;
            }
        }
        run.expect("added", value(added, added), sum);
        //Once more, alone.
        if(sum < 100) {b->iterate_commit_if([&](Transaction &tr) -> bool { return insert(tr, b, 100); }); sum += 100;}
        if(sum % 100 == 0) {
            (from_above ? root : a)->iterate_commit_if([&](Transaction &tr) -> bool { return insert(tr, a, 1); });
            sum += 1;
        }
        run.expect_all("added", added, {root, a, b}, 101);
        if(has_leaf)
            run.expect_all("leaf", leaf, {root, a, b, added}, 0);
    }
}
//! (I, L) What a transaction has inserted online and changed, it can release only after the commitment.
static void release_node_inserted_online() {
    for(int variant = 0; variant < 32; ++variant) {
        const bool from_above = variant & 1, has_sibling = variant & 2, below = variant & 4, commits = variant & 8, was_elsewhere = variant & 16;
        Run run{"release a node just inserted online", 0};
        run.variant = variant;
        Sp root = run.node(), parent = run.node(), added = run.node(), child = run.node(), elsewhere = run.node();
        root->insert(parent);
        added->insert(child);
        if(has_sibling)
            parent->insert(run.node());
        if(was_elsewhere) {
            elsewhere->insert(added);
            Snapshot( *elsewhere).size();
        }
        Snapshot( *root).size();
        const Sp &from = below ? added : parent, &released = below ? child : added;
        bool thrown = false;
        {
            auto transaction = inserted_online(from_above ? root : parent, parent, added);
            Transaction &tr( *transaction);
            tr[ *added].m_x = 10;
            tr[ *child].m_x = 10;
            try {
                from->release(tr, released);
            }
            catch (const std::invalid_argument &) {
                thrown = true;
            }
            aside([&]{
                run.expect("added before the commitment", value(added, added), 0);
                run.expect("child before the commitment", value(child, child), 0);
            });
            run.expect("thrown", thrown, true);
            //That was all: the transaction goes on.
            tr[ *child].m_x += 1;
            if(commits)
                run.expect("committed", tr.commit(), true);
        }
        run.expect_all("added", added, {}, commits ? 10 : 0);
        run.expect_all("child", child, {added}, commits ? 11 : 0);
        if(was_elsewhere)
            run.expect("child from elsewhere", value(elsewhere, child), commits ? 11 : 0);
        run.expect("child from root", value(root, child), commits ? 11 : NOT_FOUND);
        if(commits) {
            (from_above ? root : parent)->iterate_commit_if([&](Transaction &tr) -> bool {
                tr[ *released].m_x += 100;
                return from->release(tr, released); });
            run.expect("released", value(released, released), below ? 111 : 110);
            run.expect("released from root", value(root, released), NOT_FOUND);
        }
    }
    //Inserted, but not online: there is nothing to leave behind.
    for(int variant = 0; variant < 2; ++variant) {
        Run run{"release a node just inserted", 0};
        run.variant = variant;
        Sp root = run.node(), parent = run.node(), added = run.node(), child = run.node();
        root->insert(parent);
        root->iterate_commit_if([&](Transaction &tr) -> bool {
            if( !parent->insert(tr, added, true))
                return false;
            const Sp &to = variant ? added : parent;
            return to->insert(tr, child) && to->release(tr, child); });
        run.expect_all("added", added, {root, parent}, 0);
        run.expect("children of added", Snapshot( *added).size(), 0);
        run.expect("child from root", value(root, child), NOT_FOUND);
    }
}
//! What a transaction has inserted online, it can release again if it has not changed it.
static void release_unchanged_node_inserted_online() {
    enum {ONLY_RELEASE, PUT_BACK, PUT_BACK_ONLINE, MOVE, MOVE_ONLINE, CHANGED, NUM_WAYS};
    for(int variant = 0; variant < 8 * NUM_WAYS; ++variant) {
        const bool has_sibling = variant & 1, was_elsewhere = variant & 2, nested = variant & 4;
        const int way = variant / 8;
        sweep("insert online, release and commit", [&](Run &run) {
            run.variant = variant;
            Sp root = run.node(), other_parent = run.node(), added = run.node(), child = run.node(), elsewhere = run.node();
            Sp parent = run.node(), upper = nested ? run.node() : root;
            root->insert(other_parent);
            if(nested)
                upper->insert(parent); //upper itself is to be inserted online.
            else
                root->insert(parent);
            added->insert(child);
            if(has_sibling)
                parent->insert(run.node());
            if(was_elsewhere) {
                elsewhere->insert(added);
                Snapshot( *elsewhere).size();
            }
            Snapshot( *root).size();
            bool before = false, thrown = false;
            run([&]{
                try {root->iterate_commit_if([&](Transaction &tr) -> bool {
                    if(nested && !root->insert(tr, upper, true))
                        return false;
                    if( !parent->insert(tr, added, true))
                        return false;
                    const Snapshot &shot(tr); //tr[] would be a change.
                    const long x = shot[ *added].m_x + shot[ *child].m_x;
                    tr[ *root].m_x = 1000 + x;
                    if(way == CHANGED)
                        tr[ *child].m_x += 100;
                    if( !parent->release(tr, added))
                        return false;
                    if((way == ONLY_RELEASE) || (way == CHANGED))
                        return true;
                    const bool is_back = (way == PUT_BACK) || (way == PUT_BACK_ONLINE);
                    return (is_back ? parent : other_parent)->insert(tr, added, (way == PUT_BACK_ONLINE) || (way == MOVE_ONLINE)); });}
                catch (const std::invalid_argument &) {
                    thrown = true;
                }
            }, [&]{
                before = (value(root, root) == 0);
                run.expect("added from root, on the way", value(root, added), (before || (way == ONLY_RELEASE) || (way == CHANGED)) ? NOT_FOUND : 0);
                add(added, 1);
                add(child, 4);
            });
            const long x = s_fired ? 1 : 0, y = s_fired ? 4 : 0;
            run.expect("thrown", thrown, way == CHANGED);
            run.expect("root", value(root, root), (way == CHANGED) ? 0 : (1000 + ((s_fired && before) ? 5 : 0)));
            for(int i = 0; i < 2; ++i) {
                const bool in_parent = (way == PUT_BACK) || (way == PUT_BACK_ONLINE), in_other = (way == MOVE) || (way == MOVE_ONLINE);
                const bool in_root = in_parent || in_other;
                run.expect_all("added", added, {}, x + i * 10);
                run.expect_all("child", child, {added}, y + i * 10);
                run.expect("added from root", value(root, added), in_root ? (x + i * 10) : NOT_FOUND);
                run.expect("child from root", value(root, child), in_root ? (y + i * 10) : NOT_FOUND);
                run.expect("added from parent", value(parent, added), in_parent ? (x + i * 10) : NOT_FOUND);
                run.expect("child from other", value(other_parent, child), in_other ? (y + i * 10) : NOT_FOUND);
                if(was_elsewhere)
                    run.expect("child from elsewhere", value(elsewhere, child), y + i * 10);
                if( !i) {
                    add(child, 10);
                    add(added, 10);
                }
            }
        });
    }
}
//! A child of a node inserted online has kept its packet from an abandoned release(),
//! and one more release() of it is on the way.
static void release_below_node_inserted_online() {
    sweep("insert online, release below it", [&](Run &run) {
        Sp root = run.node(), added = run.node(), child = run.node();
        root->insert(run.node());
        added->insert(child);
        added->insert(run.node());
        Snapshot( *added).size();
        {
            Transaction tr( *added);
            added->release(tr, child);
        }
        bool thrown = false;
        run([&]{
            Transaction tr( *added);
            tr[ *child].m_x = 10;
            added->release(tr, child);
        }, [&]{
            try {
                root->iterate_commit_if([&](Transaction &tr) -> bool {
                    return root->insert(tr, added, true) && added->release(tr, child); });
            }
            catch (const std::invalid_argument &) {
                thrown = true;
            }
        });
        run.expect("thrown", thrown, s_fired);
        run.expect("child", value(child, child), 0);
        run.expect("child from added", value(added, child), 0);
    });
}
//! Takes references until one more weak read of \a target fails.
template <class T>
static auto occupy(atomic_shared_ptr<T> &target) {
    using View = scoped_atomic_view<T>;
    std::vector<std::unique_ptr<View>> views;
    do
        views.push_back(std::make_unique<View>(target, ~0u, true));
    while(views.back()->acquire_succeeded());
    return views;
}
//! The exception of (L) does not wait for the readers of the child.  It was thrown after
//! a read of the child's wrapper that may fail, and then release() returned false.
static void release_below_node_inserted_online_and_read() {
    Sp root = make(), added = make(), child = make();
    added->insert(child);
    bool thrown = false, released = false;
    {
        Transaction tr( *root);
        bool inserted = root->insert(tr, added, true);
        auto readers = occupy( *child->m_link);
        try {
            released = added->release(tr, child);
        }
        catch (const std::invalid_argument &) {
            thrown = true;
        }
        if( !inserted || !thrown || released) {
            fprintf(stderr, "insert online, release below it while others read: inserted %d, thrown %d, released %d\n",
                (int)inserted, (int)thrown, (int)released);
            ++s_failures;
        }
    }
    if(value(added, child) != 0) {
        fprintf(stderr, "insert online, release below it while others read: the child is lost\n");
        ++s_failures;
    }
}
//! (J) A node with a new child is released and put back online.
static void put_back_online() {
    for(int variant = 0; variant < 16; ++variant) {
        const bool from_above = variant & 1, has_sibling = variant & 2, writes = variant & 4, commits = variant & 8;
        Run run{"release and put back online", 0};
        run.variant = variant;
        Sp root = run.node(), parent = run.node(), child = run.node(), newer = run.node();
        root->insert(parent);
        if(has_sibling)
            parent->insert(run.node());
        parent->insert(child);
        Snapshot( *root).size();
        {
            Transaction tr(from_above ? *root : *parent);
            if(writes)
                tr[ *child].m_x = 10;
            bool ok = child->insert(tr, newer) && parent->release(tr, child) && parent->insert(tr, child, true);
            run.expect("put back", ok, true);
            aside([&]{ run.expect_all("child before the commitment", child, {parent, root}, 0); });
            if(commits)
                run.expect("committed", tr.commit(), true);
        }
        const long done = commits && writes ? 10 : 0;
        aside([&]{ add(child, 1000); });
        run.expect_all("child", child, {parent, root}, 1000 + done);
        run.expect("children of child", Snapshot( *child).size(), commits ? 1 : 0);
        run.expect("newer from root", value(root, newer), commits ? 0 : NOT_FOUND);
        run.expect("newer", value(newer, newer), 0);
    }
}
//! (K) One transaction inserts one node online into two parents, or once more with a node above it.
static void insert_online_into_two_parents_at_once() {
    for(int variant = 0; variant < 16; ++variant) {
        const bool has_sibling = variant & 1, second_online = variant & 2, above = variant & 4, has_leaf = variant & 8;
        Run run{"insert one node online twice", 0};
        run.variant = variant;
        Sp root = run.node(), a = run.node(), b = run.node(), added = run.node(), upper = run.node(), leaf = run.node();
        root->insert(a);
        root->insert(b);
        if(has_sibling)
            b->insert(run.node());
        if(has_leaf)
            added->insert(leaf);
        if(above)
            upper->insert(added);
        Snapshot( *root).size();
        root->iterate_commit_if([&](Transaction &tr) -> bool {
            if( !a->insert(tr, added, true))
                return false;
            tr[ *added].m_x += 1;
            if( !b->insert(tr, above ? upper : added, second_online))
                return false;
            tr[ *added].m_x += 1;
            if(has_leaf)
                tr[ *leaf].m_x += 1;
            return true;
        });
        run.expect_all("added", added, {root, a, b}, 2);
        if(has_leaf)
            run.expect_all("leaf", leaf, {root, a, b, added}, 1);
        add(added, 10);
        run.expect_all("added", added, {root, a, b}, 12);
    }
}
//! (M) A node inserted online, with a child held elsewhere, is taken at the commitment.
static void commit_node_inserted_online() {
    static const char *names[] = {"commit a node inserted online, against a Snapshot of it",
        "commit a node inserted online, against a write to it", "commit a node inserted online, against a write to its child"};
    for(int other = 0; other < 3; ++other) {
        for(int variant = 0; variant < 8; ++variant) {
            const bool look = variant & 1, has_sibling = variant & 2, from_above = variant & 4;
            sweep(names[other], [&](Run &run) {
                run.variant = variant;
                // root -> parent -> leaf, added -> leaf
                Sp root = run.node(), parent = run.node(), added = run.node(), leaf = run.node(), sibling = run.node();
                root->insert(parent);
                parent->insert(leaf);
                added->insert(leaf);
                if(has_sibling)
                    added->insert(sibling);
                if(look)
                    Snapshot( *added).size();
                auto transaction = inserted_online(from_above ? root : parent, parent, added);
                Transaction &tr( *transaction);
                tr[ *leaf].m_x += 1;
                tr[ *added].m_x += 1;
                bool committed = false;
                run([&]{
                    switch(other) {
                    case 0: Snapshot( *added).size(); break;
                    case 1: add(added, 100); break;
                    case 2: add(leaf, 100); break;
                    }
                }, [&]{ committed = tr.commit(); });
                if( !s_fired)
                    committed = tr.commit(); //A Snapshot may have changed nothing.
                run.expect_all("leaf", leaf, {root, parent, added}, committed + (other == 2 ? 100 : 0));
                run.expect("added", value(added, added), committed + (other == 1 ? 100 : 0));
                run.expect("added from root", value(root, added), committed ? 1 + (other == 1 ? 100 : 0) : NOT_FOUND);
            });
        }
    }
}
//! One thread moves a node, with its child, to another parent; one writes to the child.
static void move_and_write() {
    for(int who = 0; who < 2; ++who) {
        sweep(who ? "write to a node that is moved" : "move a node that is written to", [&](Run &run) {
            Sp root = run.node(), from = run.node(), to = run.node(), moved = run.node(), leaf = run.node();
            root->insert(from);
            root->insert(to);
            from->insert(moved);
            moved->insert(leaf);
            Snapshot( *root).size();
            auto move = [&]{
                root->iterate_commit_if([&](Transaction &tr) -> bool {
                    tr[ *leaf].m_x += 10;
                    return from->release(tr, moved) && to->insert(tr, moved); });
            };
            auto write = [&]{ add(leaf, 1); };
            if(who)
                run(write, move);
            else
                run(move, write);
            if( !s_fired)
                who ? move() : write();
            run.expect_all("leaf", leaf, {root, to, moved}, 11);
            run.expect("leaf from the former parent", value(from, leaf), NOT_FOUND);
        });
    }
}
//! (F)
static void release_beside_hard_link() {
    // top -> parent -> child [-> between] -> shared, and parent -> shared.
    static const char *names[] = {"release beside a hard link, against a write to it",
        "release beside a hard link, against a Snapshot of the parent",
        "release beside a hard link, against a write to its other parent"};
    for(int variant = 0; variant < 128; ++variant) {
        const bool shared_first = variant & 1, has_between = variant & 2, from_above = variant & 4, writes = variant & 8,
            look_at_parent = variant & 16, look_at_top = variant & 32, release_shared = variant & 64;
        for(int other = 0; other < 3; ++other) {
            sweep(names[other], [&](Run &run) {
                run.variant = variant;
                Sp top = run.node(), parent = run.node(), child = run.node(), between = run.node(), shared = run.node();
                (has_between ? between : child)->insert(shared);
                if(has_between)
                    child->insert(between);
                for(bool x: {shared_first, !shared_first})
                    parent->insert(x ? shared : child);
                top->insert(parent);
                if(look_at_top)
                    Snapshot( *top).size();
                if(look_at_parent)
                    Snapshot( *parent).size();
                run([&]{
                    (from_above ? top : parent)->iterate_commit_if([&](Transaction &tr) -> bool {
                        if(writes)
                            tr[ *shared].m_x += 1;
                        return parent->release(tr, release_shared ? shared : child); });
                }, [&]{
                    switch(other) {
                    case 0: add(shared, 100); break;
                    case 1: Snapshot( *parent).size(); break;
                    case 2: add(has_between ? between : child, 100); break;
                    }
                });
                long expected = (writes ? 1 : 0) + (s_fired && (other == 0) ? 100 : 0);
                for(int i = 0; i < 2; ++i) {
                    run.expect_all("shared", shared, {parent, child}, expected);
                    if( !run.ok)
                        return; //A Snapshot of top might never end.
                    run.expect_all("shared", shared, {top}, expected);
                    add(shared, 1000);
                    expected += 1000;
                }
                run.expect("children", Snapshot( *parent).size(), 1);
                run.expect("child from the parent", value(parent, child) != NOT_FOUND, release_shared);
                run.expect("child from top", value(top, child) != NOT_FOUND, release_shared);
            });
        }
    }
}
//! A node that is in the list already: insert() throws, and nothing has changed.
//! It was an assertion; without it a Snapshot of the parent never ended.
static void insert_listed_node() {
    static const char *names[] = {"insert a listed node", "insert a listed node, catch it inside and commit",
        "insert a new node twice in one transaction", "release and insert in one transaction", "insert a listed node below another parent"};
    for(int variant = 0; variant < 8; ++variant) {
        const bool from_above = variant & 1, online = variant & 2, bundled = variant & 4;
        for(int what = 0; what < 5; ++what) {
            Run run{names[what], 0};
            run.variant = variant;
            Sp top = run.node(), parent = run.node(), other = run.node(), child = run.node(), added = run.node();
            top->insert(parent);
            top->insert(other);
            parent->insert(child);
            add(child, 1);
            if(bundled)
                Snapshot( *top).size();
            bool caught = false;
            auto insert = [&](Transaction &tr, const Sp &to, const Sp &node) -> bool {
                try {
                    return to->insert(tr, node, online);
                }
                catch(const std::invalid_argument &) {
                    caught = true;
                    if(what == 1)
                        return true;
                    throw;
                }
            };
            bool committed = false;
            try {
                (from_above || (what == 4) ? top : parent)->iterate_commit_if([&](Transaction &tr) -> bool {
                    caught = false;
                    tr[ *parent].m_x = 1;
                    switch(what) {
                    case 0: case 1: return insert(tr, parent, child);
                    case 2: return insert(tr, parent, added) && insert(tr, parent, added);
                    case 3: return parent->release(tr, child) && insert(tr, parent, child);
                    default: return insert(tr, other, child);
                    }
                });
                committed = true;
            }
            catch(const std::invalid_argument &) {
            }
            run.expect("caught", caught, what < 3);
            run.expect("committed", committed, what && (what != 2));
            run.expect("children", Snapshot( *parent).size(), 1);
            run.expect_all("parent", parent, {top}, committed ? 1 : 0);
            run.expect("child of the other parent", value(other, child), (what == 4) ? 1 : NOT_FOUND);
            add(child, 1);
            run.expect_all("child", child, {top, parent}, 2);
            run.expect("added", value(top, added), NOT_FOUND);
            parent->release(child);
            run.expect("children, after a release", Snapshot( *parent).size(), 0);
            run.expect("child from top", value(top, child), (what == 4) ? 2 : NOT_FOUND);
        }
    }
}
//! A node that has the parent below it: insert() throws, and nothing has changed.
//! The cycle was committed, and the next Snapshot went around it until the stack ended.
static void insert_cycle() {
    enum {ITSELF, PARENT, GRANDPARENT, ANOTHER_WAY, CAUGHT_INSIDE, IN_ONE_TRANSACTION, AFTER_A_RELEASE, //These make a cycle.
        TURNED_AROUND, SHARED, MOVED, NUM};
    static const char *names[] = {"insert a node into itself", "insert the parent", "insert the parent of the parent",
        "insert a parent the packet is not in", "insert the parent, catch it inside and commit",
        "insert two nodes into each other in one transaction", "insert two nodes into each other after a release",
        "turn a parent and its child around", "insert a shared node", "move a subtree"};
    for(int variant = 0; variant < 8; ++variant) {
        const bool from_above = variant & 1, online = variant & 2, bundled = variant & 4;
        for(int what = 0; what < NUM; ++what) {
            Run run{names[what], 0};
            run.variant = variant;
            //top - {first, leaf, b, a - {b - c, leaf}}: b and leaf have two parents.
            Sp top = run.node(), first = run.node(), a = run.node(), b = run.node(), c = run.node(), leaf = run.node();
            const bool joined = (what < IN_ONE_TRANSACTION) || (what == TURNED_AROUND) || (what == SHARED); //b is below a.
            for(auto &&x: {first, leaf, b, a})
                top->insert(x);
            if(joined)
                a->insert(b);
            a->insert(leaf);
            b->insert(c);
            add(c, 1);
            if(bundled)
                Snapshot( *top).size();
            bool caught = false;
            auto insert = [&](Transaction &tr, const Sp &to, const Sp &node) -> bool {
                try {
                    return to->insert(tr, node, online && (what < IN_ONE_TRANSACTION));
                }
                catch(const std::invalid_argument &) {
                    caught = true;
                    if(what == CAUGHT_INSIDE)
                        return true;
                    throw;
                }
            };
            const Sp &to = (what == ITSELF) ? a : ((what == GRANDPARENT) ? c : ((what == TURNED_AROUND) ? leaf : b));
            bool committed = false;
            try {
                (from_above || (what >= IN_ONE_TRANSACTION) ? top : to)->iterate_commit_if([&](Transaction &tr) -> bool {
                    caught = false;
                    tr[ *to].m_x += 10;
                    switch(what) {
                    case ITSELF: case PARENT: case GRANDPARENT: case CAUGHT_INSIDE:
                        return insert(tr, to, a);
                    case ANOTHER_WAY:
                        return insert(tr, to, top);
                    case IN_ONE_TRANSACTION:
                        return insert(tr, a, b) && insert(tr, b, a);
                    case AFTER_A_RELEASE: //The nodes behind it are at other places in the list now.
                        return top->release(tr, first) && insert(tr, a, b) && insert(tr, b, a);
                    case TURNED_AROUND:
                        return a->release(tr, leaf) && insert(tr, leaf, a);
                    case SHARED:
                        return insert(tr, b, leaf);
                    default:
                        return top->release(tr, b) && insert(tr, a, b);
                    }
                });
                committed = true;
            }
            catch(const std::invalid_argument &) {
            }
            run.expect("caught", caught, what < TURNED_AROUND);
            run.expect("committed", committed, (what == CAUGHT_INSIDE) || (what >= TURNED_AROUND));
            add(c, 1);
            add(leaf, 1);
            const bool b_in_a = joined || (what == MOVED), leaf_in_a = (what != TURNED_AROUND);
            const long done = committed ? 10 : 0;
            run.expect("children of top", Snapshot( *top).size(), (what == MOVED) ? 3 : 4);
            run.expect("children of a", Snapshot( *a).size(), b_in_a + leaf_in_a);
            run.expect("children of b", Snapshot( *b).size(), (what == SHARED) ? 2 : 1);
            run.expect("children of c", Snapshot( *c).size(), 0);
            run.expect("children of leaf", Snapshot( *leaf).size(), leaf_in_a ? 0 : 1);
            run.expect_all("a", a, {top}, (to == a) ? done : 0);
            run.expect_all("b", b, {top}, (to == b) ? done : 0);
            run.expect_all("c", c, {top, b}, 2 + ((to == c) ? done : 0));
            run.expect_all("leaf", leaf, {top}, 1 + ((to == leaf) ? done : 0));
            run.expect("c from a", value(a, c), b_in_a ? 2 : NOT_FOUND);
            run.expect("leaf from a", value(a, leaf), leaf_in_a ? 1 : NOT_FOUND);
            run.expect("leaf from b", value(b, leaf), (what == SHARED) ? 1 : NOT_FOUND);
            run.expect("a from leaf", value(leaf, a), leaf_in_a ? NOT_FOUND : 0);
        }
    }
}

//! insert() of a node from outside the transaction, whose packet has a node that this
//! transaction has changed, as it was before.  The way down has to go on in the list the
//! transaction sees.  Until 2026-12-26 it did not: no exception in this attempt, which
//! could not commit, and a third insert() could go around the cycle until the stack ended.
static void insert_cycle_by_way_of_shared_node() {
    static const char *const name = "insert a node that has the parent below a shared node";
    for(int variant = 0; variant < 8; ++variant) {
        const bool deeper = variant & 1, makes_cycle = variant & 2, apart = variant & 4;
        Run run{name, 0};
        run.variant = variant;
        //top - {a, shared, b} and outside - (between -) shared.
        Sp top = run.node(), a = run.node(), shared = run.node(), b = run.node(),
            outside = run.node(), between = run.node();
        for(auto &&x: {a, shared, b})
            top->insert(x);
        outside->insert(between);
        (deeper ? between : outside)->insert(shared);
        bool caught = false, third = false;
        {
            Snapshot shot_top( *top);
            Snapshot shot_outside( *outside); //has the packet of the shared node now.
            Transaction tr(shot_top);
            try {
                run.expect("first insert", shared->insert(tr, a), true);
                run.expect("second insert", (makes_cycle ? a : b)->insert(tr, outside), true);
                if(apart)
                    Snapshot( *top).size(); //takes the packet of the shared node back.
                third = !makes_cycle && between->insert(tr, b);
            }
            catch(const std::invalid_argument &) {
                caught = true;
            }
            run.expect("caught", caught, true); //without a cycle so far, by the third one.
            run.expect("third insert", third, false);
        }
        run.expect("children of a", Snapshot( *a).size(), 0);
        run.expect("children of the shared node", Snapshot( *shared).size(), 0);
        run.expect("children of the node outside", Snapshot( *outside).size(), deeper ? 1 : 2);
        //In the ordinary loop.
        caught = false;
        bool committed = false;
        try {
            top->iterate_commit_if([&](Transaction &tr) -> bool {
                return shared->insert(tr, a) && (makes_cycle ? a : b)->insert(tr, outside);
            });
            committed = true;
        }
        catch(const std::invalid_argument &) {
            caught = true;
        }
        run.expect("caught in the loop", caught, makes_cycle);
        run.expect("committed in the loop", committed, !makes_cycle);
        add(shared, 1);
        run.expect_all("the shared node", shared, {top, outside}, 1);
        run.expect("a from the node outside", value(outside, a), committed ? 0 : NOT_FOUND);
    }
}

//! Two nodes per level, each with both of the next level below it: 2^24 ways down.
//! insert() looks for a cycle once per node.  Until 2026-12-27 it went all the ways, for tens of seconds.
static void insert_above_many_ways() {
    static const char *const name = "insert a node with many ways down";
    using clock = std::chrono::steady_clock;
    enum {DEPTH = 24};
    for(int variant = 0; variant < 2; ++variant) {
        Run run{name, 0};
        run.variant = variant;
        Sp root = run.node(), top = run.node(), bottom = run.node();
        std::vector<Sp> above{top};
        for(int level = 0; level < DEPTH; ++level) {
            std::vector<Sp> nodes{run.node(), run.node()};
            for(auto &&parent: above)
                for(auto &&x: nodes)
                    parent->insert(x);
            above = nodes;
        }
        for(auto &&parent: above)
            parent->insert(bottom);
        if(variant)
            Snapshot( *top).size();
        auto start = clock::now();
        root->insert(top);
        bool caught = false;
        try {
            bottom->insert(top);
        }
        catch(const std::invalid_argument &) {
            caught = true;
        }
        const double sec = std::chrono::duration<double>(clock::now() - start).count();
        run.expect("caught", caught, true);
        run.expect("in time", sec < 2, true);
        add(bottom, 1);
        run.expect("bottom from root", value(root, bottom), 1);
        run.expect("children of the bottom", Snapshot( *bottom).size(), 0);
    }
}

//! A tree of nodes 0, 1, ... with what it should look like. Parents have smaller numbers.
struct SharedTree {
    explicit SharedTree(int n) : nodes(n), children(n), values(n, 0) {
        for(auto &&x: nodes)
            x = make();
    }
    std::vector<Sp> nodes;
    std::vector<std::vector<int>> children;
    std::vector<long> values;
    std::string history;

    int size() const {return nodes.size();}
    bool has(int parent, int child) const {
        auto &c = children[parent];
        return std::find(c.begin(), c.end(), child) != c.end();
    }
    bool below(int top, int node) const {
        if(top >= node)
            return top == node;
        for(int c: children[top])
            if(below(c, node))
                return true;
        return false;
    }
    void insert(int parent, int child, bool online) {
        log(online ? '+' : '-', parent, child);
        nodes[parent]->iterate_commit_if([&](Transaction &tr) -> bool {
            if( !nodes[parent]->insert(tr, nodes[child], online))
                return false;
            if(online)
                tr[ *nodes[child]].m_x += 1;
            return true;
        });
        values[child] += online;
        children[parent].push_back(child);
    }
    void release(int parent, int child) {
        log('/', parent, child);
        nodes[parent]->release(nodes[child]);
        auto &c = children[parent];
        c.erase(std::find(c.begin(), c.end(), child));
    }
    void write(int top, int node) {
        log('=', top, node);
        nodes[top]->iterate_commit([&](Transaction &tr) {tr[ *nodes[node]].m_x += 1;});
        ++values[node];
    }
    void check(int top) {
        log('s', top, top);
        Snapshot shot( *nodes[top]);
        std::vector<bool> seen(size());
        bool ok = true;
        std::vector<int> todo(1, top);
        while(todo.size()) {
            int i = todo.back();
            todo.pop_back();
            if(seen[i])
                continue;
            seen[i] = true;
            ok = ok && (shot[ *nodes[i]].m_x == values[i]) && (shot.size(nodes[i]) == int(children[i].size()));
            for(int j = 0; ok && (j < int(children[i].size())); ++j) {
                ok = (shot.list(nodes[i])->at(j) == nodes[children[i][j]]);
                todo.push_back(children[i][j]);
            }
        }
        if( !ok) {
            fprintf(stderr, "FAIL wrong Snapshot:%s\n", history.c_str());
            ++s_failures;
        }
    }
private:
    //Each operation has a limit of its own.
    void log(char op, int x, int y) {
        history += ' ' + std::to_string(x) + op + std::to_string(y);
        stl_allocations_left = 1000000;
    }
};
//! (N)
static void snapshot_of_shared_nodes() {
    using Edges = std::vector<std::pair<int, int>>;
    for(auto &&edges: {
        Edges{{0, 2}, {3, 4}, {0, 4}, {1, 4}, {0, 3}, {2, 4}},
        Edges{{1, 4}, {0, 2}, {1, 3}, {3, 4}, {0, 1}, {1, 2}},
        Edges{{3, 4}, {0, 2}, {0, 4}, {0, 3}, {2, 4}, {1, 3}},
        Edges{{0, 3}, {3, 4}, {3, 6}, {3, 5}, {5, 6}, {4, 6}},
        Edges{{0, 1}, {1, 4}, {1, 6}, {1, 2}, {4, 6}, {2, 6}}}) {
        SharedTree tree(7);
        for(auto &&e: edges)
            tree.insert(e.first, e.second, false);
        for(int i = 0; i < tree.size(); ++i)
            tree.check(i);
    }
    //Every node of a layer is a child of both in the layer above: 2^24 ways to the bottom.
    {
        SharedTree tree(50);
        for(int i = 0; i + 2 < tree.size(); ++i)
            for(int j = (i | 1) + 1; j <= (i | 1) + 2; ++j)
                tree.insert(i, j, false);
        for(int i = 0; i < 4; ++i) {
            tree.check(i);
            tree.nodes[49]->iterate_commit([&](Transaction &tr) {tr[ *tree.nodes[49]].m_x += 1;});
            ++tree.values[49];
            tree.check(i);
        }
    }
    for(unsigned int seed = 0; seed < 3000; ++seed) {
        std::mt19937 random(seed);
        auto below = [&](int n) {return int(random() % n);};
        const bool insert_only = seed % 2;
        SharedTree tree(5 + below(6));
        const int n = tree.size();
        for(int i = 0; i < n * n * 3 / 2; ++i) {
            const int parent = below(n - 1), child = parent + 1 + below(n - 1 - parent);
            const int what = insert_only ? 0 : below(7);
            if(what == 5)
                tree.check(below(n));
            else if(what == 6) {
                if(tree.below(parent, child))
                    tree.write(parent, child);
            }
            else if( !tree.has(parent, child))
                tree.insert(parent, child, what == 4);
            else if(what == 3)
                tree.release(parent, child);
        }
        for(int i = 0; i < n; ++i)
            tree.check(i);
    }
    //Several threads, which take the shared nodes from each other's parents.
    for(unsigned int seed = 0; seed < 200; ++seed) {
        std::mt19937 random(seed);
        SharedTree tree(8);
        const int n = tree.size();
        for(int i = 0; i < 40; ++i) {
            const int parent = random() % (n - 1), child = parent + 1 + random() % (n - 1 - parent);
            if( !tree.has(parent, child))
                tree.insert(parent, child, false);
        }
        std::vector<std::atomic<long>> written(n);
        std::vector<std::thread> threads;
        for(unsigned int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t]{
                std::mt19937 random(seed * 4 + t);
                for(int i = 0; i < 100; ++i) {
                    stl_allocations_left = 100000000;
                    const int top = random() % n, node = random() % n;
                    if(tree.below(top, node)) {
                        tree.nodes[top]->iterate_commit([&](Transaction &tr) {tr[ *tree.nodes[node]].m_x += 1;});
                        ++written[node];
                    }
                    else
                        Snapshot( *tree.nodes[top]).size();
                }
            });
        }
        for(auto &&t: threads)
            t.join();
        for(int i = 0; i < n; ++i)
            tree.values[i] = written[i];
        for(int i = 0; i < n; ++i)
            tree.check(i);
    }
    stl_allocations_left = 0;
}

//! (O)
static void release_shared_node_in_snapshot() {
    //1: \a parent stays at the other place, which did end.
    for(int variant = 0; variant < 2; ++variant) {
        sweep(variant ? "move a parent of a shared node in a Snapshot" : "release a shared node in a Snapshot", [&](Run &run) {
            run.variant = variant;
            Sp root = run.node(), x = run.node(), z = run.node(), y = run.node(),
                parent = run.node(), elsewhere = run.node(), shared = run.node();
            parent->insert(shared);
            y->insert(elsewhere);
            y->insert(shared);
            z->insert(shared);
            x->insert(parent);
            root->insert(x);
            root->insert(z);
            root->insert(y);
            add(shared, 1);
            Snapshot( *parent).size();
            //Begun before the Snapshot, committed in the middle of it.
            Transaction tr( *parent);
            if( !parent->release(tr, shared)) {
                run.expect("release", 0, 1);
                return;
            }
            bool committed = false;
            stl_allocations_left = 300000;
            run([&]{ Snapshot( *root).size(); }, [&]{
                committed = tr.commit();
                elsewhere->insert(parent);
                Snapshot( *elsewhere).size();
                if( !variant)
                    elsewhere->release(parent);
            });
            stl_allocations_left = 0;
            if( !s_fired)
                return;
            add(shared, 1);
            run.expect_all("shared", shared, {root, y, z}, 2);
            run.expect("shared, from its former parent", value(parent, shared), committed ? NOT_FOUND : 2);
        });
    }
}

//! (R)
static void release_beside_node_inserted_online() {
    for(int variant = 0; variant < 4; ++variant) {
        const bool release_again = variant & 1, is_changed = variant & 2;
        Run run{"release beside a node inserted online", 0};
        run.variant = variant;
        Sp root = run.node(), upper = run.node(), added = run.node(), other = run.node();
        upper->insert(added);
        root->insert(other);
        Snapshot( *upper).size();
        Snapshot( *root).size();
        bool committed = false, thrown = false;
        for(int i = 0; !committed && !thrown && (i < 10); ++i) {
            Transaction tr( *root);
            try {
                if( !root->insert(tr, added, true))
                    continue;
                if(is_changed)
                    tr[ *added].m_x += 1;
                if( !root->release(tr, other))
                    continue;
                if( !(release_again ? root->release(tr, added) : root->insert(tr, upper, true)))
                    continue;
                committed = tr.commit();
            }
            catch (const std::invalid_argument &) {
                thrown = true;
            }
        }
        const bool throws = release_again && is_changed; //(I)
        run.expect("thrown", thrown, throws);
        run.expect("committed", committed, !throws);
        const long x = (is_changed && committed) ? 1 : 0;
        run.expect_all("added", added, {upper}, x);
        run.expect("added from root", value(root, added), release_again ? NOT_FOUND : x);
        run.expect("upper from root", value(root, upper), release_again ? NOT_FOUND : 0);
        run.expect("other from root", value(root, other), throws ? 0 : NOT_FOUND);
    }
}
//! (S) Two others cut in, each at every place: \a at_insert and \a at_release.
static void release_node_being_released() {
    static const char *const name = "release a node that another one is releasing";
    long num_runs = 0, num_thrown = 0, num_failed = 0;
    s_deletions_too = true;
    bool in_insert = true;
    for(long at_insert = 1; in_insert; ++at_insert) {
        bool in_release = true;
        for(long at_release = 1; in_release; ++at_release) {
            Run run{name, at_insert};
            run.variant = at_release;
            Sp root = run.node(), upper = run.node(), middle = run.node(), parent = run.node(), child = run.node();
            parent->insert(child);
            Snapshot( *parent).size();
            {
                //Leaves the packet of \a child at the node.
                Transaction tr( *parent);
                parent->release(tr, child);
            }
            middle->insert(parent);
            upper->insert(middle);

            Transaction tr( *root);
            bool inserted = false, released = false, thrown = false, committed = false, others_committed = false;
            stl_allocations_left = 300000;
            run([&]{
                inserted = root->insert(tr, upper, true);
            }, [&]{
                upper->iterate_commit_if([&](Transaction &tr) -> bool {
                    return upper->release(tr, middle) && upper->insert(tr, child); });
                add(middle, 1);
            });
            in_insert = s_fired;
            {
                Transaction others( *middle);
                others[ *child].m_x = 99;
                run.at = at_release;
                run([&]{
                    released = parent->release(others, child);
                }, [&]{
                    if( !inserted)
                        return;
                    try {
                        committed = root->insert(tr, parent, true) && parent->release(tr, child) && tr.commit();
                    }
                    catch (const std::invalid_argument &) {
                        thrown = true;
                    }
                });
                in_release = s_fired;
                others_committed = released && others.commit();
            }
            run.at = at_insert;
            stl_allocations_left = 0;
            ++num_runs;
            num_thrown += thrown;
            num_failed += !others_committed;
            const long x = others_committed ? 99 : 0;
            run.expect_all("child", child, {}, x);
            run.expect("child from parent", value(parent, child), (others_committed || committed) ? NOT_FOUND : x);
            if(in_insert)
                run.expect("child from upper", value(upper, child), x);
        }
    }
    s_deletions_too = false;
    printf("%s: %ld runs, %ld exceptions, %ld times the other one failed\n", name, num_runs, num_thrown, num_failed);
    if( !num_thrown || !num_failed) {
        fprintf(stderr, "FAIL %s: the others hardly ever cut in\n", name);
        ++s_failures;
    }
}
//! (T)
static void destroy_former_parent() {
    static const char *const name = "destroy a former parent";
    using clock = std::chrono::steady_clock;
    std::mutex mutex;
    std::condition_variable cond;
    bool ended = false;
    //If it goes wrong, it may never end.
    std::thread watchdog([&]{
        std::unique_lock<std::mutex> lock(mutex);
        if( !cond.wait_for(lock, std::chrono::seconds(60), [&]{ return ended; })) {
            fprintf(stderr, "FAIL %s: does not end\n", name);
            fflush(stderr);
            std::_Exit(1);
        }
    });
    Sp child = make();
    std::atomic<bool> stop{false};
    std::atomic<long> num_snapshots{0};
    std::vector<std::thread> readers;
    for(int i = 0; i < 3; ++i)
        readers.emplace_back([&]{
            while( !stop) {
                Snapshot shot( *child);
                if(shot[ *child].m_x != 0) {
                    fprintf(stderr, "FAIL %s: a value nobody wrote\n", name);
                    fflush(stderr);
                    std::_Exit(1);
                }
                ++num_snapshots;
            }
        });
    long num_parents = 0;
    for(auto start = clock::now(); clock::now() - start < std::chrono::seconds(3); ++num_parents) {
        Sp parent = make();
        parent->insert(child);
        if(num_parents % 2)
            Snapshot( *parent).size();
        parent->release(child);
    }
    stop = true;
    for(auto &&th: readers)
        th.join();
    {
        std::lock_guard<std::mutex> lock(mutex);
        ended = true;
    }
    cond.notify_all();
    watchdog.join();
    printf("%s: %ld parents, %ld snapshots\n", name, num_parents, num_snapshots.load());
    if((num_parents < 100) || (num_snapshots < 100)) {
        fprintf(stderr, "FAIL %s: hardly anything happened\n", name);
        ++s_failures;
    }
}

int main(int argc, char **argv) {
    static void (*const tests[])() = {insert_after_write, release_twice, release_twice_in_turn, write_below_node_put_back,
        abandoned_release, put_back_missing, write_after_insert_online, insert_online_twice, insert_online_too_late, insert_online_into_two_parents,
        release_node_inserted_online, put_back_online, insert_online_into_two_parents_at_once, commit_node_inserted_online,
        release_unchanged_node_inserted_online, release_below_node_inserted_online,
        release_below_node_inserted_online_and_read,
        move_and_write, release_beside_hard_link, insert_listed_node, insert_cycle,
        insert_cycle_by_way_of_shared_node, insert_above_many_ways,
        snapshot_of_shared_nodes, release_shared_node_in_snapshot,
        release_beside_node_inserted_online, release_node_being_released, destroy_former_parent};
    //An argument picks one of them.
    for(int i = 0; i < int(sizeof(tests) / sizeof(tests[0])); ++i)
        if((argc < 2) || (atoi(argv[1]) == i))
            tests[i]();
    if(s_failures) {
        fprintf(stderr, "%d failure(s)\n", s_failures);
        fflush(stderr);
        std::_Exit(1); //s_leaked is not destructed.
    }
    printf("succeeded\n");
    return 0;
}
