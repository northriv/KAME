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
//! (A)-(D) found on 2026-12-24 while the Lean model of insert() and release() was
//! written.  In the model with these four fixed, it is proved that no update is
//! lost and that every Snapshot is the tree at one moment.  The model leaves out
//! online insertion, which only the scenarios below cover; they found (E).
//! (F) was found on 2026-12-25 while the model of hard links was written, which
//! has it fixed; one thread is enough for it.
//!
//! (B)-(E) need another thread at one point inside the library.  Every
//! allocation of the thread under test is such a point here: a scenario runs
//! once for each of them, and at that allocation operator new runs the other
//! thread from start to end.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include "xthread.cpp"
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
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
void *operator new(std::size_t size) {
    maybe_cut_in();
    if(void *p = std::malloc(size ? size : 1))
        return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept {std::free(p);}
void operator delete(void *p, std::size_t) noexcept {std::free(p);}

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
//! A node inserted online loses a child in the same transaction.
static void release_below_node_inserted_online() {
    sweep("release below a node just inserted online", [](Run &run) {
        Sp root = run.node(), parent = run.node(), added = run.node(), child = run.node();
        root->insert(parent);
        added->insert(child);
        add(child, 1);
        run([&]{
            root->iterate_commit_if([&](Transaction &tr) -> bool {
                if( !parent->insert(tr, added, true))
                    return false;
                tr[ *child].m_x += 10;
                return added->release(tr, child); });
        }, [&]{ add(child, 100); });
        run.expect("child", value(child, child), s_fired ? 111 : 11);
        run.expect_all("added", added, {root, parent}, 0);
        run.expect("child from root", value(root, child), NOT_FOUND);
    });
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

int main(int argc, char **argv) {
    static void (*const tests[])() = {insert_after_write, release_twice, release_twice_in_turn, write_below_node_put_back,
        abandoned_release, put_back_missing, write_after_insert_online, insert_online_twice, release_below_node_inserted_online, move_and_write,
        release_beside_hard_link, insert_listed_node, insert_cycle};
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
