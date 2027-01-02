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
//! insert() by several transactions at the same time that would make a cycle together:
//! one of them has to be thrown out, and all others have to be committed.
//!
//! (1) Another thread cuts in at every allocation of an insert(), and inserts the other way
//!     round.  It has to come to its end while the first one stands still.
//! (2) A node is moved while somebody, standing still, inserts a leaf below it.  Both succeed.
//! (3) A transaction inside another one, on the same thread.
//! (4) Two transactions side by side on one thread, committed in either order.
//! (5) Things that one transaction does: several insertions into one node, below a node just
//!     inserted, a node inserted and released and then the other way round, a node changed and
//!     released, whose list only this transaction knows then.
//! (6) A Transaction that is moved, that fails, or whose closure throws.
//! (7) Threads side by side, two to four in a ring.
//! (8) Threads that insert, release, and write at random.
//! (9) A value that is written while the number of its node is raised.
//! (10) One thread alone: no transaction makes itself fail for ever, by what raiseNumber() does
//!     to nodes that are in its tree and also below one that is not.
//! (11) An insert() that throws, and whose exception is caught: the transaction goes on, and is
//!     committed without that insertion, which does not stand in the way of another one.
//!
//! After each of them, the number of each child is larger than that of its parent
//! (Packet::m_number), which excludes a cycle.  White-box (-fno-access-control).

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include "xthread.cpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

static thread_local long stl_countdown = 0; //0: nobody cuts in.
static std::function<void()> s_cut_in;
static bool s_fired;
static const char *s_name = ""; //of the scenario now, for what never ends.
static long s_variant = 0, s_at = 0;
//! What never ends allocates for ever: it fails here instead of hanging.
static thread_local long stl_allocations_left = 0; //0: no limit.
void *operator new(std::size_t size) {
    if(stl_countdown && !--stl_countdown) {
        s_fired = true;
        std::thread([]{
            //The thread under test does not move meanwhile: no use giving way to it.
            Transactional::ScopedWaitBudget never_wait(0);
            stl_allocations_left = 1000000;
            s_cut_in();
        }).join();
    }
    if(stl_allocations_left && !--stl_allocations_left) {
        fprintf(stderr, "FAIL %s (variant %lx), place %ld: does not end\n", s_name, s_variant, s_at);
        if(getenv("ABORT"))
            std::abort();
        std::_Exit(1);
    }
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
using SingleTransaction = Transactional::SingleTransaction<LongNode, LongNode>;
using Sp = shared_ptr<LongNode>;

static int s_failures = 0;
static std::vector<Sp> s_leaked; //with a cycle, ~Node() might never end.

struct Run {
    const char *name;
    long at, variant;
    std::vector<Sp> nodes;
    bool ok = true;
    Sp node() {
        s_name = name; s_variant = variant; s_at = at;
        nodes.push_back(Sp(LongNode::create<LongNode>()));
        return nodes.back();
    }
    //! Nodes one below the other.
    std::vector<Sp> chain(int n) {
        std::vector<Sp> x;
        for(int i = 0; i < n; ++i) {
            x.push_back(node());
            if(i)
                x[i - 1]->insert(x[i]);
        }
        return x;
    }
    void expect(const char *what, long got, long expected) {
        if(got == expected)
            return;
        if(ok)
            fprintf(stderr, "FAIL %s (variant %lx), place %ld:", name, variant, at);
        fprintf(stderr, " %s = %ld (%ld)", what, got, expected);
        ok = false;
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
        for(auto &&x: nodes) {
            Snapshot shot( *x, false);
            if( !shot.size())
                continue;
            for(auto &&child: *shot.list())
                expect("child with a smaller number", Snapshot( *child, false).m_packet->m_number <= shot.m_packet->m_number, 0);
        }
        if(ok)
            return;
        fprintf(stderr, "\n");
        ++s_failures;
        for(auto &&x: nodes)
            s_leaked.push_back(x);
    }
};
template <class F>
static long sweep(const char *name, long variant, F &&scenario) {
    for(long at = 1;; ++at) {
        Run run{name, at, variant, {}};
        scenario(run);
        if( !s_fired)
            return at - 1;
    }
}
enum Result {FAILED = 0, COMMITTED = 1, THROWN = 2};
//! \return COMMITTED or THROWN.
static Result insert(const Sp &root, const Sp &parent, const Sp &child, bool online) {
    try {
        root->iterate_commit_if([&](Transaction &tr) -> bool { return parent->insert(tr, child, online); });
    }
    catch (const std::invalid_argument &) {
        return THROWN;
    }
    return COMMITTED;
}
static int children(const Sp &x) {
    Snapshot shot( *x);
    return shot.size();
}

//! (1)
static void other_way_round() {
    long places = 0, runs = 0;
    for(long v = 0; v < 2 * 2 * 3 * 3 * 2 * 2; ++v) {
        bool online[2] = {bool(v & 1), bool(v & 2)};
        int root[2] = {int(v / 4 % 3), int(v / 12 % 3)}; //0: the parent; 1: one above it; 2: beside the ring.
        bool bundled = v / 36 % 2;
        int depth = 1 + v / 72 % 2; //of the parent of the other one below the child.
        places += sweep("the other way round", v, [&](Run &run) {
            std::vector<Sp> down[2] = {run.chain(depth + 1), run.chain(depth + 1)};
            Sp roots[2];
            for(int i = 0; i < 2; ++i) {
                auto &above = down[1 - i]; //of the parent i.
                roots[i] = above[(root[i] == 1) ? depth - 1 : depth];
                if(root[i] == 2) {
                    roots[i] = run.node();
                    roots[i]->insert(above[depth]);
                }
            }
            if(bundled) {
                for(auto &&x: run.nodes)
                    children(x);
            }
            Result r[2];
            auto go = [&](int i) { r[i] = insert(roots[i], down[1 - i][depth], down[i][0], online[i]); };
            run([&]{ go(0); }, [&]{ go(1); });
            if( !s_fired)
                go(1);
            run.expect("thrown out", (r[0] == THROWN) + (r[1] == THROWN), 1);
            run.expect("committed", (r[0] == COMMITTED) + (r[1] == COMMITTED), 1);
            if(run.ok) {
                for(auto &&x: run.nodes)
                    children(x);
            }
            ++runs;
        });
    }
    printf("(1) the other way round: %ld places\n", places);
    if(places < 1000)
        ++s_failures;
}
//! (2)
static void move_while_inserted_below() {
    long places = 0;
    for(long v = 0; v < 2 * 2 * 2 * 2; ++v) {
        bool online = v & 1, online_leaf = v & 2, mover_first = v & 4, from_above = v & 8;
        places += sweep("move", v, [&](Run &run) {
            Sp root = run.node(), a = run.node(), b = run.node();
            root->insert(a);
            root->insert(b);
            auto moved = run.chain(3);
            a->insert(moved[0]);
            children(root);
            Sp leaf = run.node();
            int attempts = 0;
            auto move = [&]{
                root->iterate_commit_if([&](Transaction &tr) -> bool {
                    ++attempts;
                    return a->release(tr, moved[0]) && b->insert(tr, moved[0], online);
                });
            };
            Result r = FAILED;
            auto add = [&]{ r = insert(from_above ? moved[0] : moved[2], moved[2], leaf, online_leaf); };
            if(mover_first)
                run(move, add);
            else
                run(add, move);
            if( !s_fired) {
                if(mover_first) add(); else move();
            }
            run.expect("added", r, COMMITTED);
            run.expect("children of a", children(a), 0);
            run.expect("children of b", children(b), 1);
            run.expect("children of the last", children(moved[2]), 1);
            Snapshot shot( *root);
            run.expect("leaf", shot.at( *leaf).m_x, 0);
            run.expect("too many attempts", attempts > 4, 0);
        });
    }
    printf("(2) moved while a leaf is inserted below: %ld places\n", places);
}
//! (3)
static void nested() {
    for(long v = 0; v < 2 * 2 * 2 * 2 * 2; ++v) {
        Run run{"nested", 0, v, {}};
        bool online = v & 1, online_inner = v & 2, cycle = v & 4, inner_first = v & 8, from_above = v & 16;
        // outer: d below q.  inner: c below p.  q is below c, and p below d if there is to be a cycle.
        auto c = run.chain(2), d = run.chain(2);
        Sp q = c[1], p = cycle ? d[1] : run.node();
        Sp root = q, inner_root = p;
        if(from_above) {
            root = run.node(), inner_root = run.node();
            root->insert(q);
            inner_root->insert(p);
        }
        int attempts = 0;
        Result outer = COMMITTED, inner = FAILED;
        stl_allocations_left = 1000000;
        try {
            root->iterate_commit_if([&](Transaction &tr) -> bool {
                ++attempts;
                if( !inner_first && !q->insert(tr, d[0], online))
                    return false;
                //Not again and again: q may be below c[0], and a Snapshot of p then bundles it
                //anew, so that the outer one would never end.
                if(attempts <= 3) {
                    if(children(p))
                        p->release(c[0]);
                    inner = insert(inner_root, p, c[0], online_inner);
                }
                return !inner_first || q->insert(tr, d[0], online);
            });
        }
        catch (const std::invalid_argument &) {
            outer = THROWN;
        }
        stl_allocations_left = 0;
        run.expect("outer", outer, cycle ? THROWN : COMMITTED);
        run.expect("inner", inner, COMMITTED);
        run.expect("too many attempts", attempts > 5, 0);
        if(run.ok) {
            for(auto &&x: run.nodes)
                children(x);
        }
    }
    printf("(3) nested\n");
}
//! (4)
static void side_by_side() {
    for(long v = 0; v < 2 * 2 * 2 * 3; ++v) {
        Run run{"side by side", 0, v, {}};
        bool online[2] = {bool(v & 1), bool(v & 2)};
        int first = (v & 4) ? 1 : 0;
        int depth = 1 + v / 8;
        std::vector<Sp> down[2] = {run.chain(depth + 1), run.chain(depth + 1)};
        for(auto &&x: run.nodes)
            children(x);
        int committed = 0;
        {
            Transaction tr0( *down[1][depth]), tr1( *down[0][depth]);
            Transaction *trs[2] = {&tr0, &tr1};
            for(int i = 0; i < 2; ++i)
                down[1 - i][depth]->insert( *trs[i], down[i][0], online[i]);
            for(int i: {first, 1 - first})
                committed += trs[i]->commit();
        }
        run.expect("both committed", committed > 1, 0);
        if(run.ok) {
            for(auto &&x: run.nodes)
                children(x);
        }
    }
    printf("(4) side by side\n");
}
//! (5)
static void in_one_transaction() {
    for(long v = 0; v < 2 * 2 * 6; ++v) {
        Run run{"in one transaction", 0, v, {}};
        bool online = v & 1, bundled = v & 2;
        int what = v / 4;
        Sp root = run.node(), a = run.node(), b = run.node();
        root->insert(a);
        root->insert(b);
        std::vector<Sp> x;
        if(what < 5)
            x = run.chain(3);
        else {
            //All are below the root as well.
            for(int i = 0; i < 3; ++i) {
                x.push_back(run.node());
                root->insert(x[i]);
            }
            x[0]->insert(x[1]);
            x[0]->insert(x[2]);
        }
        if(bundled)
            for(auto &&n: run.nodes)
                children(n);
        int attempts = 0, thrown = 0;
        stl_allocations_left = 1000000;
        root->iterate_commit_if([&](Transaction &tr) -> bool {
            ++attempts;
            auto throws = [&](const Sp &parent, const Sp &child) {
                try {
                    parent->insert(tr, child, online);
                }
                catch (const std::invalid_argument &) {
                    ++thrown;
                }
            };
            switch(what) {
            case 0: //several into one node
                return a->insert(tr, x[0], online) && a->insert(tr, b, online) && b->insert(tr, x[2], online);
            case 1: //below a node just inserted.  And back, which would be a cycle.
                if( !a->insert(tr, x[0], true) || !x[1]->insert(tr, b, online))
                    return false;
                throws(b, a);
                throws(b, x[0]);
                return thrown == 2 * attempts;
            case 2: //there and back
                return a->insert(tr, b, online) && a->release(tr, b) && b->insert(tr, a, online);
            case 3: //the same, by two transactions, one inside the other
                if( !a->insert(tr, x[0], online))
                    return false;
                if( !children(x[2]))
                    insert(x[2], x[2], run.node(), online);
                return true;
            case 5: //x[1] has x[2] now, but is not below x[0] any more: only below the root.
                if( !x[1]->insert(tr, x[2], online) || !x[0]->release(tr, x[1]))
                    return false;
                throws(x[2], x[1]);
                return thrown == attempts;
            default: //another insertion goes on after one that has thrown
                throws(x[2], x[0]);
                return a->insert(tr, x[0], online);
            }
        });
        stl_allocations_left = 0;
        run.expect("too many attempts", attempts > 2, 0);
        for(auto &&n: run.nodes)
            children(n);
    }
    printf("(5) in one transaction\n");
}
//! (5) b - c - a, or with more nodes between a and c.  One transaction takes a out of c, and
//! puts b below a.  This needs b in the tree of the transaction.  In two it works anyway.
static void turned_around() {
    for(long v = 0; v < 2 * 2 * 2 * 2; ++v) {
        Run run{"turned around", 0, v, {}};
        bool online = v & 1, b_in_tree = v & 2, bundled = v & 4, more = v & 8;
        Sp root = run.node(), b = run.node(), c = run.node(), leaf = run.node(), a = run.node();
        //root has the packet of a, so that a is still accessible after the release():
        //it is inserted there first, and is the youngest, so that nothing raises its number.
        root->insert(a);
        if(b_in_tree)
            root->insert(b);
        root->insert(c);
        b->insert(c);
        if(more)
            c->insert(leaf);
        c->insert(a);
        if(bundled)
            children(root);
        Result r = COMMITTED;
        try {
            root->iterate_commit_if([&](Transaction &tr) -> bool {
                return c->release(tr, a) && a->insert(tr, b, online);
            });
        }
        catch (const std::invalid_argument &) {
            r = THROWN;
        }
        run.expect("result", r, b_in_tree ? COMMITTED : THROWN);
        run.expect("children of c", children(c), more + (r == THROWN));
        if(r == THROWN) {
            c->release(a);
            run.expect("in two", insert(a, a, b, online), COMMITTED);
        }
        run.expect("children of a", children(a), 1);
        run.expect("the other way", insert(c, c, a, online), THROWN);
    }
    printf("(5) turned around\n");
}
//! (6)
static void ends_otherwise() {
    for(long v = 0; v < 2 * 6; ++v) {
        Run run{"ends otherwise", 0, v, {}};
        bool online = v & 1;
        Sp root = run.node(), parent = run.node();
        root->insert(parent);
        auto x = run.chain(2);
        {
            Transaction tr( *root);
            parent->insert(tr, x[0], online);
            switch(v / 2) {
            case 0:
                break;
            case 1:
                {
                    Transaction moved(std::move(tr));
                    run.expect("moved", moved.commit(), 1);
                }
                break;
            case 2:
                parent->iterate_commit([&](Transaction &tr2){ tr2[ *parent].m_x = 1; });
                run.expect("commit", tr.commit(), 0);
                break;
            case 3:
                parent->iterate_commit([&](Transaction &tr2){ tr2[ *parent].m_x = 1; });
                run.expect("commitOrNext", tr.commitOrNext(), 0);
                break;
            case 4:
                run.expect("commit", tr.commit(), 1);
                break;
            case 5:
                try {
                    root->iterate_commit_if([&](Transaction &tr2) -> bool {
                        root->insert(tr2, x[1], online);
                        throw 1;
                    });
                }
                catch (int) {}
                break;
            }
        }
        for(auto &&n: run.nodes)
            children(n);
    }
    printf("(6) moved, failed, or thrown\n");
}
//! (7)
static void ring(int n, int rounds) {
    std::atomic<int> gate{0}, done{0}, committed{0};
    std::vector<Sp> parents(n), childs(n), roots(n);
    std::vector<std::thread> threads;
    for(int me = 0; me < n; ++me) {
        threads.emplace_back([&, me]{
            std::minstd_rand rnd(me + 1);
            for(int r = 1; r <= rounds; ++r) {
                while(gate < r)
                    std::this_thread::yield();
                committed += (insert(roots[me], parents[me], childs[me], rnd() / 7 % 2) == COMMITTED);
                ++done;
            }
        });
    }
    for(int r = 1; r <= rounds; ++r) {
        Run run{"ring", r, n, {}};
        int depth = r % 3;
        for(int i = 0; i < n; ++i) {
            auto down = run.chain(depth + 1);
            childs[i] = down[0];
            parents[(i + 1) % n] = down[depth];
            roots[(i + 1) % n] = down[(depth && (r / 3 % 2)) ? depth - 1 : depth];
        }
        if(r / 6 % 2)
            for(auto &&x: run.nodes)
                children(x);
        committed = 0;
        done = 0;
        gate = r;
        while(done < n)
            std::this_thread::yield();
        run.expect("committed", committed, n - 1);
        if(run.ok) {
            for(auto &&x: run.nodes)
                children(x);
        }
    }
    for(auto &&t: threads)
        t.join();
    printf("(7) %d threads in a ring: %d rounds\n", n, rounds);
}
static void write_single(const Sp &x) {
    for(SingleTransaction tr( *x);; ++tr) {
        ++tr[ *x].m_x;
        if(tr.commit())
            break;
    }
}
//! (9) p gets c, which is older, while c is being written.  Until 2026-12-29 the write put the
//! old number of c back, and x, below c, could then get p.
static void write_while_raised() {
    for(long v = 0; v < 2 * 2 * 2; ++v) {
        Run run{"written while raised", 0, v, {}};
        bool online = v & 1, single = v & 2, has_child = v & 4;
        Sp c = run.node(), x = run.node(), p = run.node();
        if(has_child)
            c->insert(x);
        bool committed;
        if(single) {
            SingleTransaction tr( *c);
            tr[ *c].m_x = 7;
            insert(p, p, c, online);
            committed = tr.commit();
        }
        else {
            Transaction tr( *c);
            tr[ *c].m_x = 7;
            insert(p, p, c, online);
            committed = tr.commit();
        }
        run.expect("written", committed, single);
        run.expect("value", Snapshot( *c)[ *c].m_x, single ? 7 : 0);
        if( !has_child)
            run.expect("x into c", insert(c, c, x, online), COMMITTED);
        run.expect("p into x", insert(x, x, p, online), THROWN);
    }
    //Side by side.
    for(long round = 0; round < 1000; ++round) {
        Run run{"written while raised, two threads", round, 0, {}};
        Sp c = run.node(), x = run.node(), p = run.node();
        std::atomic<bool> go{false};
        std::thread writer([&]{
            while( !go);
            for(int i = 0; i < 6; ++i)
                write_single(c);
        });
        go = true;
        insert(p, p, c, false);
        writer.join();
        run.expect("value", Snapshot( *c)[ *c].m_x, 6);
        run.expect("x into c", insert(c, c, x, false), COMMITTED);
        run.expect("p into x", insert(x, x, p, false), THROWN);
    }
    printf("(9) written while raised\n");
}
//! (8)
static void at_random(int num_threads, int num_nodes, int rounds) {
    std::mt19937 rnd(num_nodes);
    std::atomic<long> inserted{0}, thrown{0};
    for(int r = 0; r < rounds; ++r) {
        Run run{"at random", r, num_nodes, {}};
        while((int)run.nodes.size() < num_nodes)
            run.node();
        std::shuffle(run.nodes.begin(), run.nodes.end(), rnd); //which is the older does not matter.
        std::vector<std::thread> threads;
        for(int i = 0; i < num_threads; ++i) {
            threads.emplace_back([&, seed = rnd()]{
                std::mt19937 rnd(seed);
                for(int n = 0; n < 40; ++n) {
                    auto &parent = run.nodes[rnd() % num_nodes], &child = run.nodes[rnd() % num_nodes];
                    switch(rnd() % 12) {
                    case 0:
                        children(parent);
                        break;
                    case 8: case 9:
                        write_single(parent);
                        break;
                    case 10: case 11:
                        parent->iterate_commit([&](Transaction &tr) { ++tr[ *parent].m_x; });
                        break;
                    case 1: case 2:
                        parent->iterate_commit_if([&](Transaction &tr) -> bool {
                            return !tr.size() || (std::find(tr.list()->begin(), tr.list()->end(), child) == tr.list()->end())
                                || parent->release(tr, child);
                        });
                        break;
                    default:
                        ++((insert(parent, parent, child, rnd() % 2) == COMMITTED) ? inserted : thrown);
                    }
                }
            });
        }
        for(auto &&t: threads)
            t.join();
    }
    printf("(8) %d threads at random, %d nodes: %ld inserted, %ld thrown\n", num_threads, num_nodes, (long)inserted, (long)thrown);
}

//! Runs once \a ops ("+1>2 -1>2": 2 is inserted into 1, and released) on node 0.
//! \a order: that in which the nodes are made, hence that of their numbers.
//! \return Number of attempts, or -1 for std::invalid_argument.
static int attempts(long variant, const char *order, const char *edges, const char *ops) {
    Run run{"alone", 0, variant};
    std::vector<Sp> x(strlen(order));
    for(const char *p = order; *p; ++p)
        x[ *p - '0'] = run.node();
    auto each = [](const char *p, auto &&f) {
        for(; *p; p += p[4] ? 5 : 4)
            if( !f( *p == '+', p[1] - '0', p[3] - '0'))
                return false;
        return true;
    };
    each(edges, [&](bool, int a, int b) {x[a]->insert(x[b]); return true;});
    int n = 1;
    try {
        for(Transaction tr( *x[0]);; ++tr, ++n) {
            if(each(ops, [&](bool ins, int a, int b) {return ins ? x[a]->insert(tr, x[b]) : x[a]->release(tr, x[b]);}) && tr.commit())
                break;
            if(n >= 20) {
                run.expect("attempts", n, 0);
                break;
            }
        }
    }
    catch(std::invalid_argument &) {
        return -1;
    }
    catch(std::exception &e) {
        fprintf(stderr, "%s ", e.what());
        run.expect("exception at attempt", n, 0);
    }
    return n;
}
static void alone() {
    //4 is below 1, and below 2 and 3, which are not in the tree: a transaction there takes 4 away.
    int n = attempts(0, "032415", "+0>1 +0>5 +1>4 +2>3 +3>4", "+1>2 +5>1");
    if(n < 1) {
        fprintf(stderr, "FAIL alone (variant 0): exception\n");
        ++s_failures;
    }
    //The new parent, or a node above it, is below the node, for the others: each attempt would
    //raise the number that the next one starts from.
    const char *back[][3] = {
        {"012345", "+0>3 +0>4 +0>2 +1>2 +2>3", "-2>3 +3>4 +4>1"}, //1 > 2 > 3, and then 3 > 4 > 1.
        {"013245", "+0>4 +0>1 +0>2 +4>3", "+3>2 -3>2 -4>3 +2>3"}, //3 > 2 only for a moment.
        {"01234", "+0>1 +0>2 +0>3 +4>1", "+3>4 +1>2 -1>2 +2>3"}, //the way from 4 back to 3 ends with 2 > 3, inserted last.
        {"34120", "+0>1 +0>2 +3>1 +4>2", "+1>4 +2>3"}, //1 > 4 > 2, and then 2 > 3 > 1.  Nothing is released.
    };
    for(int i = 0; i < 4; ++i) {
        n = attempts(i + 1, back[i][0], back[i][1], back[i][2]);
        if(n != -1) {
            fprintf(stderr, "FAIL alone (variant %x): %d attempts, no exception\n", i + 1, n);
            ++s_failures;
        }
    }
}

//! 3 is released from 2, 2 is inserted into 1 and leaves the tree, and then 1 is to be inserted into 3.
//! The others still see 2 > 3, so that raiseNumber() throws at 2, on its way down from 1.
static void caught() {
    Run run{"caught", 0, 0};
    std::vector<Sp> x;
    for(int i = 0; i < 4; ++i)
        x.push_back(run.node());
    x[0]->insert(x[3]); x[0]->insert(x[1]); x[0]->insert(x[2]); x[2]->insert(x[3]);
    int thrown = 0;
    x[0]->iterate_commit_if([&](Transaction &tr) -> bool {
        thrown = 0;
        if( !x[2]->release(tr, x[3]) || !x[1]->insert(tr, x[2]) || !x[0]->release(tr, x[2]))
            return false;
        try {
            return x[3]->insert(tr, x[1]);
        }
        catch(std::invalid_argument &) {
            ++thrown;
        }
        return true;
    });
    run.expect("exceptions", thrown, 1);
    run.expect("children of 1", children(x[1]), 1);
    run.expect("children of 3", children(x[3]), 0);
    //The other way round is a cycle, also for those who go by the numbers.
    try {
        x[2]->insert(x[1]);
        run.expect("cycle", 1, 0);
        s_leaked.insert(s_leaked.end(), x.begin(), x.end());
    }
    catch(std::invalid_argument &) {}
}

//! 3 > 4, 0 > 3, and 1 > 2, where 2 is not in the tree of the transaction: 3 cannot be inserted
//! into 2, and this throws.  Then 1 is inserted into 4.  It would be a cycle only with 2 > 3.
static void caught_then_another() {
    Run run{"caught, then another", 0, 0};
    std::vector<Sp> x(5);
    for(int i: {1, 2, 0, 3, 4}) //1 is to be raised above 4.
        x[i] = run.node();
    x[3]->insert(x[4]); x[1]->insert(x[2]); x[0]->insert(x[3]);
    int thrown = 0, attempts = 0;
    bool committed = false;
    try {
        x[0]->iterate_commit_if([&](Transaction &tr) -> bool {
            thrown = 0;
            if(++attempts > 100)
                throw std::runtime_error("does not end");
            try {
                x[2]->insert(tr, x[3]);
            }
            catch(LongNode::NodeNotFoundError &) {
                ++thrown;
            }
            return x[4]->insert(tr, x[1]);
        });
        committed = true;
    }
    catch(std::exception &) {}
    run.expect("exceptions", thrown, 1);
    run.expect("committed", committed, 1);
    run.expect("children of 4", children(x[4]), 1);
    run.expect("children of 2", children(x[2]), 0);
}

int main(int argc, char **argv) {
    int rounds = (argc > 1) ? atoi(argv[1]) : 2000;
    other_way_round();
    move_while_inserted_below();
    nested();
    side_by_side();
    in_one_transaction();
    turned_around();
    ends_otherwise();
    alone();
    caught();
    caught_then_another();
    if( !s_failures)
        for(int n = 2; n <= 4; ++n)
            ring(n, rounds);
    if( !s_failures)
        write_while_raised();
    if( !s_failures) {
        at_random(3, 3, rounds / 10);
        at_random(4, 8, rounds / 20);
    }
    if(s_failures) {
        fprintf(stderr, "transaction_insert_cycle_test: %d failures\n", s_failures);
        fflush(stderr);
        std::_Exit(1);
    }
    printf("transaction_insert_cycle_test: OK\n");
    return 0;
}
