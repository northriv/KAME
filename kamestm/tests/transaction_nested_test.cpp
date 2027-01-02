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
//! Transactions inside the closures of other ones.
//!
//! Two threads that nest two nodes in opposite orders used to stop for good as soon as
//! others wrote to the same nodes.  The inner transaction, with a start time of its own,
//! gave way to one of the others that was younger than the outer one, while that waited for
//! the outer one.  Now an inner transaction has the start time and the priority of the
//! outer one, once that has tagged a Linkage.  \sa Snapshot::inherit_stamp().
//!
//! White-box (-fno-access-control): the first part looks at stamps, and in the
//! end none may be left, nor a count of them.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <thread>
#include <vector>

class MyNode : public Transactional::Node<MyNode> {
public:
    struct Payload : public Transactional::Node<MyNode>::Payload {
        long m_x = 0;
    };
};
template class Transactional::Node<MyNode>;
using Snapshot = Transactional::Snapshot<MyNode>;
using Transaction = Transactional::Transaction<MyNode>;
using NC = Transactional::Node<MyNode>::NegotiationCounter;
using Transactional::Priority;
using Transactional::ScopedPriority;
using Sp = shared_ptr<MyNode>;
using Clock = std::chrono::steady_clock;

static Sp make() {return Sp(MyNode::create<MyNode>());}
static long value(const Sp &node) {return Snapshot( *node)[ *node].m_x;}
static bool tagged(const Sp &node) {return node->m_link->m_transaction_started_time != 0;}
static void busy(int us) {
    for(auto start = Clock::now(); Clock::now() - start < std::chrono::microseconds(us);) {}
}
static std::atomic<int> s_failures{0};
static void expect(const char *what, bool ok) {
    if( !ok) {
        printf("%s: FAILED\n", what);
        ++s_failures;
    }
}
static bool nothing_held() {
    auto &held = *Transactional::detail::s_held_tags;
    return !held[0].count && !held[1].count;
}
//! The threads of a test that stalls cannot be joined.
struct Watchdog {
    explicit Watchdog(const char *what) : m_thread([this, what] {
        for(auto start = Clock::now(); !m_done;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if(Clock::now() - start > std::chrono::seconds(60)) {
                printf("%s: FAILED, not ended after 60 s\n", what);
                fflush(stdout);
                std::_Exit(1);
            }
        }
    }) {}
    ~Watchdog() {
        m_done = true;
        m_thread.join();
    }
    std::atomic<bool> m_done{false};
    std::thread m_thread;
};

//! Which transaction has whose stamp, and who clears it.
static void stamps() {
    Sp a(make()), b(make());
    auto ms = [] {std::this_thread::sleep_for(std::chrono::milliseconds(1));};
    for(auto priority: {Priority::NORMAL, Priority::HIGHEST}) {
        ScopedPriority scope(priority);
        {
            Snapshot outer( *a);
            ms();
            Transaction inner( *b);
            inner.tag_as_contender(b->m_link);
            expect("not from a Snapshot without a tag", inner.m_started_time != outer.m_started_time);
        }
        Transaction outer( *a);
        const auto start = outer.m_started_time;
        ms();
        outer.tag_as_contender(a->m_link);
        {
            ScopedPriority other((priority == Priority::NORMAL) ? Priority::HIGHEST : Priority::LOWEST);
            Transaction inner( *b);
            inner.tag_as_contender(b->m_link);
            expect("start time and priority of the outer one", inner.m_started_time == start);
            expect("tag of the inner one", NC::signed_diff_us_packed(
                b->m_link->m_transaction_started_time, start) == 0);
            inner.tag_as_contender(a->m_link);
        }
        expect("the inner one clears its tag", !tagged(b));
        expect("but not that of the outer one", tagged(a));
        // The one that has begun first may well end first.
        auto next = std::make_unique<Transaction>( *b);
        next->tag_as_contender(b->m_link);
        { Transaction ended(std::move(outer)); }
        expect("cleared at the end", !tagged(a) && tagged(b));
        ms();
        {
            Transaction third( *a);
            third.tag_as_contender(a->m_link);
            expect("still the same start time", third.m_started_time == start);
        }
        next.reset();
        expect("nothing is left", !tagged(a) && !tagged(b) && nothing_held());
    }
    {
        ScopedPriority low(Priority::LOWEST);
        Transaction outer( *a);
        outer.tag_as_contender(a->m_link);
        ms();
        ScopedPriority normal(Priority::NORMAL);
        Transaction inner( *b);
        inner.tag_as_contender(b->m_link);
        expect("not from a low priority", inner.m_started_time != outer.m_started_time);
    }
    expect("nothing is left behind a low priority", !tagged(a) && !tagged(b) && nothing_held());
}

//! The inner one has started in the same microsecond as the outer one, of low priority, and
//! tags the same Linkage.  Until 2027-01-02 it took its own stamp for that of the outer one
//! and left it there.  As it never expires, nobody else could write to the node any more.
static void same_microsecond() {
    Sp a(make()), b(make());
    auto slot = [&] {return a->m_link->m_transaction_started_time.load();};
    for(auto priority: {Priority::HIGHEST, Priority::NORMAL}) {
        ScopedPriority low(Priority::LOWEST);
        Transaction outer( *b);
        outer.tag_as_contender(a->m_link);
        const auto start = outer.m_started_time;
        expect("tag of the outer one", NC::strip_kind(slot()) == start);
        {
            ScopedPriority scope(priority);
            Transaction inner( *make());
            inner.drop_tags_n_privilege();
            inner.m_started_time = NC::pack_stamp(NC::stamp_us(start), NC::my_tid_lo())
                | NC::prio_mask_for_current_priority();
            if(priority == Priority::NORMAL)
                inner.m_retries.count = KAME_STM_CLAIM_ALL_RETRIES; //only then it may.
            expect("over the tag of the outer one", inner.tag_as_contender(a->m_link));
            expect("tag of the inner one", NC::strip_kind(slot()) == inner.m_started_time);
        }
        expect("the inner one clears its tag", !tagged(a));
        outer.tag_as_contender(a->m_link);
        expect("the outer one is back", NC::strip_kind(slot()) == start);
    }
    expect("nothing is left after the same microsecond", !tagged(a) && !tagged(b) && nothing_held());
    //By the clock, whatever that gives.
    ScopedPriority low(Priority::LOWEST);
    for(int i = 0; i < 3000; ++i) {
        bool first = true;
        a->iterate_commit([&](Transaction &tr) {
            if(first) {
                ScopedPriority scope(Priority::HIGHEST);
                a->iterate_commit([&](Transaction &tr) {tr[ *a].m_x += 1;});
            }
            first = false;
            tr[ *a].m_x += 1;
        });
        if(tagged(a)) {
            expect("nothing is left by the clock", false);
            break;
        }
    }
}

//! A thread at HIGHEST, inside a NORMAL transaction: tag_as_contender() must not promise a
//! privilege that the stamp does not show to the others.
static void promised_privilege() {
    Sp a(make()), b(make());
    Transaction outer( *a);
    outer.tag_as_contender(a->m_link);
    ScopedPriority scope(Priority::HIGHEST);
    Transaction inner( *make());
    for(auto retries: {0, KAME_STM_CLAIM_ALL_RETRIES}) {
        inner.m_retries.count = retries;
        for(int i: {0, 1}) {
            (void)i;
            const bool promised = inner.tag_as_contender(b->m_link);
            expect("privilege as in the stamp", promised == NC::i_am_privileged_now(inner.m_started_time, b->m_link.get()));
            expect("privilege by retries only", promised == (retries != 0));
        }
    }
}

//! Two threads nest \a a and \a b in opposite orders, and two more write to them.
static void opposite_orders(int closure_us, int commits) {
    Watchdog watchdog("opposite orders");
    Sp root(make()), a(make()), b(make());
    root->insert(a);
    root->insert(b);
    std::atomic<int> running{2};
    std::atomic<long> written{0};
    std::vector<std::thread> threads;
    for(int i: {0, 1})
        threads.emplace_back([&, i] {
            const Sp &x = i ? b : a, &y = i ? a : b;
            for(int n = 0; n < commits; ++n) {
                x->iterate_commit([&](Transaction &tr) {
                    tr[ *x].m_x += 1;
                    busy(closure_us);
                    y->iterate_commit([&](Transaction &tr) {
                        tr[ *y].m_x += 1;
                        busy(closure_us / 4);
                    });
                    ++written; // also if the outer one has to be done again.
                    busy(closure_us);
                });
                ++written;
            }
            --running;
        });
    for(int i: {0, 1})
        threads.emplace_back([&, i] {
            const Sp &x = i ? b : a;
            while(running) {
                Transactional::ScopedWaitBudget budget(200);
                x->iterate_commit([&](Transaction &tr) {tr[ *x].m_x += 1;});
                ++written;
                busy(20);
            }
        });
    for(auto &thread: threads)
        thread.join();
    expect("no update is lost", value(a) + value(b) == written);
    expect("no tag is left", !tagged(root) && !tagged(a) && !tagged(b));
}

//! Up to four levels, each time in another order, on nodes with and without a parent in
//! common.  The outermost is NORMAL, as in what the README guarantees.
struct RandomNesting {
    static constexpr int TOPS = 5, LEAVES = 3;
    Sp root = make(), top[TOPS], leaf[TOPS][LEAVES];
    std::atomic<long> written{0};
    RandomNesting() {
        for(int i = 0; i < TOPS; ++i) {
            top[i] = make();
            for(auto &x: leaf[i])
                top[i]->insert(x = make());
            if(i < 2)
                root->insert(top[i]);
        }
    }
    void nest(std::mt19937 &random, unsigned used, int depth) {
        int i;
        do {
            i = random() % TOPS;
        } while(used & (1u << i));
        used |= 1u << i;
        static constexpr Priority priorities[] = {
            Priority::NORMAL, Priority::HIGHEST, Priority::SCRIPTING, Priority::LOWEST};
        ScopedPriority priority(priorities[depth ? random() % 4 : 0]);
        if(depth && (random() % 4 == 0)) {
            expect("children in a Snapshot inside", Snapshot( *top[i]).size() == LEAVES);
            return;
        }
        const Sp &x = (random() % 2) ? top[i] : leaf[i][random() % LEAVES];
        x->iterate_commit([&](Transaction &tr) {
            tr[ *x].m_x += 1;
            if((depth < 3) && (random() % 3))
                nest(random, used, depth + 1);
        });
        ++written;
    }
    void run(int num_threads, int commits) {
        Watchdog watchdog("random orders");
        std::vector<std::thread> threads;
        for(int i = 0; i < num_threads; ++i)
            threads.emplace_back([&, i] {
                std::mt19937 random(i + 1);
                for(int n = 0; n < commits; ++n)
                    nest(random, 0, 0);
                expect("no count is left", nothing_held());
            });
        for(auto &thread: threads)
            thread.join();
        long sum = 0;
        bool left = tagged(root);
        for(int i = 0; i < TOPS; ++i) {
            sum += value(top[i]);
            left = left || tagged(top[i]);
            for(auto &x: leaf[i]) {
                sum += value(x);
                left = left || tagged(x);
            }
        }
        expect("no update is lost in random orders", sum == written);
        expect("no tag is left in random orders", !left);
    }
};

int main() {
    stamps();
    same_microsecond();
    promised_privilege();
    opposite_orders(0, 2000);
    opposite_orders(50, 1000);
    opposite_orders(500, 100);
    RandomNesting().run(4, 3000);
#if (KAME_STM_MIN_RUNNERS != 0) || (KAME_STM_MAX_RUNNERS != 0)
    expect("nobody is counted as privileged", !Transactional::s_num_privileged_threads);
#endif
    printf(s_failures ? "failed\n" : "succeeded\n");
    return s_failures ? 1 : 0;
}
