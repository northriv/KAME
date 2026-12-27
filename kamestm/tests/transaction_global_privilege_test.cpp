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
//! Regression test for the global privilege slot (KAME_PER_LINKAGE_PRIVILEGE=0, see
//! CMakeLists.txt), where one transaction at a time has privilege.
//!
//! The transaction that took the slot has to give it back.  Until 2026-12-27 it could forget
//! that it had it: _negotiate_internal() looked for privileged stamps on the linkages, which
//! this mode does not use, and gave up the privilege before a sleep without the slot.  The
//! slot then named a transaction that had ended, and the others waited for it.
//!
//! White-box (-fno-access-control): privilege cannot be had at will, so it is planted.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#if KAME_PER_LINKAGE_PRIVILEGE
    #error "this test is about KAME_PER_LINKAGE_PRIVILEGE=0"
#endif

class MyNode : public Transactional::Node<MyNode> {
public:
    struct Payload : public Transactional::Node<MyNode>::Payload {
        long m_x = 0;
    };
};
using Tr = Transactional::Transaction<MyNode>;
using Snapshot = Transactional::Snapshot<MyNode>;
using NC = Transactional::Node<MyNode>::NegotiationCounter;
using Clock = std::chrono::steady_clock;

static int s_failures = 0;
static void check(bool ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    fflush(stdout);
    if( !ok) ++s_failures;
}
static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static bool has_slot(const Tr &tr) {
    return NC::s_privileged_tidstamp.load() == tr.m_started_time;
}
//! As the livelock probe does, once it has fired.
static void take_privilege(Tr &tr) {
    tr.tag_as_contender(tr.m_packet->node().m_link); //a plain stamp.
    NC::s_privileged_tidstamp.store(tr.m_started_time);
    tr.m_registered_privileged = true;
    NC::add_priv_count_slot();
}

int main() {
    const uint16_t foreign_tid = 0x7ee1; // != any live ProcessCounter id
    shared_ptr<MyNode> root(MyNode::create<MyNode>()), other(MyNode::create<MyNode>());
    shared_ptr<MyNode> child(MyNode::create<MyNode>());
    root->insert(child);
    auto &slot = other->m_link->m_transaction_started_time;

    printf("a younger transaction has tagged the next node\n");
    {
        Tr tr( *root);
        take_privilege(tr);
        slot.store(NC::pack_stamp(NC::stamp_us(tr.m_started_time) + 1000, foreign_tid));
        {
            Transactional::ScopedNegotiateLinkage<MyNode> scope(other->m_link, tr, 1);
        }
        check(tr.m_registered_privileged && has_slot(tr), "the privilege stays");
        slot.store(0);
    }
    check( !NC::s_privileged_tidstamp.load(), "the slot is given back in the end");

    printf("an older transaction has tagged the next node, and then has privilege, too\n");
    {
        Tr tr( *root);
        take_privilege(tr);
        const auto older = NC::pack_stamp(NC::stamp_us(tr.m_started_time) - 1000, foreign_tid);
        slot.store(older);
        std::atomic<bool> seen{false};
        std::thread th([&]{ //that transaction.
            for(auto start = Clock::now(); ms_since(start) < 3000; std::this_thread::yield()) {
                NC::cnt_t empty = 0;
                if(NC::s_privileged_tidstamp.compare_exchange_strong(empty, older)) {
                    seen = true;
                    NC::release_privileged_tidstamp(older);
                    break;
                }
            }
            slot.store(0);
        });
        for(auto start = Clock::now(); !seen && (ms_since(start) < 2000);)
            Transactional::ScopedNegotiateLinkage<MyNode> scope(other->m_link, tr, 1);
        check(seen, "the slot is free while the transaction waits for the older one");
        check(tr.m_registered_privileged == has_slot(tr), "it knows whether it has privilege");
        th.join();
    }
    check( !NC::s_privileged_tidstamp.load(), "the slot is empty in the end");

    printf("another transaction has taken the slot over\n");
    {
        Tr tr( *root);
        take_privilege(tr);
        const auto older = NC::pack_stamp(NC::stamp_us(tr.m_started_time) - 100000, foreign_tid);
        NC::s_privileged_tidstamp.store(older);
        slot.store(NC::pack_stamp(NC::stamp_us(tr.m_started_time) + 1000, foreign_tid + 1));
        {
            Transactional::ScopedNegotiateLinkage<MyNode> scope(other->m_link, tr, 1);
        }
        check( !tr.m_registered_privileged, "the first one notices");
        slot.store(0);
        tr.drop_tags_n_privilege();
        check(NC::s_privileged_tidstamp.load() == older, "and leaves the slot to the other");
        NC::s_privileged_tidstamp.store(0);
    }

    printf("threads\n");
    std::atomic<bool> quit{false};
    std::atomic<int> running{0};
    std::atomic<long> added{0};
    std::vector<shared_ptr<MyNode>> children{child};
    for(int i = 0; i < 3; ++i) {
        children.emplace_back(MyNode::create<MyNode>());
        root->insert(children.back());
    }
    std::vector<std::thread> threads;
    for(int t = 0; t < 6; ++t) {
        ++running;
        threads.emplace_back([&, t]{
            for(long k = 0; !quit; ++k) {
                if(t % 3 == 0) {
                    root->iterate_commit([&](Tr &tr){
                        for(auto &&x: children)
                            tr[ *x].m_x += 1;
                        for(auto start = Clock::now(); ms_since(start) < 0.3;) {}
                    });
                    added += (long)children.size();
                }
                else {
                    auto &x = children[(t + k) % children.size()];
                    x->iterate_commit([&](Tr &tr){ tr[ *x].m_x += 1; });
                    ++added;
                }
            }
            --running;
        });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    quit = true;
    for(auto start = Clock::now(); running && (ms_since(start) < 10000);)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check( !running, "all have ended");
    if(running)
        std::_Exit(1);
    for(auto &&th: threads)
        th.join();
    check( !NC::s_privileged_tidstamp.load(), "the slot is empty in the end");
    long sum = 0;
    Snapshot shot( *root);
    for(auto &&x: children)
        sum += shot[ *x].m_x;
    printf("%ld updates\n", sum);
    check(sum == added, "no update is lost");

    if(s_failures) {
        fprintf(stderr, "%d failure(s)\n", s_failures);
        return 1;
    }
    printf("succeeded\n");
    return 0;
}
