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
//! Transactions that have retried many times (KAME_STM_CLAIM_ALL_RETRIES): they
//! stamp every Linkage before they look at it, and so end even if another
//! thread cuts in each time at the worst moment.
//!
//! The library allocates between reading a Linkage and its CAS.  Here, each
//! allocation of the thread under test lets another thread run a transaction to
//! its end, unless privilege stops that one.  Without the rule, a write to a leaf
//! did not end in this way: 65,000 tries a second, for as long as one cared to
//! wait.  Nothing of this kind has been seen without such a hook.  With HIGHEST,
//! which stamps nearly every Linkage from the start, all ended without the rule too.
//!
//! White-box (-fno-access-control): it also counts retries, and looks at stamps.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <thread>

static thread_local bool stl_under_test = false;
static void cut_in();
void *operator new(std::size_t size) {
    if(stl_under_test)
        cut_in();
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
using NC = Transactional::Node<LongNode>::NegotiationCounter;
using Sp = shared_ptr<LongNode>;
using Clock = std::chrono::steady_clock;

static Sp make() {return Sp(LongNode::create<LongNode>());}
static void add(const Sp &node) {
    node->iterate_commit([&](Transaction &tr) {tr[ *node].m_x += 1;});
}
static int s_failures = 0;
static void expect(const char *what, bool ok) {
    if( !ok) {
        printf("%s: FAILED\n", what);
        ++s_failures;
    }
}

//! The other thread.  It runs s_cut_in once for each increment of s_requested.
static std::function<void()> s_cut_in;
static std::atomic<unsigned> s_requested{0}, s_done{0};
static std::atomic<bool> s_quit{false};
static long s_cuts;
static constexpr long MAX_CUTS = 20000; //!< from then on nobody cuts in, and the test fails.
static void cut_in() {
    if((s_done != s_requested) || (s_cuts >= MAX_CUTS))
        return; // it is still waiting for the thread under test.
    ++s_cuts;
    ++s_requested;
    for(auto start = Clock::now(); (s_done != s_requested)
            && (Clock::now() - start < std::chrono::milliseconds(50));)
        std::this_thread::yield();
}
static void other_thread(Transactional::Priority priority) {
    Transactional::setCurrentPriorityMode(priority);
    //The thread under test does not move meanwhile: no use giving way to it.
    Transactional::ScopedWaitBudget never_wait(0);
    for(unsigned done = 0; ; s_done = ++done) {
        while(s_requested == done) {
            if(s_quit)
                return;
            std::this_thread::yield();
        }
        s_cut_in();
    }
}
template <class F>
static void ends(const char *what, F &&f) {
    s_cuts = 0;
    stl_under_test = true;
    f();
    stl_under_test = false;
    while(s_done != s_requested)
        std::this_thread::yield();
    printf("%s: %ld times cut in\n", what, s_cuts);
    expect(what, s_cuts < MAX_CUTS);
}

//! Both threads have the same \a priority: a higher one may well keep the other from ending.
static void cut_in_every_time(Transactional::Priority priority) {
    Transactional::setCurrentPriorityMode(priority);
    s_quit = false;
    s_requested = s_done = 0;
    //root - {a, b} - leaf.
    Sp root(make()), a(make()), b(make()), leaf(make()), other(make());
    root->insert(a);
    root->insert(b);
    a->insert(leaf);
    b->insert(leaf);
    std::thread th(other_thread, priority);
    const std::function<void()> cuts[] = {
        [&]{ add(a); Snapshot shot( *root); },
        [&]{ add(root); add(a); add(leaf); add(b); Snapshot shot( *root); },
        [&]{ a->release(leaf); a->insert(leaf); Snapshot shot( *root); }};
    long writes = Snapshot( *b)[ *b].m_x;
    for(auto &&f: cuts) {
        s_cut_in = f;
        ends("Snapshot of a leaf", [&]{ Snapshot shot( *leaf); });
        ends("Snapshot of the root", [&]{ Snapshot shot( *root); });
        ends("write to a leaf", [&]{ add(leaf); });
        ends("write to several nodes", [&]{
            root->iterate_commit([&](Transaction &tr) {
                tr[ *root].m_x += 1;
                tr[ *b].m_x += 1;
            });
        });
        ++writes;
        ends("insert online, and write", [&]{
            b->iterate_commit_if([&](Transaction &tr) {
                if( !b->insert(tr, other, true))
                    return false;
                tr[ *other].m_x += 1;
                return true;
            });
        });
        ends("release", [&]{
            b->iterate_commit_if([&](Transaction &tr) {return b->release(tr, other);});
        });
    }
    s_quit = true;
    th.join();
    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
    expect("no write is lost", (Snapshot( *b)[ *b].m_x >= writes) && (Snapshot( *other)[ *other].m_x == 3));
}

static NC::cnt_t stamp(const Sp &node) {return node->m_link->m_transaction_started_time;}
static bool privileged(const Sp &node, const Snapshot &shot) {
    return stamp(node) == NC::with_kind(shot.m_started_time, Transactional::detail::StampKind::Reserved);
}
static void claims() {
    Sp node(make()), elsewhere(make()), unrelated(make());
    {
        Transaction older( *elsewhere);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        Transaction tr( *node), younger( *elsewhere);
        tr.m_retries.count = KAME_STM_CLAIM_ALL_RETRIES - 1;
        expect("not yet", !tr.claims_all());
        tr.claim_to_look(unrelated->m_link);
        expect("no stamp yet", !NC::is_active_stamp(stamp(unrelated)));
        tr.tag_as_contender(node->m_link);
        expect("a plain tag", NC::is_active_stamp(stamp(node)) && !privileged(node, tr));
        ++tr.m_retries.count;
        expect("now", tr.claims_all());
        tr.claim_to_look(node->m_link);
        expect("over its own plain tag", privileged(node, tr));
        tr.claim_to_look(unrelated->m_link);
        expect("where it looks", privileged(unrelated, tr));

        node->m_link->m_transaction_started_time = NC::with_kind(
            older.m_started_time, Transactional::detail::StampKind::Reserved);
        tr.claim_to_look(node->m_link);
        expect("not over an older one", privileged(node, older));
        node->m_link->m_transaction_started_time = 0;

        Snapshot copy(tr);
        expect("a copy starts from 0", !copy.claims_all());
        Transaction moved(std::move(tr));
        expect("a moved one goes on", moved.claims_all());
        moved.claim_to_look(node->m_link);
        expect("a moved one claims", privileged(node, moved));
    }
    expect("the stamps are taken away",
        !NC::is_active_stamp(stamp(node)) && !NC::is_active_stamp(stamp(unrelated)));
#if (KAME_STM_MIN_RUNNERS != 0) || (KAME_STM_MAX_RUNNERS != 0)
    expect("nobody is counted as privileged", !Transactional::s_num_privileged_threads);
#endif
}

//insert() looks at nodes outside the tree of its transaction, and raises their
//numbers in another transaction inside.  Nobody may write there from then on,
//also after that one has ended.
static void stays_after_insert() {
    Sp holder(make()), child(make()), below(make()), root(make());
    child->insert(below);
    holder->insert(child);
    {
        Snapshot shot( *holder); //the packets of the others are in that of holder.
    }
    {
        Transaction tr( *root);
        tr.m_retries.count = KAME_STM_CLAIM_ALL_RETRIES;
        ++tr;
        expect("nothing is stamped before", !NC::is_active_stamp(stamp(child)));
        root->insert(tr, child); //younger than child: this raises the numbers of child and below.
        expect("the child stays claimed", privileged(child, tr));
        expect("the node below it, too", privileged(below, tr));
        expect("the one that has their packets, too", privileged(holder, tr));
        expect("it is committed", tr.commit());
    }
    expect("the stamps are taken away after insert()", !NC::is_active_stamp(stamp(child))
        && !NC::is_active_stamp(stamp(below)) && !NC::is_active_stamp(stamp(holder)));
}

int main() {
    claims();
    stays_after_insert();
    for(auto priority: {Transactional::Priority::NORMAL, Transactional::Priority::HIGHEST}) {
        printf("%s\n", (priority == Transactional::Priority::HIGHEST) ? "HIGHEST" : "NORMAL");
        cut_in_every_time(priority);
    }
    printf(s_failures ? "failed\n" : "succeeded\n");
    return s_failures ? 1 : 0;
}
