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
//! Regression test for moved and copied Transactions and Snapshots.
//!
//! A transaction under way leaves its tags at Linkages, and may hold privilege, which
//! is counted.  One object has to clear both, once.  Until 2026-12-26 a move duplicated
//! the privilege, and it was given back twice: Python's `Transaction(node)` is moved by
//! pybind11, before it is committed.  A Snapshot moved from a Transaction that had not
//! committed took the tags, and nobody cleared them any more.
//!
//! White-box (-fno-access-control, see CMakeLists.txt): privilege is granted only after
//! long contention, so it is planted here as _negotiate_internal() does it.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include <cstdio>
#include <utility>

class MyNode : public Transactional::Node<MyNode> {
public:
    struct Payload : public Transactional::Node<MyNode>::Payload {
        long m_x = 0;
    };
};
typedef Transactional::Transaction<MyNode> Tr;
typedef Transactional::Snapshot<MyNode> Shot;
using NC = Transactional::Node<MyNode>::NegotiationCounter;

static int s_failures = 0;
static void check(bool ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if( !ok) ++s_failures;
}
static int num_privileged() {
#if (KAME_STM_MIN_RUNNERS != 0) || (KAME_STM_MAX_RUNNERS != 0)
    return (int)Transactional::s_num_privileged_threads.load();
#else
    return 0;
#endif
}
static const int s_one = (KAME_STM_MIN_RUNNERS != 0) || (KAME_STM_MAX_RUNNERS != 0);

static shared_ptr<MyNode> s_root;
static NC::cnt_t tag() {return s_root->m_link->m_transaction_started_time;}
//! Tags the node, and claims privilege there.
static void claim(Tr &tr) {
    tr.tag_as_contender(s_root->m_link);
    s_root->m_link->m_transaction_started_time = NC::with_kind(
        tr.m_started_time, Transactional::detail::StampKind::Reserved);
#if !KAME_PER_LINKAGE_PRIVILEGE
    NC::s_privileged_tidstamp = tr.m_started_time;
#endif
    tr.m_registered_privileged = true;
#if (KAME_STM_MIN_RUNNERS != 0) || (KAME_STM_MAX_RUNNERS != 0)
    ++Transactional::s_num_privileged_threads;
#endif
}
static bool cleared() {return !tag() && !num_privileged() && !NC::s_privileged_tidstamp;}
static void start_anew() {
    s_root->m_link->m_transaction_started_time = 0;
    NC::s_privileged_tidstamp = 0;
#if (KAME_STM_MIN_RUNNERS != 0) || (KAME_STM_MAX_RUNNERS != 0)
    Transactional::s_num_privileged_threads = 0;
#endif
}

int main() {
    s_root.reset(MyNode::create<MyNode>());
    shared_ptr<MyNode> child(MyNode::create<MyNode>());
    s_root->insert(child);

    {
        Tr tr( *s_root);
        claim(tr);
        check(tag() && (num_privileged() == s_one), "a claim is there");
    }
    check(cleared(), "without a move: cleared once");

    start_anew();
    {
        Tr *moved;
        {
            Tr tr( *s_root);
            tr[ *child].m_x = 1;
            claim(tr);
            moved = new Tr(std::move(tr)); //as pybind11 does it.
        }
        check(tag() && (num_privileged() == s_one), "the claim outlives the Transaction moved from");
        check(moved->m_registered_privileged && moved->m_tagged_linkages.size(), "the new one has it");
        check(moved->commit(), "the new one commits");
        check(cleared(), "cleared by the commit");
        delete moved;
    }
    check(cleared(), "cleared once, after a move");
    check(Shot( *s_root)[ *child].m_x == 1, "the write is there");

    start_anew();
    {
        Shot shot = [&]() -> Shot {
            Tr tr( *s_root);
            claim(tr);
            return Shot(std::move(tr)); //not committed.
        }();
        check(cleared(), "a Snapshot moved from a Transaction does not keep the claim");
        check(shot[ *child].m_x == 1, "and can be read");
    }
    check(cleared(), "cleared once, after a move to a Snapshot");

    start_anew();
    {
        Tr tr( *s_root);
        claim(tr);
        {
            Shot shot(tr), another( *s_root);
            another = shot;
            check( !shot.m_registered_privileged && shot.m_tagged_linkages.empty(), "a copy does not have the claim");
            Tr tr2(another);
            check( !tr2.m_registered_privileged, "nor has a Transaction from it");
        }
        check(tag() && (num_privileged() == s_one), "the claim is still there");
        Shot shot_super = tr.newTransactionUsingSnapshotFor( *s_root);
#if KAME_STM_COMPACT_STATE
        // Without a lock-free 64-bit atomic (i386/i486, ARMv5/v6, RV32, MIPS32)
        // the stamp has no kind bits: is_priv_stamp() is false for every
        // stamp, so the per-Linkage privilege claim() plants cannot be told
        // from a plain tag.  The negotiation inside ++tr then finds no Reserved
        // stamp of ours and drops the privilege, as it must -- the real claim
        // path never sets it in this mode (\sa kamestm_tests_need_prio in
        // CMakeLists.txt).  Only the tags are ours to keep here.
        check(tr.m_tagged_linkages.size(), "and after a new snapshot for it (tags; no privilege without kind bits)");
#else
        check(tr.m_registered_privileged && tr.m_tagged_linkages.size(), "and after a new snapshot for it");
#endif
        check( !shot_super.m_registered_privileged, "which does not have it");
    }
    check(cleared(), "cleared once, after copies");

    printf(s_failures ? "FAILED\n" : "PASSED\n");
    return s_failures ? 1 : 0;
}
