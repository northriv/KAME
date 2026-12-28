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
//! Regression test for two transactions that start in the same microsecond.
//!
//! One of them has to count as the older, or neither takes the other's tags nor
//! waits.  Until 2026-12-26 the stamps were compared by their time alone.  Each of the
//! two then held the tags of some of the nodes both needed, neither could claim
//! privilege, and both went round in bundle(), with nodes of several parents, for
//! seconds or longer.  About 1 of 100 runs of random trees did so under
//! ThreadSanitizer.  Now the smaller thread id is the older, as in the TLA+ specs.
//!
//! White-box (-fno-access-control, see CMakeLists.txt): the public API cannot make
//! two threads start in one microsecond at will, so a stamp is planted.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include <cstdio>
#include <type_traits>

class MyNode : public Transactional::Node<MyNode> {
public:
    struct Payload : public Transactional::Node<MyNode>::Payload {
        long m_x = 0;
    };
};
typedef Transactional::Transaction<MyNode> Tr;
using NC = Transactional::Node<MyNode>::NegotiationCounter;

// Wait budgets and round deadlines are absolute times on this clock, in
// int64_t.  Where the stamp is 32 bits (KAME_STM_COMPACT_STATE: i386/i486,
// ARMv5/v6, RV32, MIPS32) it once returned that type: from 35.8 min after boot
// on it read below every budget, none ran out, and transaction_insert_release_
// test hung -- only on a machine up that long.  To try a test on one just
// booted: unshare --time --monotonic 7200 --fork <test>.
static_assert(std::is_same<decltype(NC::now_us()), int64_t>::value,
              "budgets and deadlines need the 64-bit clock");

static int s_failures = 0;
static void check(bool ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if( !ok) ++s_failures;
}

int main() {
    // Exactly one of two threads is the older, whatever the kinds are.
    const NC::cnt_t us = NC::now_us();
    const auto a = NC::pack_stamp(us, 5), b = NC::pack_stamp(us, 6);
    check(NC::signed_diff_us_packed(a, b) < 0, "same time: the smaller id is the older");
    check(NC::signed_diff_us_packed(b, a) > 0, "same time: the larger id is the younger");
    check(NC::signed_diff_us_packed(a, NC::pack_stamp(us, 5, 1)) == 0, "a thread is as old as itself");
    // The time comes first.
    const auto later = NC::pack_stamp(us + 1, 5);
    check(NC::signed_diff_us_packed(b, later) == -1, "1 us earlier is older, even with a larger id");
    check(NC::signed_diff_us_packed(later, b) == 1, "1 us later is younger, even with a smaller id");
    // Across the wrap of the time field.
    check(NC::signed_diff_us_packed(NC::pack_stamp(NC::STAMP_US_MASK, 6), NC::pack_stamp(0, 5)) == -1,
          "the time may wrap in between");

    // The tag of a node that both need.
    shared_ptr<MyNode> root(MyNode::create<MyNode>());
    shared_ptr<MyNode> node(MyNode::create<MyNode>());
    auto &slot = node->m_link->m_transaction_started_time;
    for(int d: {+1, -1}) {
        Tr tr( *root);
        const auto mine = tr.m_started_time;
        const uint16_t tid = NC::stamp_tid(mine);
        const auto other = NC::pack_stamp(NC::stamp_us(mine), (uint16_t)(tid + d));
        slot.store(other);
        tr.tag_as_contender(node->m_link);
        if(d > 0)
            check(NC::stamp_tid(slot.load()) == tid, "the older takes the tag of the younger");
        else
            check(slot.load() == other, "the younger leaves the tag of the older");
        slot.store(0);
    }
    if(s_failures) {
        fprintf(stderr, "%d failure(s)\n", s_failures);
        return 1;
    }
    printf("succeeded\n");
    return 0;
}
