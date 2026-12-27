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
//! Pins the privilege-expiry TIER RULE (user ruling, 2026-07-30): **expiry is
//! a lowprio-only mechanism.  NORMAL / HIGHEST privilege never expires.**
//!
//! Their privilege is the completion guarantee — the revocable tiers
//! (LOWEST / UI_DEFERRABLE / SCRIPTING) get the starvation timeout as their
//! exit, NORMAL has no exit by design, so its shield must outlast any wall
//! clock; the TLA+ liveness argument assumes privilege persists until its
//! holder finishes.  A briefly-shipped change expired NORMAL Reserved stamps
//! after ~51 ms as "defence in depth" for the 2026-07-30 T1Mode abort; it was
//! rejected because the abort's blocker was an OWNERLESS stamp (a
//! mid-construction-throw leak, fixed at the source in the ctors), not a live
//! NORMAL holder — and bounding live NORMAL holders trades away the
//! completion guarantee the tier exists for.  This test would have caught
//! that change as a regression, and now does.
//!
//! Checked against BOTH agreeing consumers (`fair_mode_blocks_me` and
//! `i_am_privileged_now` — a divergence leaves per-Linkage stamps stuck).
//!
//! An expired stamp does not keep the slot, either: `tag_as_contender` lets a
//! younger transaction overwrite it.  Until 2026-12-27 the age decided there.  A
//! NORMAL transaction could not claim privilege then, and was starved by
//! writers with a ScopedWaitBudget for as long as the older one went on.  Nor
//! does an expired transaction take the slot of a NORMAL one back by its age.
//!
//! White-box (-fno-access-control): privilege claims are probe-gated and
//! cannot be planted deterministically through the public API.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include <cstdio>

class MyNode : public Transactional::Node<MyNode> {
public:
    struct Payload : public Transactional::Node<MyNode>::Payload {
        long m_x = 0;
    };
};
using Tr = Transactional::Transaction<MyNode>;
using NC = Transactional::Node<MyNode>::NegotiationCounter;
using Linkage = Transactional::Node<MyNode>::Linkage;

//! Priority class to plant in the stamp's PRIO field.
enum class P { NORMAL, LOW, HIGHEST };

//! A Reserved stamp by \a tid, \a age_us in the past, at class \a pr.
static NC::cnt_t reserved(uint16_t tid, int64_t age_us, P pr) {
    NC::cnt_t st = ((NC::cnt_t)(NC::now_us() - age_us) & NC::STAMP_US_MASK)
        | ((NC::cnt_t)tid << NC::STAMP_TID_SHIFT);
    if(pr == P::LOW)     st = NC::with_lowprio_flag(st);
    if(pr == P::HIGHEST) st = NC::with_highest_flag(st);
    return NC::with_kind(st, Transactional::detail::StampKind::Reserved);
}

int main() {
    int failures = 0;
    shared_ptr<MyNode> node(MyNode::create<MyNode>());
    auto &lk = *node->m_link;
    const uint16_t kHolder = 0x3ffb, kPeer = 0x3ffc;
    // Ages: far past / far below the ~51 ms bound, so scheduling jitter
    // cannot flip an arm.
    const int64_t kOld = 500'000, kFresh = 1'000;
    // A peer stamp for fair_mode_blocks_me's self-check (tid must differ).
    const NC::cnt_t peer_stamp = reserved(kPeer, kFresh, P::NORMAL);

    struct Case {
        const char *name;
        int64_t age_us;
        P       pr;
        bool want_blocks;    // fair_mode_blocks_me(peer) — and the holder's
                             // i_am_privileged_now must agree exactly.
    } cases[] = {
        { "fresh NORMAL holder   -> shields",       kFresh, P::NORMAL,  true  },
        { "aged NORMAL holder    -> STILL shields", kOld,   P::NORMAL,  true  },
        { "aged HIGHEST holder   -> shields",       kOld,   P::HIGHEST, true  },
        { "aged lowprio holder   -> expires",       kOld,   P::LOW,     false },
        { "fresh lowprio holder  -> shields",       kFresh, P::LOW,     true  },
    };
    for(const auto &c : cases) {
        const NC::cnt_t stamp = reserved(kHolder, c.age_us, c.pr);
        lk.m_transaction_started_time.store(stamp);
        bool blocks = NC::fair_mode_blocks_me(peer_stamp, &lk);
        bool mine   = NC::i_am_privileged_now(
            reserved(kHolder, 0, c.pr), &lk);
        std::printf("  %-42s blocks=%d holder_sees=%d (want %d)\n",
                    c.name, (int)blocks, (int)mine, (int)c.want_blocks);
        if(blocks != c.want_blocks || mine != c.want_blocks) {
            std::printf("    FAIL%s\n", (blocks != mine)
                ? " (CONSUMERS DIVERGE - per-Linkage stamps can go stuck)"
                : "");
            ++failures;
        }
        lk.m_transaction_started_time.store(0);
    }

    // Who gets the slot.  The other transaction is the older one at first.
    struct TagCase {
        const char *name;
        int64_t age_us;
        P       pr;
        bool privileged;
        Transactional::Priority mine;
        int64_t my_age_us;   // 0: has just started.
        bool want_taken;
    } tag_cases[] = {
        { "aged lowprio stamp    -> NORMAL takes it",  kOld,   P::LOW,     true,  Transactional::Priority::NORMAL, 0, true },
        { "aged lowprio tag      -> NORMAL takes it",  kOld,   P::LOW,     false, Transactional::Priority::NORMAL, 0, true },
        { "fresh lowprio stamp   -> NORMAL leaves it", kFresh, P::LOW,     true,  Transactional::Priority::NORMAL, 0, false },
        { "aged NORMAL stamp     -> NORMAL leaves it", kOld,   P::NORMAL,  true,  Transactional::Priority::NORMAL, 0, false },
        { "aged HIGHEST stamp    -> NORMAL leaves it", kOld,   P::HIGHEST, true,  Transactional::Priority::NORMAL, 0, false },
        { "aged lowprio stamp    -> new LOWEST takes it", kOld, P::LOW,    true,  Transactional::Priority::LOWEST, 0, true },
        { "aged lowprio stamp    -> aged LOWEST leaves it", kOld, P::LOW,  true,  Transactional::Priority::LOWEST, kOld / 2, false },
        // From here on, it is the younger one.
        { "fresh NORMAL stamp    -> aged LOWEST leaves it", kFresh, P::NORMAL, true, Transactional::Priority::LOWEST, kOld, false },
        { "fresh NORMAL tag      -> aged LOWEST leaves it", kFresh, P::NORMAL, false, Transactional::Priority::LOWEST, kOld, false },
        { "aged NORMAL stamp     -> older LOWEST leaves it", kOld, P::NORMAL, true, Transactional::Priority::LOWEST, 2 * kOld, false },
        { "fresh lowprio stamp   -> aged LOWEST takes it", kFresh, P::LOW, true, Transactional::Priority::LOWEST, kOld, true },
        { "fresh NORMAL stamp    -> older LOWEST takes it", kFresh, P::NORMAL, true, Transactional::Priority::LOWEST, 2 * kFresh, true },
        { "aged lowprio stamp    -> older LOWEST takes it", kOld, P::LOW,   true,  Transactional::Priority::LOWEST, 2 * kOld, true },
    };
    for(const auto &c : tag_cases) {
        Transactional::ScopedPriority priority(c.mine);
        Tr tr( *node);
        if(c.my_age_us) {
            // Our own start, moved back; the priority and the id stay.
            tr.drop_tags_n_privilege();
            const auto us = (NC::cnt_t)(NC::now_us() - c.my_age_us) & NC::STAMP_US_MASK;
            tr.m_started_time = (tr.m_started_time & ~(NC::cnt_t)NC::STAMP_US_MASK) | us;
        }
        NC::cnt_t stamp = reserved(kHolder, c.age_us, c.pr);
        if( !c.privileged)
            stamp = NC::strip_kind(stamp);
        lk.m_transaction_started_time.store(stamp);
        tr.tag_as_contender(node->m_link);
        const NC::cnt_t now = lk.m_transaction_started_time.load();
        const bool taken = NC::stamp_tid(now) == NC::stamp_tid(tr.m_started_time);
        std::printf("  %-48s taken=%d (want %d)\n", c.name, (int)taken, (int)c.want_taken);
        if((taken != c.want_taken) || ( !taken && (now != stamp))) {
            std::printf("    FAIL\n");
            ++failures;
        }
        lk.m_transaction_started_time.store(0);
    }
    std::printf(failures ? "FAILED\n" : "PASSED\n");
    return failures ? 1 : 0;
}
