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
#ifndef TRANSACTION_H
#define TRANSACTION_H


// Internal machinery (NegSite, LivelockProbe, TidBitset,
// KAME_CACHE_LINE, forward decls, plus the support/threadlocal/
// atomic/std-library include chain) used by Node / Snapshot /
// Transaction below.  Pulled out into transaction_detail.h to
// keep transaction.h focused on the public API.
#include "transaction_detail.h"

namespace Transactional {

//! \page stmintro Brief introduction of software transactional memory using the class Node
//!  Tree-structure objects, consisting of Node and derived classes, work as
//! software transactional memory (STM) by accessing through Transaction or Snapshot class.\n
//!  STM is a recent trend in a many-processor era for realizing scalable concurrent computing.
//! As opposed to pessimistic mutual exclusions (mutex, semaphore, spin lock, and so on),
//! STM takes an optimistic approach for writing,
//! and each thread does not wait for other threads. Instead, commitment of transactional writing
//! could sometimes fail and the operation will be restarted. The benefits of this optimistic approach are
//! scalability, composability, and freeness of deadlocks.\n
//!  The class Transaction supports transactional accesses of data,
//! which were implemented as Node::Payload or T::Payload in derived classes T, and also handles
//! multiple insertion (hard-link)/removal (unlink) of objects to the tree.
//! Transaction / Snapshot for subtree can be operated at any node at any time by lock-free means.
//! Of course, transactions for separate subtrees do not disturb each other.
//! Since this STM is implemented based on the object model (i.e. not of address/log-based model),
//! accesses can be performed without huge additional costs.
//! Snapshot always holds consistency of the contents of Node::Payload including those for the subnodes,
//! and can be taken typically in O(1) time.
//! During a transaction, unavoidable cost is to copy-on-write Payload of the nodes referenced by
//! Transaction::operator[].\n
//! The smart pointer atomic_shared_ptr, which adds a support for lock-free atomic update on shared_ptr,
//! is a key material in this STM to realize snapshot reading and commitment of a transaction.\n
//! \n
//! Example 1 for snapshot reading: reading two variables in a snapshot.\n
//! \code { Snapshot<NodeA> shot1(node1);
//! 	double x = shot1[node1].m_x;
//! 	double y = shot1[node1].m_y;
//! }
//! \endcode\n
//! Example 2 for simple transactional writing: adding one atomically\n
//! \code node1.iterate_commit([](Transaction<NodeA> &tr1(node1)) {
//! 	tr1[node1].m_x = tr1[node1].m_x + 1;
//! });
//! \endcode\n
//! Example 3 for adding a child node.\n
//! \code node1.iterate_commit_if([](Transaction<NodeA> &tr1(node1)) {
//! 	return tr1.insert(node2));
//! });
//! \endcode \n
//! More real examples are shown in the test codes: transaction_test.cpp,
//! transaction_dynamic_node_test.cpp, transaction_negotiation_test.cpp.\n
//! \sa Node, Snapshot, Transaction.
//! \sa atomic_shared_ptr.

//! \brief This is a base class of nodes which carries data sets for itself (Payload) and for subnodes.\n
//! See \ref stmintro for basic ideas of this STM and code examples.
//!
//! \tparam XN a class type used in the smart pointers of NodeList. \a XN must be a derived class of Node<XN> itself.
//! \sa Snapshot, Transaction.
//! \sa XNode.

//! (§8B) Top-level so `force_intrusive_ref` can target it (a nested type is a
//! non-deduced context; a deducible template-id skips the `sizeof` marker probe
//! that would otherwise force `Packet` to complete mid-definition).  INTRUSIVE
//! control block (refcnt + dispose from the `atomic_countable` base) ⇒
//! `local_shared_ptr<PacketList>` is one tagged pointer (8 B) instead of
//! `std::shared_ptr`'s 16 B, shrinking `Packet`.  Parameterised on the Packet /
//! NodeList types (used only as smart-pointer targets) so it needs NO access to
//! `Node`'s private nested types — hence no `friend`.  The serial is passed in
//! (callers have `SerialGenerator`), keeping this type Node-agnostic.
template <class PacketT, class NodeListT>
struct DECLSPEC_KAME PacketList_
    : public fast_vector<local_shared_ptr<PacketT>>,
      public atomic_countable {
    shared_ptr<NodeListT> m_subnodes;
    int64_t m_serial;
    explicit PacketList_(int64_t serial) noexcept
        : fast_vector<local_shared_ptr<PacketT>>(), m_serial(serial) {}
    PacketList_(const PacketList_ &) = default;   //!< refcnt=1 via atomic_countable copy ctor
    ~PacketList_() { this->clear(); }             //!< destroys payloads prior to nodes.
};
} // namespace Transactional

//! `force_intrusive_ref` is global; this deducible spec selects the intrusive
//! (Ref = PacketList_) block with NO `sizeof` probe — safe while Packet is
//! incomplete.
template <class PacketT, class NodeListT>
struct force_intrusive_ref<Transactional::PacketList_<PacketT, NodeListT>>
    : std::true_type {};

namespace Transactional {

template <class XN>
class DECLSPEC_KAME Node {
    template <class> friend class ScopedNegotiateLinkage;
public:
    template <class T, typename... Args>
    static T *create(Args&&... args);

    virtual ~Node();

    using NodeNotFoundError = std::domain_error;

    //! Adds a hard link to \a var.
    //! The subnode \a var will be storaged in the list of shared_ptr<XN>, NodeList.
    //! \param[in] online_after_insertion If true, \a var can be accessed through \a tr after this.
    //!     Exceptions are a node that is already below the root of \a tr, which is accessible
    //!     as before, and one that \a tr has released, which is not until the commitment.
    //! \return True if succeeded.  Otherwise \a tr can not be committed any more: another
    //!     thread has changed something, or has inserted \a var into this node.  Try again,
    //!     as iterate_commit_if() does.
    //! \throw std::invalid_argument if \a var is already in the list of this node, or if
    //!     this node is \a var itself or below it: the tree must not have a cycle.
    //!     Being a child of another node as well is fine.
    //!     If another transaction is making it so at the same time, one of the two fails at
    //!     commit(), and insert() throws in its next attempt.
    //!     If this node is below \a var only until \a tr is committed, as \a tr has released a
    //!     link between, \a var has to be below the root of \a tr.  What this attempt has
    //!     inserted counts as well, released since or not.
    //! \sa release(), releaseAll(), swap().
    bool insert(Transaction<XN> &tr, const shared_ptr<XN> &var, bool online_after_insertion = false);
    //! Adds a hard link to \a var.
    //! The subnode \a var will be storaged in the list of shared_ptr<XN>, NodeList.
    //! \throw std::invalid_argument if \a var is already in the list of this node, or if
    //!     this node is \a var itself or below it.
    //! \sa release(), releaseAll(), swap().
    void insert(const shared_ptr<XN> &var);
    //! Removes a hard link to \a var from the list, NodeList.
    //! \return True if succeeded.  Otherwise \a tr can not be committed any more; see insert().
    //! \throw std::invalid_argument if \a tr itself has inserted \a var here online and has
    //!     changed it (tr[*var] of a non-const \a tr counts as a change), or if the packet of \a var
    //!     has come into this node with a node above that \a tr has inserted online: it is here now,
    //!     and was not when \a tr took its Snapshot.  Commit before releasing it.
    //! \sa insert(), releaseAll(), swap().
    bool release(Transaction<XN> &tr, const shared_ptr<XN> &var);
    //! Removes a hard link to \a var from the list, NodeList.
    //! \sa insert(), releaseAll(), swap().
    void release(const shared_ptr<XN> &var);
    //! Removes all links to the subnodes.
    //! \sa insert(), release(), swap().
    void releaseAll();
    //! Number of successful Transactions committed at this node's own
    //! linkage (\sa Linkage::m_tx_commit_count, bumped once per committed
    //! Transaction in finalizeCommitment()). Summing this over the whole
    //! node tree gives the aggregate STM commit count; differencing two
    //! readings against wall-clock time yields the commit throughput
    //! (commits/s). Read is a relaxed load; two overlapping commits can
    //! lose one count, which is adequate for coarse-grained monitoring.
    uint64_t numTransactionsCommitted() const noexcept {
        return m_link->m_tx_commit_count.load(std::memory_order_relaxed);
    }
    //! Swaps orders in the subnode list.
    //! \return True if succeeded.
    //! \sa insert(), release(), releaseAll().
    bool swap(Transaction<XN> &tr, const shared_ptr<XN> &x, const shared_ptr<XN> &y);
    //! Swaps orders in the subnode list.
    //! \sa insert(), release(), releaseAll().
    void swap(const shared_ptr<XN> &x, const shared_ptr<XN> &y);

    //! Finds the parent node in \a shot.
    XN *upperNode(Snapshot<XN> &shot);

    //! Iterates a transaction covering the node and children.
    //! \param Closure Typical: [=](Transaction<Node1> &tr){ somecode...}
    template <typename Closure>
    Snapshot<XN> iterate_commit(Closure&&);
    //! Iterates a transaction covering the node and children. Skips the iteration when the closure returns false.
    //! \param Closure Typical: [=](Transaction<Node1> &tr){ somecode...; return ret; }
    template <typename Closure>
    Snapshot<XN> iterate_commit_if(Closure&&);
    //! \sa KAME_STM_LOWPRIO_STARVE_MS
    static void throw_if_starved_(const Snapshot<XN> &shot);
    //! Iterates a transaction covering the node and children, as long as the closure returns true.
    //! \param Closure Typical: [=](Transaction<Node1> &tr){ somecode...; return ret; }
    template <typename Closure>
    void iterate_commit_while(Closure&&);

    //! Data holder and accessor for the node.
    //! Derive Node<XN>::Payload as (\a subclass)::Payload.
    //! The instances have to be capable of copy-construction and be safe to be shared reading.
    struct DECLSPEC_KAME Payload : public atomic_countable {
        Payload() noexcept : m_node(nullptr), m_serial(-1), m_tr(nullptr) {}
        virtual ~Payload() = default;

        //! Points to the corresponding node.
        //! Valid while the node is an XN, i.e. not from inside Node<XN>'s own
        //! constructor or destructor (\sa m_node).
        XN &node() noexcept {return static_cast<XN &>( *m_node);}
        //! Points to the corresponding node.
        const XN &node() const noexcept {return static_cast<const XN &>( *m_node);}
        int64_t serial() const noexcept {return this->m_serial;}
        Transaction<XN> &tr() noexcept { return *this->m_tr;}

        virtual void catchEvent(const shared_ptr<XN>&, int) {}
        virtual void releaseEvent(const shared_ptr<XN>&, int) {}
        virtual void moveEvent(unsigned int /*src_idx*/, unsigned int /*dst_idx*/) {}
        virtual void listChangeEvent() {}
    private:
        friend class Node;
        friend class Snapshot<XN>;
        friend class Transaction<XN>;
        using rettype_clone = local_shared_ptr<Payload>;
        virtual rettype_clone clone(Transaction<XN> &tr, int64_t serial) = 0;

        //! The node, held as its Node<XN> base.  Node<XN>::Node() creates
        //! the Payload before XN's part exists, so it cannot name the node
        //! as an XN yet (a static_cast<XN &> there is a downcast to a type
        //! the object does not have, which UBSan's -fsanitize=vptr
        //! reports).  node() casts when called; the STM's own identity
        //! checks compare this pointer, since ~Node() runs them too.
        Node *m_node;
        //! Serial number of the transaction.
        int64_t m_serial;
        Transaction<XN> *m_tr;
    };

    void print_() const;

    using NodeList = fast_vector<shared_ptr<XN>>;
    using iterator = typename NodeList::iterator;
    using const_iterator = typename NodeList::const_iterator;

    Node(const Node &) = delete; //non-copyable.
    Node &operator=(const Node &) = delete; //non-copyable.
private:
    struct Packet;

    //! (§8B) The top-level intrusive PacketList_ (above), bound to this Node's
    //! Packet / NodeList.  Internal code keeps using the name `PacketList`.
    using PacketList = PacketList_<Packet, NodeList>;

    template <class P>
    struct PayloadWrapper : public P::Payload {
        virtual typename PayloadWrapper::rettype_clone clone(Transaction<XN> &tr, int64_t serial) {
            auto p = make_local_shared<PayloadWrapper>( *this);
            p->m_tr = &tr;
            p->m_serial = serial;
            return p;
        }
        PayloadWrapper() = delete;
        PayloadWrapper& operator=(const PayloadWrapper &x) = delete;
        PayloadWrapper(Node &node) noexcept : P::Payload(){ this->m_node = &node;}
        PayloadWrapper(const PayloadWrapper &x) = default;
    private:
    };
    struct PacketWrapper;
    struct Linkage;
    //! A package containing \a Payload, sub-Packets, and a list of subnodes.\n
    //! Not-"missing" packet is always up-to-date and can be a snapshot of the subtree,
    //! and packets possessed by the sub-instances may be out-of-date.\n
    //! "missing" indicates that the package lacks any Packet for subnodes, or
    //! any content may be out-of-date.\n
    struct DECLSPEC_KAME Packet : public atomic_countable {
        Packet() noexcept : m_missing(false), m_number(0) {}
        int size() const noexcept {return subpackets() ? subpackets()->size() : 0;}
        local_shared_ptr<Payload> &payload() noexcept { return m_payload;}
        const local_shared_ptr<Payload> &payload() const noexcept { return m_payload;}
        shared_ptr<NodeList> &subnodes() noexcept { return subpackets()->m_subnodes;}
        local_shared_ptr<PacketList> &subpackets() noexcept { return m_subpackets;}
        const shared_ptr<NodeList> &subnodes() const noexcept { return subpackets()->m_subnodes;}
        const local_shared_ptr<PacketList> &subpackets() const noexcept { return m_subpackets;}

        //! Points to the corresponding node.
        Node &node() noexcept {return *payload()->m_node;}
        //! Points to the corresponding node.
        const Node &node() const noexcept {return *payload()->m_node;}

        //! \return false if the packet contains the up-to-date subpackets for all the subnodes.
        bool missing() const noexcept { return m_missing;}

        //! For debugging.
        void print_() const;
        //! For debugging.  Walks the sub-tree under this packet and
        //! throws on any inconsistency.  `rootpacket` is the LOCAL
        //! sub-bundle root used for the standard "sub is missing →
        //! self is missing" propagation check (line 878 area).
        //! `globalroot`, when provided, is the GLOBAL (top-level) root
        //! used for the Null-slot `reverseLookup` test — this matters
        //! for hard-link topologies where a sub-bundle locally cannot
        //! find its hard-linked child but the global tree can (the
        //! child's packet lives in a sibling sub-tree).  When omitted
        //! (default `{}`), the global root degenerates to the local
        //! root, matching the original pre-2026-05-21 semantics.
        bool checkConsistency(const local_shared_ptr<Packet> &rootpacket,
                              const local_shared_ptr<Packet> &globalroot = {}) const;
        //! Non-throwing reachability check.  Mirrors `checkConsistency`'s
        //! Null-slot reverseLookup test but returns `false` instead of
        //! throwing.  Used by `bundle` Phase 4 to gate the
        //! `is_bundle_root` `m_missing=false` override: if any Null
        //! sub-packet slot under this packet has a child node that is
        //! NOT reverseLookup-able within `globalroot` (or `rootpacket`
        //! when `globalroot` is omitted), returns false.  Pass the
        //! actual global tree root as `globalroot` for hard-link
        //! topologies (otherwise locally-correct hard-link references
        //! to siblings produce false-negatives).
        bool allSubReachable(const local_shared_ptr<Packet> &rootpacket,
                             const local_shared_ptr<Packet> &globalroot = {}) const;

        local_shared_ptr<Payload> m_payload;
        local_shared_ptr<PacketList> m_subpackets;
        uint64_t m_missing : 1;
        //! Larger than that of each parent, so that there is no cycle.  It never
        //! decreases.  At first the time when the node was made, or one more than
        //! that of the node before by the same thread: children are usually younger
        //! than their parents.  \sa Node::raiseNumber().
        uint64_t m_number : 63;
    };

    struct DECLSPEC_KAME NegotiationCounter {
#if KAME_STM_COMPACT_STATE
        // 32-bit fallback for targets without lock-free 64-bit atomics.
        // Stamp layout: [ us:24 | tid:8 ].  No `lowprio`, no `kind` —
        // those bits are sealed (kind always 0 = NONE; lowprio always
        // 0).  Cosmetic effects:
        //   * `stamp_is_lowprio` always returns false → SCRIPTING
        //     hold-timeout disabled (acceptable: 32-bit targets do not
        //     run the Python embed).
        //   * `is_priv_stamp` always returns false → per-Linkage privilege
        //     overlay inactive; peers fall through to CV-sleep instead
        //     of yielding to a Reserved tag (no correctness impact,
        //     only a backoff-shape difference).
        // µs field: 24 bits = 16.7 s range, wrap-safe diff < 8.3 s
        // (≫ the age difference of two transactions that contend).
        // TID field: 8 bits — see "8-bit TID collision is non-fatal"
        // analysis at KAME_STM_COMPACT_STATE comment.
        using cnt_t = int32_t;
        static constexpr int   STAMP_US_BITS      = 24;
        static constexpr int   STAMP_PRIO_BITS    = 0;
        static constexpr int   STAMP_KIND_BITS    = 0;
        static constexpr int   STAMP_TID_BITS     = 8;
        static constexpr int   STAMP_PRIO_SHIFT    = STAMP_US_BITS;     // unused
        static constexpr int   STAMP_KIND_SHIFT    = STAMP_US_BITS;     // unused
        static constexpr int   STAMP_TID_SHIFT     = STAMP_US_BITS;     // tid sits right above us
        static constexpr cnt_t STAMP_US_MASK      = (cnt_t{1} << STAMP_US_BITS) - 1;
        static constexpr cnt_t STAMP_KIND_MASK    = 0;
        static constexpr cnt_t STAMP_LOWPRIO_MASK = 0;
        static constexpr cnt_t STAMP_HIGHEST_MASK = 0;
#else
        using cnt_t = int64_t;

        //! Packed stamp layout (low → high), 64-bit total:
        //!   [ us:44 | prio:2 | kind:2 | tid:16 ]
        //! STAMP_US_BITS = 44 gives ~0.56 yr of monotonic µs, wrap-safe
        //! over any KAME operation: the longest limit that a diff is compared
        //! with is KAME_STM_LOWPRIO_STARVE_MS = 10 s, the next longest
        //! KAME_STM_PRIV_MAX_HOLD_US = 50 ms, against a half-field of 101 days.
        //! (46 → 45 made room for `lowprio`; 45 → 44 widened that into `prio`.)
        //!
        //! PRIO (bits 44-45) is the Tx's priority CLASS, folded in once at
        //! construction from `getCurrentPriorityMode()` and propagated
        //! transparently by `with_kind` / `strip_kind` (which only touch the
        //! kind bits).  Two flags rather than an enum:
        //!
        //!   bit 44  STAMP_HIGHEST_MASK   Priority::HIGHEST
        //!   bit 45  STAMP_LOWPRIO_MASK   LOWEST / UI_DEFERRABLE / SCRIPTING
        //!   00 = NORMAL      01 = HIGHEST      10 = LOW      11 = never
        //!
        //! NORMAL is deliberately the all-zero encoding: a zero word means
        //! "empty slot" throughout this file, and a torn or zeroed read must
        //! degrade to the ordinary tier, never claim HIGHEST.  LOW keeps
        //! bit 45 so `STAMP_LOWPRIO_MASK` is numerically what it always was
        //! and every lowprio path stays bit-identical; HIGHEST takes the bit
        //! freed from the µs field.  Each test is a single-bit AND, which
        //! matters because `throw_if_starved_` does one per commit retry.
        //!
        //! Readers.  LOW gates the privilege hold-timeout
        //! (`stamp_is_expired_lowprio`, consulted by
        //! `try_register_privileged_tidstamp` / `i_am_privileged_now` /
        //! `fair_mode_blocks_me` — NORMAL and HIGHEST privilege never
        //! expires) and the starvation escape in `throw_if_starved_`.
        //! HIGHEST gates Rule 0 (a HIGHEST tagger strips a stuck foreign
        //! non-HIGHEST Reserved stamp) and Rule 0c (nobody below HIGHEST
        //! overwrites a HIGHEST tag).  They used to read a per-Linkage side
        //! word instead; carrying the class in the stamp
        //! removed it, along with its acquire load and the window in which
        //! it could disagree with the tag it described.
        //!
        //! STAMP_KIND_BITS = 2 carries the operation discriminator
        //! (NONE / BUNDLE / UNBUNDLE / Reserved) used by the same-op
        //! piggyback path; defaults to 0 (NONE) in stand-alone call
        //! sites so stamps stay bit-stable.  Reserved (=3) doubles as
        //! the per-Linkage privilege flag.
        //!
        //! Raw µs timestamps collide at ~1 MHz (same CPU can issue two
        //! Transactions in the same µs), which breaks the "older wins"
        //! comparison in tag_as_contender() and makes tag-ownership
        //! detection in the livelock probe ambiguous. Packing
        //! ProcessCounter::id (16 bits) into the upper bits makes every
        //! stamp unique per-thread.
        static constexpr int   STAMP_US_BITS      = 44;
        static constexpr int   STAMP_PRIO_BITS    = 2;
        static constexpr int   STAMP_KIND_BITS    = 2;
        static constexpr int   STAMP_TID_BITS     = 16;
        // Shifts are (US_BITS, US_BITS+2, US_BITS+4) = (44, 46, 48) — kind
        // and tid sit exactly where they did at us:45 + lowprio:1.
        static constexpr int   STAMP_PRIO_SHIFT   = STAMP_US_BITS;
        static constexpr int   STAMP_KIND_SHIFT
                                      = STAMP_PRIO_SHIFT + STAMP_PRIO_BITS;
        static constexpr int   STAMP_TID_SHIFT
                                      = STAMP_KIND_SHIFT + STAMP_KIND_BITS;
        static constexpr cnt_t STAMP_US_MASK      = (cnt_t{1} << STAMP_US_BITS) - 1;
        static constexpr cnt_t STAMP_KIND_MASK    = (cnt_t{1} << STAMP_KIND_BITS) - 1;
        static constexpr cnt_t STAMP_HIGHEST_MASK = cnt_t{1} << STAMP_PRIO_SHIFT;
        static constexpr cnt_t STAMP_LOWPRIO_MASK = cnt_t{1} << (STAMP_PRIO_SHIFT + 1);
#endif // KAME_STM_COMPACT_STATE

        //! Mask for ProcessCounter::id() at STAMP_TID_BITS width, used
        //! everywhere that compares `my_tid == ps.tid` / `stamp_tid(x)`.
        //! Under compact mode the underlying TID storage is 8-bit, so
        //! comparisons must mask the live counter to the same width.
        static constexpr uint32_t STAMP_TID_MASK_VAL =
            (STAMP_TID_BITS >= 32) ? 0xFFFFFFFFu
                                   : ((1u << STAMP_TID_BITS) - 1u);
        static inline uint16_t my_tid_lo() noexcept {
            return (uint16_t)((uint32_t)ProcessCounter::id() & STAMP_TID_MASK_VAL);
        }

        //! Monotonic µs counter. Uses steady_clock (not wall-clock
        //! gettimeofday), so the µs since boot normally fit in the 44-bit
        //! STAMP_US_BITS (~0.56 yr); beyond that the differences still hold.
        //! 64-bit even where cnt_t is 32 (KAME_STM_COMPACT_STATE): wait
        //! budgets, round deadlines and leases are absolute times on this
        //! clock, held in int64_t.  A stamp takes its low bits only
        //! (pack_stamp(), diff_us() mask them).  Returning cnt_t, it read
        //! below every deadline from 35.8 min after boot on, there: a budget
        //! never ran out, ScopedWaitBudget(0) slept behind a frozen peer for
        //! good, and a round begun just before the 32-bit value wrapped had a
        //! deadline it could never reach.
        static int64_t now_us() noexcept {
            return std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        }
        //! Sub-µs companion to now_us() — same steady_clock backend, ns
        //! resolution.  Used by `_neg_spin_block` for the spin-budget /
        //! deadline arithmetic where integer-µs underflows at high
        //! per-Linkage event counts (e.g. fs_period < 1 µs).
        //!
        //! NOT to be mixed with the packed `cnt_t` stamp / `stamp_us` /
        //! `diff_us_packed` API — those continue to live in µs.  This
        //! returns a raw int64_t (ns since steady_clock epoch); callers
        //! should subtract two now_ns() readings or compare against a
        //! pre-computed deadline_ns.  Range: ±292 yr → no wrap concern.
        static int64_t now_ns() noexcept {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        using StampKind = detail::StampKind;

        //! Build a packed stamp from (us, tid, optional kind).  At
        //! -O2/-O3 the masks fold into the surrounding instructions —
        //! zero cost on the atomic-load hot paths.
        static inline cnt_t pack_stamp(cnt_t us, uint16_t tid,
                                       uint8_t kind = 0) noexcept {
#if KAME_STM_COMPACT_STATE
            (void)kind; // sealed in compact mode
            return (us & STAMP_US_MASK)
                 | ((cnt_t)(tid & (uint16_t)STAMP_TID_MASK_VAL) << STAMP_TID_SHIFT);
#else
            return (us & STAMP_US_MASK)
                 | ((cnt_t{kind} & STAMP_KIND_MASK) << STAMP_KIND_SHIFT)
                 | (cnt_t{tid} << STAMP_TID_SHIFT);
#endif
        }
        //! Extract the µs field.  steady-clock µs is always positive so
        //! a plain mask suffices (no sign-extension).
        static inline cnt_t stamp_us(cnt_t x) noexcept {
            return x & STAMP_US_MASK;
        }
        static inline uint8_t stamp_kind(cnt_t x) noexcept {
#if KAME_STM_COMPACT_STATE
            (void)x;
            return 0; // kind sealed → always NONE in compact mode
#else
            return (uint8_t)(((uint64_t)x >> STAMP_KIND_SHIFT) & STAMP_KIND_MASK);
#endif
        }
        static inline uint16_t stamp_tid(cnt_t x) noexcept {
            // Cast to uint64_t before the shift: STAMP_TID_SHIFT is 48 in
            // full-width mode (would overflow a uint32_t shift) and 24
            // in compact mode (safe on uint64_t too).
            return (uint16_t)(((uint64_t)x >> STAMP_TID_SHIFT) & STAMP_TID_MASK_VAL);
        }
        //! True iff `x` carries the lowprio flag — set at Tx
        //! construction when the calling thread's priority is LOWEST,
        //! UI_DEFERRABLE, or SCRIPTING.  Propagates through `with_kind`
        //! and other stamp-manipulation helpers because they only
        //! touch the kind bits.  Used by the privilege hold-timeout
        //! to gate eviction: NORMAL / HIGHEST stamps are immune.
        static inline bool stamp_is_lowprio(cnt_t x) noexcept {
#if KAME_STM_COMPACT_STATE
            (void)x;
            return false; // lowprio sealed
#else
            return (x & STAMP_LOWPRIO_MASK) != 0;
#endif
        }
        //! True iff `x` belongs to a Tx that was at Priority::HIGHEST when it
        //! started.  The other half of the PRIO field; see the layout comment.
        //! Rule 0 / 0c / 0d read this and nothing else to decide a tag's
        //! class, so a stamp is self-describing and there is no second word
        //! to validate it against.  Sealed (always false) in compact mode,
        //! where the PRIO field does not exist -- the same way `is_priv_stamp`
        //! is sealed there, and with the same consequence: the priority
        //! overlay is simply inactive, peers fall back on age order.
        static inline bool stamp_is_highest(cnt_t x) noexcept {
#if KAME_STM_COMPACT_STATE
            (void)x;
            return false; // prio field sealed
#else
            return (x & STAMP_HIGHEST_MASK) != 0;
#endif
        }
        //! Set the LOW / HIGHEST bit of the PRIO field on a stamp.  Test
        //! helpers and hand-built stamps; ordinary construction goes through
        //! `now_us_tagged()`, which folds the whole field in at once.
        static inline cnt_t with_lowprio_flag(cnt_t stamp) noexcept {
#if KAME_STM_COMPACT_STATE
            return stamp; // no-op
#else
            return stamp | STAMP_LOWPRIO_MASK;
#endif
        }
        static inline cnt_t with_highest_flag(cnt_t stamp) noexcept {
#if KAME_STM_COMPACT_STATE
            return stamp; // no-op
#else
            return stamp | STAMP_HIGHEST_MASK;
#endif
        }
        //! True iff `x` is a stamp whose kind field is `Reserved` (=3),
        //! the per-Linkage privilege flag: its Tx has privilege on the
        //! Linkage that carries it.  Placed on the tags a Tx already has when
        //! the livelock probe says so, and with every new tag from then on;
        //! by HIGHEST and by a Tx that claims_all(), with every tag.
        //! Peers that see one on a Linkage they want to commit to yield
        //! instead of fighting for the CAS.  \sa fair_mode_blocks_me().
        static inline bool is_priv_stamp(cnt_t x) noexcept {
#if KAME_STM_COMPACT_STATE
            (void)x;
            return false; // kind sealed → no Reserved stamps possible
#else
            return stamp_kind(x) == (uint8_t)detail::StampKind::Reserved;
#endif
        }
        //! Modular µs difference: returns (now - past) mod 2^STAMP_US_BITS,
        //! interpreted as elapsed µs.  Inputs may be raw `now_us()` (64-bit)
        //! or already-masked stamps; correct as long as the true elapsed
        //! time is < 2^(STAMP_US_BITS-1) µs (101 days at 44 bits).
        static inline cnt_t diff_us(cnt_t now, cnt_t past) noexcept {
            return (cnt_t)((uint64_t)(now - past) & (uint64_t)STAMP_US_MASK);
        }
        //! Convenience: input is a packed stamp; extract us and diff.
        static inline cnt_t diff_us_packed(cnt_t now, cnt_t past_packed) noexcept {
            return diff_us(now, stamp_us(past_packed));
        }
        //! Signed µs difference between two packed stamps.
        //! Returns (stamp_us(a) - stamp_us(b)) interpreted as a signed
        //! STAMP_US_BITS-wide value, sign-extended to int64_t.
        //!   > 0 ⇒ a is younger (later) than b
        //!   < 0 ⇒ a is older (earlier) than b
        //!   = 0 ⇒ the same µs and the same thread
        //! Two threads can start in the same µs.  The smaller tid is then the
        //! older (±1), as in the TLA+ specs (`TagOlder`).  With 0 here, neither
        //! took the other's tags nor waited: each held some of the nodes both
        //! needed, neither could claim privilege, and both went round in
        //! bundle(), for seconds or longer.
        //! Wrap-safe: true delta must be < 2^(STAMP_US_BITS-1) µs.
        static inline int64_t signed_diff_us_packed(cnt_t a_packed,
                                                    cnt_t b_packed) noexcept {
            cnt_t u = diff_us(stamp_us(a_packed), stamp_us(b_packed));
            if( !u) {
                const int ta = stamp_tid(a_packed), tb = stamp_tid(b_packed);
                return (ta > tb) - (ta < tb);
            }
            constexpr cnt_t SIGN_BIT = cnt_t{1} << (STAMP_US_BITS - 1);
            return (int64_t)(((uint64_t)u ^ (uint64_t)SIGN_BIT)
                             - (uint64_t)SIGN_BIT);
        }
        //! Helper: read the calling thread's priority and return the PRIO
        //! field bits for it — LOW mask for LOWEST / UI_DEFERRABLE /
        //! SCRIPTING, HIGHEST mask for HIGHEST, 0 for NORMAL.  Used by
        //! `now_us_tagged()` to fold the class into the stamp at
        //! construction, which is the ONLY place it is read from the thread:
        //! everything downstream reads the stamp, so a stamp always reports
        //! the class the operation STARTED at even if the thread has since
        //! changed tier.  `getCurrentPriorityMode()` is a single
        //! thread-local read — negligible cost.
        static inline cnt_t prio_mask_for_current_priority() noexcept {
#if KAME_STM_COMPACT_STATE
            return (cnt_t)0; // prio field sealed in compact mode
#else
            switch(getCurrentPriorityMode()) {
            case Priority::LOWEST:
            case Priority::UI_DEFERRABLE:
            case Priority::SCRIPTING:  return STAMP_LOWPRIO_MASK;
            case Priority::HIGHEST:    return STAMP_HIGHEST_MASK;
            default:                   return (cnt_t)0;   // NORMAL
            }
#endif
        }
        //! `now_us()` with the current thread's ProcessCounter::id
        //! packed into the upper 16 bits, plus the PRIO field for its
        //! present priority.  Used at Transaction / Snapshot
        //! construction to stamp m_started_time; downstream consumers
        //! (per-Linkage tags, sleep stamps, CAS-claim of
        //! `s_privileged_tidstamp`) inherit the PRIO field
        //! transparently through `with_kind` / `strip_kind` (which only
        //! touch the kind bits).
        static inline cnt_t now_us_tagged() noexcept {
            return pack_stamp(now_us(), my_tid_lo())
                 | prio_mask_for_current_priority();
        }
        //! Kind-tagged variant: stamps op_kind into the 2-bit kind slot.
        //! Used by bundle/unbundle entry to advertise the in-flight op.
        //! The PRIO field is as in the no-kind variant.
        static inline cnt_t now_us_tagged(StampKind kind) noexcept {
            return pack_stamp(now_us(), my_tid_lo(), (uint8_t)kind)
                 | prio_mask_for_current_priority();
        }
        //! Replace the kind bits of an existing stamp, preserving us+tid.
        //! For stamping linkage with `m_started_time` + op kind.
        static inline cnt_t with_kind(cnt_t stamp, StampKind kind) noexcept {
#if KAME_STM_COMPACT_STATE
            (void)kind;
            return stamp; // no-op: kind sealed
#else
            constexpr cnt_t KIND_FIELD = STAMP_KIND_MASK << STAMP_KIND_SHIFT;
            return (stamp & ~KIND_FIELD)
                 | ((cnt_t{(uint8_t)kind} & STAMP_KIND_MASK) << STAMP_KIND_SHIFT);
#endif
        }
        //! Zero the kind bits — useful for "mine?" identity compares
        //! where two stamps differ only in kind (e.g. a Tx tagged its
        //! linkage with kind=BUNDLE earlier, now drops it after the
        //! ScopedOpKind has restored to NONE).
        static inline cnt_t strip_kind(cnt_t stamp) noexcept {
#if KAME_STM_COMPACT_STATE
            return stamp; // no-op: kind sealed
#else
            constexpr cnt_t KIND_FIELD = STAMP_KIND_MASK << STAMP_KIND_SHIFT;
            return stamp & ~KIND_FIELD;
#endif
        }

        //! Whether the stamp represents an active (currently-tagged) Tx
        //! on its slot.  Release clears the slot to 0
        //! (drop_tags_n_privilege), so a non-zero word always means
        //! "some Tx is currently tagged here".
        static inline bool is_active_stamp(cnt_t stamp) noexcept {
            return stamp != 0;
        }

        //=====================================================================
        // Fair-mode escape API. State + accessors are owned by
        // NegotiationCounter; bodies live out-of-class in transaction_neg_impl.h
        // (template member definitions). The per-thread livelock-probe
        // window state lives on the non-template `LivelockProbe` class
        // (see above) because Apple clang / arm64 has a wrapper-emission
        // bug for template static `thread_local`.
        //=====================================================================
        //! Globally registered "privileged TID+stamp" for the fair-mode
        //! escape with KAME_PER_LINKAGE_PRIVILEGE=0; always 0 by default,
        //! where the Reserved stamp on a Linkage takes its place.
        //! Set by `try_register_privileged_tidstamp`, cleared by
        //! `release_privileged_tidstamp`. C++17 inline static so it has
        //! exactly one instance per `Node<XN>` instantiation (KAME only
        //! instantiates `Node<XNode>`, so effectively one global).
        alignas(KAME_CACHE_LINE) static inline std::atomic<cnt_t>
            s_privileged_tidstamp{0};

        static int64_t min_privilege_age_us(Priority pr) noexcept;
        //! True iff `stamp` is a LOW-priority priv stamp (lowprio bit
        //! set; LOWEST / UI_DEFERRABLE / SCRIPTING) older than
        //! `min_privilege_age_us(SCRIPTING) + KAME_STM_PRIV_MAX_HOLD_US`.
        //! NORMAL / HIGHEST stamps never carry the lowprio bit and
        //! are never reported expired — measurement / driver-critical
        //! Tx keep their privilege uninterrupted regardless of duration.
        //!
        //! Consulted by `try_register_privileged_tidstamp` (to allow
        //! eviction of a stuck low-priority global holder),
        //! `i_am_privileged_now` (so the holder itself stops claiming
        //! priv past its timeout) and `fair_mode_blocks_me` (so peers
        //! treat a dead Reserved stamp on a per-Linkage slot as empty).
        //! Keeping all three in sync is critical — a divergence would
        //! leave per-Linkage stamps that no peer can overwrite.
        static bool    stamp_is_expired_lowprio(cnt_t stamp) noexcept;
        static bool    try_register_privileged_tidstamp(Priority pr,
                                                        cnt_t tidstamp,
                                                        int sig_C = 1) noexcept;
        static void    release_privileged_tidstamp(cnt_t my_tidstamp) noexcept;
        //! Decrement the global `s_num_privileged_threads` counter,
        //! paired with the increment in the per-Tx privilege claim
        //! path of `_negotiate_internal`.  Called from
        //! `Snapshot::drop_tags_n_privilege`.
        static void    release_priv_count_slot() noexcept;
        //! The increment that pairs with it.
        static void    add_priv_count_slot() noexcept;
        //! Whether some other Tx currently blocks us via the fair-mode
        //! privilege mechanism.  With KAME_PER_LINKAGE_PRIVILEGE=1
        //! (default), the per-Linkage `m_transaction_started_time`
        //! slot's kind field is consulted (Reserved = "peer holds
        //! privilege on THIS Linkage").  With =0, the global
        //! `s_privileged_tidstamp` slot is checked.  Either way the
        //! returned bool has the same meaning: "another Tx will get
        //! the CAS first, yield".
        //!
        //! `link` is optional (defaults to nullptr): callers that
        //! cannot point at a specific Linkage will get `false` under
        //! the per-Linkage mode (no link → no check); the global
        //! mode ignores the arg.  Pass `m_link.get()` whenever
        //! available so the per-Linkage path can do its work.
        static bool    fair_mode_blocks_me(
                           cnt_t tidstamp,
                           const Linkage *link = nullptr) noexcept;
        //! Returns true iff this thread currently holds privilege on
        //! `link` (per-Linkage Reserved stamp matches our identity).
        //! Distinct from `Snapshot::m_registered_privileged` which
        //! can be stale after preemption — a peer's older Tx may
        //! have overwritten our Reserved stamp via
        //! `tag_as_contender`, and nobody tells us.
        //! Strong-mode acquire decisions must read the slot itself.
        static bool    i_am_privileged_now(
                           cnt_t my_tidstamp,
                           const Linkage *link = nullptr) noexcept;

        //! Per-priority livelock-probe parameters (retry threshold + label).
        //! Only the name survives.  The `retry_threshold` field that used to
        //! sit here was the per-priority livelock-probe threshold, and it has
        //! been dead since 30a0ab0a5 (2026-05-10) replaced it in the verdict
        //! with `retry_thresh_dyn = clamp(sig_C*2, 3, hardware_concurrency())`
        //! — a contention-derived bound rather than a priority-derived one.
        //! The field stayed behind and was still being printed, which read as
        //! though priority governed claim eligibility when it no longer does.
        struct PriorityProbeInfo {
            const char *name;
        };
        static PriorityProbeInfo priority_probe_info(Priority pr) noexcept;

        //! Livelock probe tick.  Body references
        //! `Transactional::LivelockProbe::state()` (TLS, kept on the
        //! non-template helper class for DSO portability).  Returns
        //! true iff this tick concluded `verdict=LIVELOCK`.
        static bool livelock_probe_tx_tick(const void *linkage,
                                           uint32_t my_tx_retries,
                                           uint64_t tx_commit_count,
                                           int tags_owned,
                                           int tags_total,
                                           int sig_C,
                                           int64_t tx_age_us,
                                           Priority prio) noexcept;

        //=====================================================================
        // Sleep-slot infrastructure for negotiate_sleep / notify_n_contenders.
        //=====================================================================
        //! Cache-line aligned so adjacent slots don't false-share when
        //! two notifier threads on different cores touch neighbouring
        //! indices. KAME_CACHE_LINE matches the ABI L1d line size
        //! (64/128/256 by arch); the previous fixed `alignas(128)` was
        //! correct on x86 and Apple Silicon but oversized for x86 and
        //! undersized for A64FX.
        struct alignas(KAME_CACHE_LINE) NegotiateSleepSlot {
            //! Futex-style timed wait-on-address (mutex-less on macOS;
            //! std mutex+condvar fallback elsewhere).  Replaces the
            //! former {std::mutex + std::condition_variable + bool
            //! notified} trio: the kernel value-compare on the cell's
            //! generation closes the lost-wakeup window the mutex used
            //! to guard, and the generation subsumes the `notified`
            //! flag (no reset race).  See xwaitcell.h and
            //! negotiate_sleep for the gen()/wait()/wake_one() protocol.
            XWaitCell cell;
            //! Kind (0=NONE, 1=BUNDLE, 2=UNBUNDLE, 3=Reserved)
            //! the sleeping thread is going to commit.  Published right
            //! before sleeping; read (lock-free, best-effort) by
            //! `notify_n_contenders` to bias wake-up toward the kind
            //! that the notifier is about to commit.
            std::atomic<uint8_t> op_kind{0};
            //! Tenant verification stamp = sleeper's started_time
            //! (tid+kind+us packed).  Published right before
            //! `cell.wait`, cleared to 0 right after.  Wakers compare
            //! this against their intended target (the linkage slot
            //! value for targeted wake, or the tid bit for bitset wake)
            //! to avoid notifying the wrong thread on `tid % N_SLOTS`
            //! hash collisions.  Read lock-free: a racy mismatch only
            //! mis-targets a wake (the intended thread falls back to its
            //! natural timeout), never corrupts state — exactly the
            //! tolerance the mutex'd version already accepted.
            //!
            //! Type is `cnt_t` (NOT a fixed uint64_t): in
            //! KAME_STM_COMPACT_STATE mode cnt_t is int32_t, so this
            //! atomic is lock-free on i486 (no CMPXCHG8B).  A hardcoded
            //! atomic<uint64_t> here would emit __atomic_store_8 /
            //! __atomic_load_8 libcalls on i486 and break the
            //! libatomic-free build (the stamp only ever holds a
            //! `started_time`, which is cnt_t, so no range is lost).
            std::atomic<cnt_t> stamp{0};
        };
        static constexpr int NEGOTIATE_SLEEP_SLOTS = 512;
        static inline NegotiateSleepSlot s_sleep_slots[NEGOTIATE_SLEEP_SLOTS]{};

        //! \param us_override When nonzero, the physical wait length in µs,
        //!        used instead of `ms_timeout * KAME_NEG_SLEEP_US_PER_MS`.
        //!        Exists so a wait budget can clamp a sleep to sub-millisecond
        //!        precision: the budget is a µs quantity and the ms ladder
        //!        cannot express "300 µs left".  Zero (the default) reproduces
        //!        the previous behaviour exactly.
        static void negotiate_sleep(int ms_timeout, cnt_t my_stamp,
                                    unsigned us_override = 0) noexcept;

        //! Wake up to `n` sleeping threads whose TIDs are set in
        //! `tid_bitset`.  When `preferred_kind` is in {1,2}, prefer
        //! slots whose stored `op_kind == preferred_kind` in a first
        //! pass before walking the rest in a second pass.  Pass
        //! 0xFFu for "no preference" (default).
        static void notify_n_contenders(const TidBitset &tid_bitset,
                                        int n,
                                        uint8_t preferred_kind = 0xFFu) noexcept;
        static void try_notify_n_contenders(const TidBitset &tid_bitset,
                                            int n,
                                            uint8_t preferred_kind = 0xFFu) noexcept;
        // `notify_older_sleepers` was removed: the broad 512-slot
        // scan it performed before every CV-sleep cost ~3.5x the
        // throughput at MAX=2.  The CV-sleep call site now does a
        // targeted wake on the single TID identified by reading the
        // blocking Linkage's `m_transaction_started_time` stamp —
        // no scan, O(1) cost, and the blocker is the only thread
        // whose progress we depend on.

        //! Sum of per-thread "in Tx" counters. See
        //! detail::num_threads_running for the design rationale. Hot
        //! path increments via AcquireOneCount; this read is only used
        //! inside `_negotiate_internal`.
        static unsigned int numThreadsRunning(
            unsigned int ceiling = ~0u) noexcept {
            return detail::num_threads_running(ceiling);
        }

        //! RAII acquire: bumps this thread's per-thread counter iff
        //! this is the outermost Transaction/Snapshot on the thread
        //! AND we are not inside a ReleaseOneCount (sleeping) scope.
        //! Nested Transactions share the same running-slot — the
        //! thread is one runner regardless of depth.
        //!
        //! Memory ordering: `memory_order_release` (vs the prior
        //! `relaxed`) pairs with the `acquire` load on the reader
        //! side (`num_threads_running_impl`).  On x86 this is the
        //! same instruction (LOCK XADD is intrinsically acq_rel); on
        //! ARM it adds a STLR-style barrier.  The release matters
        //! across NUMA nodes: under `relaxed` on multi-socket NUMA x86_64 the v value
        //! could appear stale for tens of µs across sockets, and the
        //! adaptive heuristics in `_negotiate_internal` would misjudge
        //! the running count and over-fire wake/sleep transitions.
        //! With release/acquire pairing the staleness window collapses
        //! to the hardware cache coherency RTT (sub-µs).
        struct DECLSPEC_KAME AcquireOneCount {
            AcquireOneCount() {
                if(++*detail::s_tx_nest == 1 && *detail::s_sleep_nest == 0)
                    detail::my_runner_counter().v
                        .fetch_add(1, std::memory_order_release);
            }
            //! Move disarms the source so the running-slot release fires
            //! exactly once.  This lets Transaction hold an AcquireOneCount
            //! BY VALUE (no per-Tx heap allocation) yet stay movable.
            AcquireOneCount(AcquireOneCount &&o) noexcept : m_armed(o.m_armed) {
                o.m_armed = false;
            }
            ~AcquireOneCount() { release(); }
            //! Release the running slot now (idempotent).  finalizeCommitment
            //! calls this to yield the slot before the post-commit messaging,
            //! the way it formerly reset the unique_ptr.
            void release() noexcept {
                if( !m_armed) return;
                m_armed = false;
                if(--*detail::s_tx_nest == 0 && *detail::s_sleep_nest == 0)
                    detail::my_runner_counter().v
                        .fetch_sub(1, std::memory_order_release);
            }
            AcquireOneCount(const AcquireOneCount &) = delete;
            AcquireOneCount &operator=(const AcquireOneCount &) = delete;
            AcquireOneCount &operator=(AcquireOneCount &&) = delete;
        private:
            bool m_armed = true;
        };
        //! RAII yield of the running slot for the duration of a sleep
        //! inside _negotiate_internal. Pairs with the TLS nest counters
        //! so nested sleep scopes don't double-decrement.
        //!
        //! Same `memory_order_release` rationale as `AcquireOneCount`.
        struct DECLSPEC_KAME ReleaseOneCount {
            ReleaseOneCount() {
                if(++*detail::s_sleep_nest == 1 && *detail::s_tx_nest > 0)
                    detail::my_runner_counter().v
                        .fetch_sub(1, std::memory_order_release);
            }
            ~ReleaseOneCount() {
                if(--*detail::s_sleep_nest == 0 && *detail::s_tx_nest > 0)
                    detail::my_runner_counter().v
                        .fetch_add(1, std::memory_order_release);
            }
        };
    };

    //! Generates a serial number assigned to bundling and transaction.\n
    //! During a transaction, a serial is used for determining whether Payload or PacketList should be cloned.\n
    //! During bundle(), it is used to prevent infinite loops due to unbundle()-ing itself.
    struct DECLSPEC_KAME SerialGenerator {
        enum : int64_t {SERIAL_NULL = 0};
        struct cnt_t {
            cnt_t() noexcept {
                m_var = (int64_t)ProcessCounter::id(); // thread ID in lower 16 bits
            }
            operator int64_t() const noexcept {return m_var;}
            //48bit counter in upper bits + 16bit thread ID in lower 16 bits.
            cnt_t &operator++(int) noexcept {
                m_var = int64_t(uint64_t(m_var) + uint64_t(int64_t(1) << 16));
                return *this;
            }
            int64_t m_var;
        };
        static int64_t current() noexcept {
            return detail::tls_serial->v;
        }
        //! Generates a new serial, optionally advancing the counter past \a last_serial.
        //! When \a last_serial is provided, the counter is advanced to at least
        //! last_serial's counter + 1 (Lamport clock), ensuring temporal ordering.
        static int64_t gen(int64_t last_serial = SERIAL_NULL) noexcept {
            auto &m = detail::tls_serial->v;
            int64_t last_counter = last_serial & ~int64_t(0xFFFF);
            if(int64_t(uint64_t(last_counter) - uint64_t(m & ~int64_t(0xFFFF))) > 0)
                m = last_counter | (m & int64_t(0xFFFF));
            m = int64_t(uint64_t(m) + uint64_t(int64_t(1) << 16));  // equiv. cnt_t::operator++
            return m;
        }
    };
    //! A class wrapping Packet and providing indice and links for lookup.\n
    //! If packet() is absent, a super node should have the up-to-date Packet.\n
    //! If hasPriority() is not set, Packet in a super node may be latest.
    struct DECLSPEC_KAME PacketWrapper : public atomic_countable {
        //! Tag to disable load_shared_() at compile time — use scoped_atomic_view instead.
        using load_shared_disabled_tag = void;
        PacketWrapper(const local_shared_ptr<Packet> &x, int64_t bundle_serial) noexcept;
        //! creates a wrapper not containing a packet but pointing to the upper node.
        //! \param[in] bp \a m_link of the upper node.
        //! \param[in] reverse_index The index for this node in the list of the upper node.
        PacketWrapper(const local_shared_ptr<Linkage> &bp, int reverse_index, int64_t bundle_serial) noexcept;
        PacketWrapper(const PacketWrapper &x, int64_t bundle_serial) noexcept;
        bool hasPriority() const noexcept { return m_reverse_index == (int)PACKET_STATE::PACKET_HAS_PRIORITY; }
        const local_shared_ptr<Packet> &packet() const noexcept {return m_packet;}
        local_shared_ptr<Packet> &packet() noexcept {return m_packet;}

        //! Points to the upper node that should have the up-to-date Packet when this lacks priority.
        local_shared_ptr<Linkage> bundledBy() const noexcept {return m_bundledBy.lock();}
        //! True iff the bundled-by back-reference names \a l's control
        //! block, tested WITHOUT a weak->strong promotion (see
        //! local_weak_ptr::same_control_block).  \a l must be a live
        //! handle (refcnt >= 1); the reverseLookupWithHint fast path uses
        //! this to recognise "parent is the lookup root" and short-circuit
        //! to the root packet without paying the promote/release RMW pair.
        bool bundledBySameAs(const local_shared_ptr<Linkage> &l) const noexcept {
            return m_bundledBy.same_control_block(l);
        }
        //! The index for this node in the list of the upper node.
        int reverseIndex() const noexcept {return m_reverse_index;}
        void setReverseIndex(int i) noexcept {m_reverse_index = i;}

        void print_() const;
        local_weak_ptr<Linkage> const m_bundledBy;
        local_shared_ptr<Packet> m_packet;
        int m_reverse_index;
        int64_t m_bundle_serial;
        enum class PACKET_STATE : int { PACKET_HAS_PRIORITY = -1};

        PacketWrapper(const PacketWrapper &) = delete;
    };
    // (Contention-observation bitset moved to the non-template
    //  `Transactional::TidBitset` class above; Snapshot::m_tid_bitset
    //  holds an instance.)

    // KAME_LEASE_NS_BASE and other tuning macros live in
    // transaction_definitions.h.

    //! `atomic_weakable` marker → combined-alloc + weak_refcnt
    //! semantics for `local_shared_ptr<Linkage>` / `local_weak_ptr<Linkage>`.
    //! Empty base, zero size overhead (EBO).  Allocate via
    //! `make_local_shared<Linkage>()`.
    struct DECLSPEC_KAME Linkage
        : public atomic_shared_ptr<PacketWrapper>,
          public atomic_weakable {
        using atomic_shared_ptr<PacketWrapper>::operator=;
        Linkage() noexcept : atomic_shared_ptr<PacketWrapper>(),
            m_transaction_started_time(0),
            m_priority_state(packPriority(0, KAME_LEASE_NS_BASE / 1000, 0)),
            m_recent_ops_state(0) {}
        ~Linkage() {this->reset(); } //Packet should be freed before memory pools.
        atomic<typename NegotiationCounter::cnt_t> m_transaction_started_time;

        //! (A per-Linkage `m_priv_owner_prio` side word used to live here,
        //! carrying [15:0] = holder tid, bit 16 = "holder is HIGHEST", because
        //! the stamp's one priority bit was `lowprio` and the 64-bit layout was
        //! full.  Widening that bit into the 2-bit PRIO field -- one bit taken
        //! from the µs range, 45 -> 44 -- made every stamp self-describing and
        //! deleted this word, its release/release pre-publish ordering, its
        //! acquire load on three read paths, and the whole tid-validation
        //! fallback that existed only because a word and the tag it described
        //! could disagree.)

        //! Transaction-commit counter — bumped in
        //! `Transaction<XN>::finalizeCommitment()` by the iterate_commit
        //! winner. Counts **successful Transactions** rooted at this
        //! linkage (not individual CAS ops inside a single tx).
        //! The livelock probe in _negotiate_internal and
        //! numTransactionsCommitted() read it while a winner bumps it,
        //! so every access is a relaxed atomic: the same load and store
        //! instructions as before, minus the data race. The bump is a
        //! load + store, not an RMW, so two winners whose
        //! finalizeCommitment() overlap can lose one count (ThreadSanitizer
        //! saw such a write/write pair). Its readers only difference it
        //! over time, so that is harmless. Pointer-width, like the other
        //! detail::diag_counter_t counters: atomic<uint64_t> is not
        //! lock-free on the no-DCAS hosts. There it wraps after 2^32
        //! commits, which the probe's unsigned delta reads as progress.
        mutable std::atomic<detail::diag_counter_t> m_tx_commit_count{0};

        // Implicit commit-lease. within a certain window after the
        // current wrapper was installed, the committing TID holds a soft lease —
        // a subsequent negotiate() call from the same TID skips the msec-sleep
        // path so it can chain a follow-up commit attempt immediately. Lease
        // auto-expires by wall-clock; no explicit release. Override via
        // -DKAME_PRIORITY_LEASE_DISABLE (knob lives in transaction_definitions.h).
        //! Packed per-Linkage priority/lease state. One 64-bit atomic holds
        //! three fields that are always read together on the fast path:
        //!
        //!   bits  0..15 :  tid       — last committer TID (lower 16 bits of
        //!                              ProcessCounter::id()).
        //!   bits 16..31 :  lease_us  — adaptive lease window in µs,
        //!                              clamped to [KAME_LEASE_US_MIN,
        //!                              KAME_LEASE_US_MAX] (default
        //!                              1..10 µs).
        //!   bits 32..63 :  start_us  — start time of the transaction with
        //!                              which this TID became the committer
        //!                              (µs since counter epoch); its next
        //!                              commits do not renew it.
        //!                              32 bits wraps at ~71 min;
        //!                              age diffs use unsigned modular
        //!                              subtraction so wrap is transparent
        //!                              for windows < 35 min.
        //!
        //! Packing keeps the three fields on one cache line and makes the
        //! negotiate() fast path a single atomic load + shifts instead of
        //! three separate atomic loads (one per former field). Writes are
        //! relaxed-store or CAS via the pack/unpack helpers below.
        // Storage type follows KAME_STM_COMPACT_STATE: 64-bit on hosts
        // with lock-free 64-bit atomics, 32-bit fallback otherwise.
        // The packPriority / unpackPriority helpers below adapt the
        // bit layout accordingly so the PriorityState struct interface
        // is preserved across modes.
#if KAME_STM_COMPACT_STATE
        atomic<uint32_t> m_priority_state;
#else
        atomic<uint64_t> m_priority_state;
#endif

        //! Log of the operations that have lately succeeded on this Linkage,
        //! for the spin gate (`_neg_spin_block`): how often BUNDLE and UNBUNDLE
        //! alternate here.  Written by record_successful_op() where an operation
        //! has been published, not where the Linkage is tagged.  The last writer
        //! wins, which is good enough for a hint.
        //!
        //! Time is divided into windows of KAME_KIND_WINDOW_US.  The current and
        //! the previous window are kept, and rotated when the clock enters a new
        //! one, so older events drop out by themselves.  An operation of the same
        //! kind as the one before it is not counted, so a count is the number of
        //! alternations ("flips"); a Linkage with BUNDLE only, or UNBUNDLE only,
        //! stays at 1.  The reader takes 2 * window / (sum of both counts) as the
        //! period of the alternation.
        //!
        //! The epoch of the previous window is that of the current one minus 1,
        //! and is not stored.  With delta = (epoch now − cur_epoch) & 0xFF:
        //!   delta == 0: both counts are live.
        //!   delta == 1: cur_count is the previous window's; prev_count is stale.
        //!   delta >= 2: both are stale.
        //!
        //! The layout is given with the RSO_* constants below.
        // Only consumed when KAME_ENABLE_SPIN_BAND_GATE; force-disabled
        // under compact mode (the 64-bit packed layout doesn't fit).
        // Storage shrinks to uint32_t there to avoid pulling in a DCAS.
#if KAME_STM_COMPACT_STATE
        atomic<uint32_t> m_recent_ops_state;
#else
        atomic<uint64_t> m_recent_ops_state;
#endif
        // 64-bit layout (LSB → MSB):
        //   bits  0..15  cur_count        — merged flip count for the
        //                                   current window (16-bit
        //                                   saturating; same-kind
        //                                   consecutive events filtered
        //                                   out at record time so this
        //                                   is the true flip count).
        //   bits 16..31  prev_count       — flip count for previous window.
        //   bits 32..39  cur_epoch        — (now_us / KAME_KIND_WINDOW_US) & 0xFF.
        //   bits 40..41  latest_kind      — StampKind of last published op
        //                                   (BUNDLE / UNBUNDLE; NONE never
        //                                   stored, Reserved unused here).
        //   bits 42..63  latest_timestamp — sub-µs timestamp at unit
        //                                   (KAME_KIND_WINDOW_NS / 65536) ≈
        //                                   2 ns @ WINDOW_US=128; 22 bits
        //                                   gives a ~8 ms visible window.
        //                                   The denominator 65536 = 2^16
        //                                   matches the 16-bit count
        //                                   saturation: at count=65535 the
        //                                   inter-flip period (= 2·WINDOW_NS
        //                                   / count) is ~4 ns, so the
        //                                   timestamp must resolve below
        //                                   that to distinguish back-to-back
        //                                   events.
        static constexpr int     RSO_CUR_COUNT_SHIFT       = 0;
        static constexpr int     RSO_PREV_COUNT_SHIFT      = 16;
        static constexpr int     RSO_CUR_EPOCH_SHIFT       = 32;
        static constexpr int     RSO_LATEST_KIND_SHIFT     = 40;
        static constexpr int     RSO_LATEST_TIMESTAMP_SHIFT = 42;
        static constexpr uint64_t RSO_COUNT_MASK            = 0xFFFFULL;            // 16 bits
        static constexpr uint64_t RSO_EPOCH_MASK            = 0xFFULL;              //  8 bits
        static constexpr uint64_t RSO_LATEST_KIND_MASK      = 0x3ULL;               //  2 bits
        static constexpr uint64_t RSO_LATEST_TIMESTAMP_MASK = (1ULL << 22) - 1ULL;  // 22 bits

        //! Record a successfully-published op.  Filters out same-kind
        //! consecutive events (so count == flip count); rotates
        //! windows on wall-clock crossing; increments cur_count
        //! (saturating at 65535).  Updates latest_kind and
        //! latest_timestamp.
        //!
        //! Body compiled out when KAME_ENABLE_SPIN_BAND_GATE=0 (see
        //! transaction_definitions.h) — call sites in transaction_impl.h
        //! are also guarded so the template is never instantiated.
        template <class NC>
        void record_successful_op(typename NC::cnt_t stamp_with_kind) noexcept {
#if KAME_ENABLE_SPIN_BAND_GATE
            const uint8_t my_kind =
                (uint8_t)NC::stamp_kind(stamp_with_kind) & 0x3u;
            // NONE / Reserved are not publish kinds; skip.
            if(my_kind != (uint8_t)detail::StampKind::BUNDLE
               && my_kind != (uint8_t)detail::StampKind::UNBUNDLE)
                return;
            const uint64_t old_fs = m_recent_ops_state.load(
                std::memory_order_relaxed);
            const uint8_t  prior_kind = (uint8_t)((old_fs >> RSO_LATEST_KIND_SHIFT)
                                                   & RSO_LATEST_KIND_MASK);
            // Same-kind consecutive (BB or UU) does NOT increment
            // cur_count — keeping `cur_count == true flip count`
            // semantics so the LOW/HIGH band keeps measuring the
            // alternation rate, not the raw publish rate.  But we
            // still write the FRESH timestamp + latest_kind below:
            // the spin block's recency check (`end_ts -
            // ro_timestamp < ro_timelimit`) wants the LATEST publish
            // time, and dropping the entire update on BB would leave
            // ro_timestamp frozen at the first B — misleading peers
            // into reading a stale "X us ago" when the actual last B
            // is right now.
            const bool same_kind = (prior_kind == my_kind && old_fs != 0);
            const uint64_t now_us = (uint64_t)NC::stamp_us(stamp_with_kind);
            const uint8_t  new_epoch = (uint8_t)((now_us / KAME_KIND_WINDOW_US) & 0xFFu);
            const uint8_t  cur_epoch = (uint8_t)((old_fs >> RSO_CUR_EPOCH_SHIFT)
                                                  & RSO_EPOCH_MASK);
            // Sub-µs `new_timestamp`: encoded in
            // (KAME_KIND_WINDOW_NS / 65536) ≈ 2 ns units at
            // WINDOW_US=128.  22-bit field thus spans a ~8 ms
            // visible window.  Denominator 65536 = 2^16 matches
            // the 16-bit count saturation (see RSO_COUNT_MASK).
            const uint64_t now_ns_val = (uint64_t)NC::now_ns();
            // Floor unit at 1 ns so very short windows
            // (KAME_KIND_WINDOW_NS < 65536) don't trigger div-by-zero.
            // Same clamp on the reader side in `_neg_spin_block`.
            constexpr uint64_t TS_UNIT_NS_RAW = (uint64_t)KAME_KIND_WINDOW_NS / 65536u;
            constexpr uint64_t TS_UNIT_NS = TS_UNIT_NS_RAW < 1u ? 1u : TS_UNIT_NS_RAW;
            const uint64_t new_timestamp = (now_ns_val / TS_UNIT_NS)
                                            & RSO_LATEST_TIMESTAMP_MASK;

            // Window-rotation logic.  Build the new (cur, prev) state
            // before reapplying the increment.
            uint64_t cur_count, prev_count;
            if(old_fs == 0) {
                cur_count = prev_count = 0;
            } else {
                const uint8_t delta = (uint8_t)((new_epoch - cur_epoch) & 0xFFu);
                if(delta == 0) {
                    // Same window — keep cur and prev as-is.
                    cur_count  = (old_fs >> RSO_CUR_COUNT_SHIFT)  & RSO_COUNT_MASK;
                    prev_count = (old_fs >> RSO_PREV_COUNT_SHIFT) & RSO_COUNT_MASK;
                } else if(delta == 1) {
                    // Single rotate: previous cur → new prev, cur clears.
                    prev_count = (old_fs >> RSO_CUR_COUNT_SHIFT) & RSO_COUNT_MASK;
                    cur_count  = 0;
                } else {
                    // delta >= 2 — both prior windows are stale; reset.
                    cur_count = prev_count = 0;
                }
            }

            // Saturating increment of cur_count — skipped on
            // same-kind consecutive (= cur_count tracks flips only).
            if(!same_kind && cur_count < RSO_COUNT_MASK)
                ++cur_count;

            // Diagnostic only — flip count went to count slot.
            // record_linkage_flip is for genuine kind transitions,
            // so suppress on same-kind too.
            if(!same_kind && prior_kind != 0) {
                NegSite::record_linkage_flip(prior_kind, my_kind, 0);
            }

            const uint64_t new_fs =
                 (cur_count  << RSO_CUR_COUNT_SHIFT)
                | (prev_count << RSO_PREV_COUNT_SHIFT)
                | ((uint64_t)new_epoch << RSO_CUR_EPOCH_SHIFT)
                | ((uint64_t)my_kind << RSO_LATEST_KIND_SHIFT)
                | (new_timestamp << RSO_LATEST_TIMESTAMP_SHIFT);
            // Release matches the acquire-loads at gate-return decision
            // (_negotiate_internal) and band-gate spin (transaction_neg_impl.h).
            // Without release, the reader's acquire has no synchronizes-with
            // edge — the kind tag and timestamp in the packed word may
            // arrive out of order from the writer's other publishes
            // (atomic_shared_ptr CAS) on weakly-ordered platforms (ARM64).
            m_recent_ops_state.store(new_fs, std::memory_order_release);
#else
            (void)stamp_with_kind;
#endif // KAME_ENABLE_SPIN_BAND_GATE
        }
        struct PriorityState {
            uint16_t tid;
            uint16_t lease_us;
            uint32_t start_us;
        };
#if KAME_STM_COMPACT_STATE
        // 32-bit packed layout: [start_us:16 | lease_us:8 | tid:8].
        // start_us window = 65 ms (modular diffs safe below ~32 ms,
        // well above the lease range of KAME_LEASE_US_MIN..MAX µs).
        // lease_us clamped to 0..255 µs (KAME_LEASE_US_MAX is 10 µs by
        // default — comfortably within range).
        // tid mod 256: collisions degrade owner-skip heuristic only,
        // never break commit correctness (see KAME_STM_COMPACT_STATE
        // analysis comment).
        using priority_raw_t = uint32_t;
        static inline priority_raw_t packPriority(uint16_t tid, uint16_t lease_us,
                                                  uint32_t start_us) noexcept {
            return ((priority_raw_t)(start_us & 0xFFFFu) << 16)
                 | ((priority_raw_t)(lease_us & 0xFFu)  <<  8)
                 |  (priority_raw_t)(tid      & 0xFFu);
        }
        static inline PriorityState unpackPriority(priority_raw_t raw) noexcept {
            return PriorityState{
                (uint16_t)(raw & 0xFFu),
                (uint16_t)((raw >> 8) & 0xFFu),
                (uint32_t)((raw >> 16) & 0xFFFFu)
            };
        }
#else
        using priority_raw_t = uint64_t;
        static inline priority_raw_t packPriority(uint16_t tid, uint16_t lease_us,
                                                  uint32_t start_us) noexcept {
            return ((uint64_t)start_us << 32)
                 | ((uint64_t)lease_us << 16)
                 | (uint64_t)tid;
        }
        static inline PriorityState unpackPriority(priority_raw_t raw) noexcept {
            return PriorityState{
                (uint16_t)(raw & 0xFFFFu),
                (uint16_t)((raw >> 16) & 0xFFFFu),
                (uint32_t)(raw >> 32)
            };
        }
#endif
        //! Fast-path load of the packed priority/lease state. Relaxed by
        //! default: m_priority_state is self-contained (consumers use the
        //! unpacked fields directly and don't infer order on any other
        //! memory from this load), and on every caller's hot path a
        //! wrapper-CAS (acq_rel) has already executed, so the thread
        //! naturally observes post-CAS state without needing another
        //! acquire fence. Callers that specifically need acquire can pass
        //! std::memory_order_acquire.
        PriorityState loadPriority(std::memory_order mo = std::memory_order_relaxed)
            const noexcept {
            return unpackPriority(m_priority_state.load(mo));
        }
        //! Store a new packed state (relaxed; lease adaptation is advisory).
        void storePriority(PriorityState ps,
                           std::memory_order mo = std::memory_order_relaxed) noexcept {
            m_priority_state.store(packPriority(ps.tid, ps.lease_us, ps.start_us), mo);
        }
        //! CAS on the packed state. Succeeds only if the whole 64-bit word
        //! hasn't changed since \p expected was read. On failure, refreshes
        //! \p expected to the current observed value.
        bool casPriority(PriorityState &expected, PriorityState desired) noexcept {
            priority_raw_t e = packPriority(expected.tid, expected.lease_us, expected.start_us);
            priority_raw_t d = packPriority(desired.tid,  desired.lease_us,  desired.start_us);
            if(m_priority_state.compare_set_strong(e, d)) return true;
            expected = unpackPriority(m_priority_state.load(std::memory_order_acquire));
            return false;
        }

        void tags_successful_cas(typename NegotiationCounter::cnt_t started_time = {}) noexcept {
#if defined(KAME_STM_DISABLE_BACKOFF) && KAME_STM_DISABLE_BACKOFF
            (void)started_time;
            return;
#else
            auto ps = loadPriority();
            // Build the desired tuple. Keep ps.start_us when the owner TID
            // hasn't changed — a same-owner re-commit doesn't count as a
            // fresh lease start, so we avoid differing start_us values
            // making `desired != ps` spuriously true on every call. lease_us
            // is always preserved (owner change doesn't reset the Linkage's
            // contention profile).
            // Mask at STAMP_TID_BITS so the comparison vs ps.tid (the
            // truncated stored TID) is consistent in both compact and
            // full-width modes.
            uint16_t my_tid = Node<XN>::NegotiationCounter::my_tid_lo();
            PriorityState desired{ my_tid, ps.lease_us, ps.start_us };
            if(my_tid != ps.tid) {
                // started_time is a tid-packed stamp; unpack the µs
                // component before feeding into the 32-bit µs field.
                desired.start_us = started_time
                    ? Node<XN>::NegotiationCounter::stamp_us(started_time)
                    : Node<XN>::NegotiationCounter::now_us();
            }
            // Only store when something actually changed. The 64-bit
            // packed compare is one instruction; skipping the store on
            // identical state avoids cache-line ping-pong on same-owner
            // recommits.
            //
            // Relaxed order suffices: m_priority_state is self-contained
            // (consumers use ps.tid / ps.lease_us / ps.start_us on their
            // own; they don't infer ordering on any other memory from this
            // store). The companion wrapper CAS on m_link carries its own
            // release semantics and the wrapper's TID lives in the serial
            // low bits, so no cross-atomic happens-before is needed here.
            if(packPriority(desired.tid, desired.lease_us, desired.start_us)
               != packPriority(ps.tid, ps.lease_us, ps.start_us)) {
                storePriority(desired, std::memory_order_relaxed);
            }
#endif
        }
        // Adaptive-backoff entry points (negotiate / negotiate_after_retry_pause /
        // negotiate_internal) were moved into ScopedNegotiateLinkage so that
        // their bodies access per-scope state (m_snap, m_mult_wait, m_link,
        // m_site_state) directly instead of being threaded through arguments.
        // See ScopedNegotiateLinkage<XN>::_negotiate / _negotiate_after_retry_pause /
        // _negotiate_internal in transaction_negotiation.h + transaction_neg_impl.h.

    };

    friend class Snapshot<XN>;
    friend class Transaction<XN>;

    void snapshot(Snapshot<XN> &target, bool multi_nodal,
                  scoped_atomic_view<PacketWrapper> &&initial_view) const;
    void snapshot(Snapshot<XN> &target, bool multi_nodal) const {
        scoped_atomic_view<PacketWrapper> empty;
        snapshot(target, multi_nodal, std::move(empty));
    }
    //! Body lives out-of-line in transaction_impl.h.  It constructs a
    //! `ScopedNegotiateLinkage<XN>` (complete type only visible after
    //! `transaction_negotiation.h`) to negotiate + acquire the
    //! outer view, then threads the view into the 3-arg overload.
    //! Keeping the body inline here would force every user-facing TU
    //! that includes `transaction.h` (driver headers, modules, …) to
    //! also include the negotiation machinery just to instantiate
    //! `Transaction<XN>::Transaction` — which is unnecessary, since
    //! these TUs only need the public API.
    void snapshot(Transaction<XN> &target, bool multi_nodal) const;
    enum class SnapshotStatus {SUCCESS = 0, DISTURBED = 1,
        VOID_PACKET = 2, NODE_MISSING = 4,
        COLLIDED = 8, NODE_MISSING_AND_COLLIDED = 12};
    struct CASInfo {
        CASInfo(const local_shared_ptr<Linkage> &b, scoped_atomic_view<PacketWrapper> &&o,
            const local_shared_ptr<PacketWrapper> &n) : linkage(b), old_wrapper(std::move(o)), new_wrapper(n) {}
        local_shared_ptr<Linkage> linkage;
        scoped_atomic_view<PacketWrapper> old_wrapper;
        local_shared_ptr<PacketWrapper> new_wrapper;
    };
    using CASInfoList = fast_vector<CASInfo, 32>;

    //! Result of walkUpChainImpl() / ascendOneLevel().
    //! Move-only (ScopedNegotiateLinkage is non-copyable).
    //! Full definition in transaction_impl.h (after ScopedNegotiateLinkage is complete,
    //! because std::optional<ScopedNeg> requires a complete type).
    struct WalkUpResult;

    //! Ascend one level: read incoming_scope, acquire parent into r.parent_scope.
    //! incoming_scope is NOT consumed (const &); the caller keeps it alive
    //! for the staleness check (Step D).
    //! On success, find_status == SUCCESS and parent fields are filled.
    //! On failure, find_status == DISTURBED or NODE_MISSING.
    static inline WalkUpResult ascendOneLevel(
        const local_shared_ptr<Linkage> &child_linkage,
        const ScopedNegotiateLinkage<XN> &incoming_scope);

    //! Convert recursive status and determine the upper packet.
    //! Sets is_root_level = true if this parent level is the root.
    //! parent_packet points into r.parent_scope (kept alive by caller's frame).
    static inline SnapshotStatus convertRecursiveStatus(
        SnapshotStatus recursive_status,
        WalkUpResult &r,
        local_shared_ptr<Packet> *&parent_packet);

    //! Find child's sub-packet slot in parent's packet by scanning from reverse_index hint.
    static inline SnapshotStatus findChildSlot(
        const local_shared_ptr<Linkage> &child_linkage,
        local_shared_ptr<Packet> *parent_packet,
        local_shared_ptr<Packet> **child_subpacket_out,
        int &reverse_index,
        SnapshotStatus current_status);

    //! Common chain-walk: Steps A→B→C→D→E (ascend, recurse, convert, staleness, findChildSlot).
    //! Recurser performs the recursive call at Step B.
    //! incoming_scope is const ScopedNegotiateLinkage & — each level passes
    //! *r.parent_scope to the next level without copying.  Staleness check
    //! (Step D) compares child_linkage against incoming_scope directly.
    template <class Recurser>
    static inline WalkUpResult walkUpChainImpl(
        const local_shared_ptr<Linkage> &child_linkage,
        const ScopedNegotiateLinkage<XN> &incoming_scope,
        local_shared_ptr<Packet> **child_subpacket_out,
        Recurser &&recurse);

    //! Recursively walks up the bundledBy chain to locate a child's sub-packet.
    //! Used by snapshot().
    //! root_lifetime receives the root-level ScopedNeg (via move) to keep
    //! the Packet tree alive after walkUpChain returns — foundpacket points into it.
    static inline SnapshotStatus walkUpChain(
        const local_shared_ptr<Linkage> &child_linkage,
        const ScopedNegotiateLinkage<XN> &incoming_scope,
        local_shared_ptr<Packet> **child_subpacket_out,
        std::optional<ScopedNegotiateLinkage<XN>> &root_lifetime);

    //! Walk up the chain and build CAS info list for unbundling.
    //! Used only by unbundle().
    static inline SnapshotStatus snapshotForUnbundle(
        const local_shared_ptr<Linkage> &child_linkage,
        const ScopedNegotiateLinkage<XN> &incoming_scope,
        local_shared_ptr<Packet> **child_subpacket_out,
        int64_t serial, CASInfoList *cas_infos);

    //! Updates a packet to \a tr.m_packet if the current packet is unchanged (== \a tr.m_oldpacket).
    //! If this node has been bundled at the super node, unbundle() will be called.
    //! \sa Transaction<XN>::commit().
    bool commit(Transaction<XN> &tr);
//	bool commit_at_super(Transaction<XN> &tr);

    enum class BundledStatus {SUCCESS, DISTURBED};
    //! Bundles all the subpackets so that the whole packet can be treated atomically.
    //! Namely this function takes a snapshot.
    //! All the subpackets held by \a m_link at the subnodes will be
    //! cleared and each PacketWrapper::bundledBy() will point to its upper node.
    //! \param[in,out] num_detached Counts the children taken out of parents that this
    //!   bundle() has not reached.  Packets collected before that may be old ones.
    //! \sa snapshot().
    BundledStatus bundle(ScopedNegotiateLinkage<XN> &supscope,
        Snapshot<XN> &snap,
        int64_t bundle_serial, bool is_bundle_root, unsigned int &num_detached);
    //! \param[in,out] supscope_super If non-null, the parent (super-)
    //!   node's scope.  Its view tracks the current super-link state;
    //!   unbundle's cas_infos loop may update it via set_view when an
    //!   ancestor CAS advances the super-linkage past us.
    BundledStatus bundle_subpacket(ScopedNegotiateLinkage<XN> *supscope_super, const shared_ptr<Node> &subnode,
        ScopedNegotiateLinkage<XN> &subscope, local_shared_ptr<Packet> &subpacket_new,
        Snapshot<XN> &snap,
        int64_t bundle_serial, unsigned int &num_detached);
    enum class UnbundledStatus {W_NEW_SUBVALUE, SUBVALUE_HAS_CHANGED, COLLIDED, DISTURBED};
    //! Unbundles a subpacket to \a sublinkage from a snapshot.
    //! it performs unbundling for all the super nodes.
    //! The super nodes will lose priorities against their lower nodes.
    //! \param[in] bundle_serial If not zero, consistency/collision wil be checked.
    //! \param[in] bundled_ref The current value of \a sublinkage and should not contain \a packet().
    //! \param[in] oldsubpacket If not zero, the packet will be compared with the packet inside the super packet.
    //! \param[in,out] newsubwrapper If \a oldsubpacket and \a newsubwrapper are not zero, \a newsubwrapper will be a new value.
    //! If \a oldsubpacket is zero, unloaded value  of \a sublinkage will be substituted to \a newsubwrapper.
    //! \param[in] snap Snapshot that chains started_time, tid_bitset and
    //! the tagged-linkage list through the commit/negotiate/bundle path.
    //! \param[in,out] supscope_super If non-null, the parent (super-)
    //!   node's scope.  cas_infos loop tracks ancestor advances via
    //!   supscope_super->set_view when an ancestor's m_link matches.
    static UnbundledStatus unbundle(const int64_t *bundle_serial, Snapshot<XN> &snap,
        ScopedNegotiateLinkage<XN> &subscope,
        const local_shared_ptr<Packet> *oldsubpacket = NULL,
        local_shared_ptr<PacketWrapper> *newsubwrapper = NULL,
        ScopedNegotiateLinkage<XN> *supscope_super = NULL);
    //! The point where the packet is held.
    local_shared_ptr<Linkage> m_link;

    //! finds the packet for this node in the (un)bundled \a packet.
    //! \param[in,out] superpacket The bundled packet.
    //! \param[in] copy_branch If ture, new packets and packet lists will be copy-created for writing.
    //! \param[in] tr_serial The serial number associated with the transaction.
    //! \param[out] uppernode The parent, not as an XN: ~Node() comes here by release(), when XN's part has gone.
    inline local_shared_ptr<Packet> *reverseLookup(local_shared_ptr<Packet> &superpacket,
        bool copy_branch, int64_t tr_serial, bool set_missing, Node **uppernode);
    local_shared_ptr<Packet> &reverseLookup(local_shared_ptr<Packet> &superpacket,
        bool copy_branch, int64_t tr_serial = 0, bool set_missing = false);
    const local_shared_ptr<Packet> &reverseLookup(const local_shared_ptr<Packet> &superpacket) const;
    inline static local_shared_ptr<Packet> *reverseLookupWithHint(local_shared_ptr<Linkage > &linkage,
        local_shared_ptr<Packet> &superpacket, bool copy_branch, int64_t tr_serial, bool set_missing,
        local_shared_ptr<Packet> *upperpacket, int *index);
    //! finds this node and a corresponding packet in the (un)bundled \a packet.
    inline local_shared_ptr<Packet> *forwardLookup(local_shared_ptr<Packet> &superpacket,
        bool copy_branch, int64_t tr_serial, bool set_missing,
        local_shared_ptr<Packet> *upperpacket, int *index) const;
    //! \return True if \a target is this node or below it, in the lists that \a tr sees.
    //! Below a node whose number is larger than \a number, that of \a target, it can not be.
    //! \param[in,out] seen The nodes whose lists have been looked through.  Each is once only:
    //! with several parents per node, the ways down to it can be too many to follow.
    //! \sa insert().
    bool leadsTo(const Node &target, uint64_t number, Transaction<XN> &tr, std::unordered_set<const Node *> &seen) const;
    //! Same, for the nodes in the list of \a packet.
    static bool leadsTo(const Packet &packet, const Node &target, uint64_t number, Transaction<XN> &tr,
        std::unordered_set<const Node *> &seen);
    //! finds the packet of this node, if the transaction of \a packet may have changed its list.
    const Packet *changedPacket(const Packet &packet) const noexcept;
    //! The packet of this node, for its list and its number, as \a tr sees it.
    //! \param[out] live holds it if it is not in \a tr.
    const Packet &packetSeenBy(Transaction<XN> &tr, local_shared_ptr<Packet> &live) const;
    //! The packet of this node now, whatever \a tr has changed.  This node only: nothing is bundled.
    //! It is \a tr that looks, not a Snapshot inside it: with its rank and the count of its retries,
    //! and the stamps stay until it ends.  So nobody goes on changing what each attempt has to look at.
    local_shared_ptr<Packet> livePacket(Transaction<XN> &tr) const;
    //! Makes the number of this node larger than \a number, and those of the nodes below follow.
    //! What is not in the tree of \a tr is changed by another transaction, at once.
    //! \param[in] parent Where \a tr inserts.  \throw std::invalid_argument if it is found below.
    //! \param above The node whose number is \a number: \a parent, or one below it.
    void raiseNumber(Transaction<XN> &tr, const Node &parent, const Node &above, uint64_t number);
    //! \return True if \a target is this node, or is below it by the lists of now and all
    //! that this attempt has inserted, even if it has released a link between.
    bool leadsBackTo(const Node &target, Transaction<XN> &tr, std::unordered_set<const Node *> &seen) const;
//	static void fetchSubpackets(std::deque<local_shared_ptr<PacketWrapper> >  &subwrappers,
//		const local_shared_ptr<Packet> &packet);
    //! Intermediate commit: a new packet with the same contents for the root of \a tr.
    static bool renewRoot(Transaction<XN> &tr);

protected:
    //! Use \a create().
    Node();
private:
    using FuncPayloadCreator = local_shared_ptr<Payload> (*)(Node &);
    static XThreadLocal<FuncPayloadCreator> stl_funcPayloadCreator;
    void lookupFailure() const;
    local_shared_ptr<typename Node<XN>::Packet>*lookupFromChild(local_shared_ptr<Packet> &superpacket,
        bool copy_branch, int64_t tr_serial, bool set_missing, XN **uppernode);
    static void print_recoverable_error(const char*);
};

template <class XN>
template <class T, typename... Args>
T *Node<XN>::create(Args&&... args) {
    // Non-capturing lambda → convertible to a plain function pointer.
    // On Apple/Linux the typed XThreadLocal TLS slot is per-program
    // (transaction_impl.h compiled once); on Windows DLLs the template
    // static lives in whichever DLL instantiates the template, so
    // create<T>() (kame.dll) and Node<T>::Node() (plugin.dll) would
    // access different slots.  A single exported function-local
    // thread_local (tls_payload_creator_ptr) is the correct fix: the
    // function lives in one DLL (kame.dll), so every caller—regardless
    // of which DLL it is compiled into—touches the same TLS slot.
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
    static constexpr FuncPayloadCreator s_fn =
        [](Node &node)->local_shared_ptr<Payload>{ return make_local_shared<PayloadWrapper<T>>(node); };
    *detail::tls_payload_creator_ptr = reinterpret_cast<void *>(s_fn);
#else
    *T::stl_funcPayloadCreator = [](Node &node)->local_shared_ptr<Payload>{ return make_local_shared<PayloadWrapper<T>>(node); };
#endif
    // The slot is armed for exactly one Node<XN> constructor, which consumes
    // and clears it.  If T's constructor throws BEFORE reaching the Node base
    // -- a derived member's initialiser, or an argument-forwarded expression
    // -- the slot stays armed with T's creator and the NEXT create<U>() on
    // this thread... would in fact re-arm it, but any bare `new SomeNode`
    // reaching Node() in between would be handed T's creator and silently
    // build a PayloadWrapper<T> for a U node: a type-confused Payload, the
    // worst outcome the constructor throw could produce.  Starvation throws
    // (throw_if_starved_ fires inside snapshot(), which node constructors
    // reach through create<>-time transactions) made that reachable, so the
    // arming is scope-guarded rather than argued about.
    struct CreatorGuard {
        bool armed = true;
        ~CreatorGuard() {
            if( !armed) return;
#if defined(_WIN32) || defined(__WIN32__) || defined(WINDOWS)
            *detail::tls_payload_creator_ptr = nullptr;
#else
            *T::stl_funcPayloadCreator = nullptr;
#endif
        }
    } _creator_guard;
    T *ret = new T(std::forward<Args>(args)...);
    _creator_guard.armed = false;   // Node() consumed it
    return ret;
}

//! \brief This class takes a snapshot for a subtree.\n
//! See \ref stmintro for basic ideas of this STM and code examples.
//! \sa Node, Transaction, SingleSnapshot, SingleTransaction.
template <class XN>
class DECLSPEC_KAME Snapshot {
    template <class> friend class ScopedNegotiateLinkage;
    template <class> friend struct ScopedLookupMemoInvalidate;
public:
    // Defaulted copy/move handle all members including the C-array
    // m_tid_bitset (implicit memcpy). Transaction<XN>-accepting ctors
    // delegate to the base copy/move path via a static_cast to the
    // Snapshot subobject so they pick up the same defaulted logic
    // without hand-written std::copy boilerplate.
    // Tags and privilege are not among what is copied or moved: see TagList.
    Snapshot(const Snapshot&x) noexcept = default;
    Snapshot(Snapshot&&x) noexcept = default;
    Snapshot& operator=(const Snapshot&x) noexcept = default;
    //! The part of \a x at \a node and below.
    //! \throw NodeNotFoundError if \a node is not in \a x.  Not noexcept: the
    //! caller has to be able to catch it (a driver that has left the list).
    //! A child that \a x has below another node too may not be found in the part
    //! (README, Limits).
    Snapshot(Node<XN> &node, const Snapshot &x) : Snapshot(x) {
        // View the same snapshot through \a node: copy all base fields,
        // then redirect m_packet to the node-local view. m_serial /
        // m_started_time / m_tid_bitset stay identical to x.
        m_packet = node.reverseLookup(x.m_packet);
        // The inherited memo may name a node outside the projected
        // subtree; a hit would mask the NodeNotFoundError that at()
        // must raise for such nodes.  Drop it.
        m_lookup_memo.clear();
    }
    explicit Snapshot(const Transaction<XN>&x) noexcept
        : Snapshot(static_cast<const Snapshot&>(x)) {}
    explicit Snapshot(Transaction<XN>&&x) noexcept
        : Snapshot(static_cast<Snapshot&&>(x)) {}
    explicit Snapshot(const Node<XN>&node, bool multi_nodal = true) {
        // `now_us_tagged()` auto-folds the lowprio bit (set when this
        // thread is at LOWEST / UI_DEFERRABLE / SCRIPTING priority) so
        // the privilege hold-timeout in
        // `try_register_privileged_tidstamp` / `i_am_privileged_now`
        // can gate timeout-based eviction on holder priority — NORMAL
        // / HIGHEST stamps are immune.
        m_started_time = Node<XN>::NegotiationCounter::now_us_tagged();
        typename Node<XN>::NegotiationCounter::AcquireOneCount oneup{};
        // Exception safety is NOT free RAII here, and the gap was a field
        // abort (2026-07-30, T1Mode; diagnosed by the user).  If
        // node.snapshot() throws — throw_if_starved_ sits inside its retry
        // loop — this object never began its lifetime, so no destructor BODY
        // ever runs; unwinding destroys the fully-constructed members, but
        // ~vector on m_tagged_linkages frees a list of pointers, it does not
        // zero the stamps those linkages carry.  The stamps are an EXTERNAL
        // side effect whose release lives only in ~Transaction()'s body and
        // in the line below — both unreachable from a mid-construction
        // throw.  The orphaned stamp then ages forever, is always the oldest
        // contender, is never preempted (older-wins) and never cleared (only
        // its owner clears it), and every later contender on that linkage
        // CV-waits for a ghost until the HANG watchdog aborts the process.
        try {
            node.snapshot( *this, multi_nodal);
        }
        catch(...) {
            drop_tags_n_privilege();
            throw;
        }
        drop_tags_n_privilege();
    }

    //! \return Payload instance for \a node, which should be included in the snapshot.
    //! noexcept: the program ends if it is not.  Use at() where it may not be.
    template <class T>
    const typename T::Payload &operator[](const shared_ptr<T> &node) const noexcept {
        return operator[](const_cast<const T&>( *node));
    }
    //! \return Payload instance for \a node, which should be included in the snapshot.
    template <class T>
    const typename T::Payload &operator[](const T &node) const noexcept {
        return this->at(node);
    }
    //! may raise NodeNotFoundError;
    template <class T>
    const typename T::Payload &at(const T &node) const {
        // Memo hit: find() validates via the payload's immutable m_node
        // back-pointer — see the LookupMemo doc-block.
        typename Node<XN>::Payload *p = m_lookup_memo.find_mru( &node);
        if(p) [[likely]]                                   // tier 0, inlined
            return *static_cast<const typename T::Payload*>(p);
        if((p = m_lookup_memo.find_slow_( &node, m_lookup_slots))) // tier 1
            return *static_cast<const typename T::Payload*>(p);
        const local_shared_ptr<typename Node<XN>::Packet> &packet(node.reverseLookup(m_packet));
        const local_shared_ptr<typename Node<XN>::Payload> &payload(packet->payload());
        m_lookup_memo.set( &node, payload.get(), m_lookup_slots);
        return *static_cast<const typename T::Payload*>(payload.get());
    }
    //! # of child nodes.
    int size() const noexcept {return m_packet->size();}
    //! The list of child nodes.
    const shared_ptr<const typename Node<XN>::NodeList> list() const noexcept {
        if( !size())
            return shared_ptr<typename Node<XN>::NodeList>();
        return m_packet->subnodes();
    }
    //! # of child nodes owned by \a node.
    int size(const shared_ptr<Node<XN> > &node) const noexcept {
        return node->reverseLookup(m_packet)->size();
    }
    //! The list of child nodes owned by \a node.
    shared_ptr<const typename Node<XN>::NodeList> list(const shared_ptr<Node<XN> > &node) const noexcept {
        auto const &packet(node->reverseLookup(m_packet));
        if( !packet->size() )
            return shared_ptr<typename Node<XN>::NodeList>();
        return packet->subnodes();
    }
    //! True iff this Snapshot directly contains the node \a lower as a child
    //! of its target (i.e. \a lower appears in the target's `NodeList`).
    //!
    //! A projected `Snapshot(parent, whole)` can list a shared child whose payload
    //! is stored on another branch. Read its value from the original full snapshot
    //! (see README, Limits).
    //!
    //! To test direct-child membership, prefer this check to
    //! `try { shot.at(\a lower); } catch(NodeNotFoundError&) {}`.  The
    //! try/catch idiom (1) does an exception-driven walk for a fast-path
    //! question, and (2) an inner catch silently masks any
    //! `NodeNotFoundError` an outer catch block was meant to handle —
    //! a real bug source in nested transaction handlers.
    //!
    //! Typical use sites (Talker / Listener / onVisualization callbacks
    //! whose Snapshot may not contain a transiently-removed node, or list
    //! teardown races where `list->release(node)` must be skipped after
    //! the list already cleared it at shutdown):
    //! @code
    //!     // Here shot was taken directly on the parent.
    //!     if(!shot.isUpperOf(*node)) return;
    //!     ... use shot[*node] safely ...
    //!
    //!     // Avoid double-release at shutdown.
    //!     Snapshot shot(*list);
    //!     if(shot.isUpperOf(*node)) list->release(node);
    //! @endcode
    //!
    //! Note: this is a DIRECT-child check on the snapshot's target, not a
    //! recursive subtree search; the typical pattern takes the snapshot on
    //! the EXPECTED PARENT list / driver and then queries.  For deeper
    //! coverage, take the snapshot at the appropriate ancestor.
    bool isUpperOf(const XN &lower) const noexcept {
        const shared_ptr<const typename Node<XN>::NodeList> lx(list());
        if( !lx)
            return false;
        for(auto &&x: *lx) {
            if(x.get() == &lower)
                return true;
        }
        return false;
    }

    void print() {
        m_packet->print_();
    }

    //! Stores an event immediately from \a talker with \a arg.
    template <typename T, typename...Args>
    void talk(T &talker, Args&&...arg) const { talker.talk( *this, std::forward<Args>(arg)...); }
    //! Returns true if this snapshot is older than \a other.
    //! Uses unsigned subtraction reinterpreted as signed to handle counter wrap-around,
    //! correct as long as the true counter difference is much less than 2^47.
    bool isOlderThan(const Snapshot &other) const noexcept {
        return int64_t(uint64_t(m_serial) - uint64_t(other.m_serial)) < 0;
    }
    bool operator==(const Snapshot &other) const noexcept { return m_serial == other.m_serial; }

    //! True iff this Tx counts as HIGHEST: by its own stamp, which is what the
    //! others see.  One inside a NORMAL Tx may not.
    //! Used for the TAGGER's own class -- Rule 0 ("am I entitled to strip?")
    //! and Rule 0c ("am I the one who must not overwrite?").
    bool highest_mask_current_() const noexcept {
        return Node<XN>::NegotiationCounter::stamp_is_highest(m_started_time);
    }
    //! Registers this snapshot as a contender for \a link: writes our stamp
    //! (m_started_time) to the linkage's m_transaction_started_time iff the
    //! slot is empty or tagged by a younger one ("oldest-wins"; the rules
    //! below give the exceptions).  Also pushes the linkage onto
    //! m_tagged_linkages, the list that drop_tags_n_privilege() walks.
    //!
    //! \return whether OUR stamp owns \a link's slot with privilege when this returns —
    //! the same predicate `NegotiationCounter::i_am_privileged_now` computes,
    //! but from the load and the CAS this function already performs,
    //! so the caller pays nothing for it.  A caller that tags BEFORE acquiring
    //! its view (the HIGHEST path) uses this instead of a second slot read,
    //! which also closes the window between the CAS below and that read:
    //! a peer overwriting in it would send us down the weak acquire even
    //! though our stamp had landed.
    //!
    //! Note the two ways the answer can be true.  Either we preempted with a
    //! privileged stamp and the CAS succeeded, or we did not preempt because
    //! the slot ALREADY carries our own privileged stamp (`_diff == 0` against
    //! ourselves, from an earlier touch of this Linkage in the same Snapshot)
    //! — the dedup path below.  Reporting "did I store?" would call that second case a loss.
    bool tag_as_contender(const local_shared_ptr<typename Node<XN>::Linkage> &link) noexcept {
        // Atomically claim the linkage's priority slot iff it is empty OR its
        // stamp is YOUNGER than ours (signed_diff_us_packed(): by the µs
        // field, and by the tid only within the same µs).  Without the CAS,
        // a load-compare-store could let a younger Tx overwrite an older
        // Tx's stamp, and the younger Tx's livelock probe would then wrongly
        // see tags_owned == tags_total and claim privilege (seen as stalls
        // without any commit at N=128).
        using NC = typename Node<XN>::NegotiationCounter;
        auto *const held = m_tagged_linkages.empty() ? &inherit_stamp() : nullptr;
        auto &slot = link->m_transaction_started_time;
        // One CAS: if the slot has changed since it was read, somebody else has
        // just tagged or left it, and this Tx tries again at its next touch.
        // Only one that claims_all() goes on until its stamp, or that of an
        // older Tx, is there.
        //
        // The kind bits in the stamp are taken from the thread-local
        // detail::s_current_op_kind, set by ScopedOpKind at bundle /
        // unbundle / commit entry.  Outside those scopes the kind is
        // NONE (= 0) and the stamp is bit-identical to the pre-
        // piggyback layout.
        //
        // When this Snapshot has already escalated to per-Linkage
        // privilege (m_registered_privileged=true), every subsequent
        // tag writes the Reserved kind directly — extending the priv
        // set to new Linkages.
        // A HIGHEST tag IS a privilege claim (user, 2026-08-12).  The
        // escalation used to be probe-gated: HIGHEST tagged plain, and only
        // became Reserved once the livelock probe reached a verdict, which
        // needs the thread to have been disturbed enough times first.  So the
        // tier that must not be disturbed was the one whose shield arrived
        // last, and until it did its only protection was Rule 0d's plain-tag
        // shield -- one bundle pass wide, and measured not to bound anything.
        //
        // Claiming on the tag makes the shield the tag's own lifetime (the
        // transaction, cleared by drop_tags_n_privilege from ~Transaction),
        // and costs nothing extra (the kind bits are written either way).
        // It also puts HIGHEST under the assertion of `_on_cas_fail`, that a
        // privilege holder does not fail twice within one scope.  It does not
        // bound the rebuilds of a bundle: see the block after Node::snapshot().
        //
        // Exposure, unchanged in kind and larger in frequency: a HIGHEST
        // stamp never carries the lowprio bit, so it never expires, and a
        // dead HIGHEST holder pins lower tiers until an equal tier clears it.
        // Same class as never-expiring NORMAL/HIGHEST privilege, now on every
        // HIGHEST tag rather than on a probe-gated few.
        const detail::StampKind my_kind =
            (m_registered_privileged || highest_mask_current_() || claims_all())
                ? detail::StampKind::Reserved
                : *detail::s_current_op_kind;
        const auto my_stamp = NC::with_kind(m_started_time, my_kind);
        //
        // signed_diff_us_packed(cur, my_stamp) > 0  iff  cur is
        // YOUNGER (later in steady-clock µs) than my stamp — modular at
        // STAMP_US_BITS (44 since the PRIO field; the constant is the
        // authority), wrap-safe over any realistic boot session.
        auto cur = slot.load(std::memory_order_relaxed);
        if(claims_all() && (cur == my_stamp))
            return true; // from an earlier touch, and in the list.
        //
        // Symmetric "preempt window" rule (per user):
        //
        //   1. older priv tagging:         always preempt (older priv = strongest)
        //   2. older non-priv vs cur priv: yield within burst window
        //                                  (cur.age < KAME_STM_PREEMPT_WINDOW_US),
        //                                  preempt outside.
        //   3. older same-class:           preempt (TLA+ older-wins).
        //   4. younger:                    yield (older wins by default),
        //                                  except that a priv one preempts an
        //                                  older non-priv tag within the window
        //                                  from its own start.
        //      Of two that started in the same µs, the smaller tid is the older.
        //
        // Rules 0 and 0c (priority), expired stamps and claims_all(), below, come first.
        //
        // The window is measured from cur's m_started_time stamp.  Each
        // Linkage slot carries the priv holder's started_time, so any
        // contender sees the same age, ensuring symmetric decisions on
        // both sides.  The reciprocal "wake older after window" rule
        // lives in `_negotiate_internal`'s CV-sleep path so a priv
        // holder that has consumed its burst signals older sleepers
        // they may now preempt.
#ifndef KAME_STM_PREEMPT_WINDOW_US
#define KAME_STM_PREEMPT_WINDOW_US 100
#endif
        bool _preempt, _ours = false;
        if(!cur) {
            _preempt = true;
        } else {
            int64_t _diff = NC::signed_diff_us_packed(cur, my_stamp);
            // Of an inner Tx that has started in the same µs as the one around it, but
            // at another priority, the stamp is its own: the outer one would not clear it.
            _ours = (NC::strip_kind(cur) == NC::strip_kind(my_stamp));
            const bool _i_am_priv  = NC::is_priv_stamp(my_stamp);
            const bool _cur_is_priv = NC::is_priv_stamp(cur);
            // Rule 0 (per user; patience-gated): a HIGHEST tagger strips a
            // non-HIGHEST Reserved stamp it has been stuck behind for
            // KAME_STM_PREEMPT_WINDOW_US.  A privileged NORMAL is the one
            // contender with no yielding mechanism against HIGHEST — HIGHEST
            // does not wait for a lower class's privilege, the holder never
            // sleeps (that is what privilege means) and its privilege only
            // ends with its commit — so in the no-winner pathology (mutual
            // bundle/unbundle invalidation, the hard-link CAS-never-succeeds
            // shape) the pair HIGHEST vs privileged-NORMAL had no breaker:
            // rules 2/4 below key on age only, and a younger HIGHEST never
            // preempts.
            //
            // The patience gate is not caution, it is measurement: stripping
            // UNCONDITIONALLY on sight was built first and measured NET
            // NEGATIVE (grand, -t 8 -P 1, 5 interleaved reps: HIGHEST p99.9
            // 1.5 -> 2.6 us, aggregate -4.6%, no tail win, 183 k strips/4 s).
            // A privileged NORMAL normally holds for ONE commit — µs — and
            // while it holds, fair-mode silences every other NORMAL, thinning
            // the HIGHEST's opposition to a single thread; stripping on sight
            // destroyed exactly that thinning and returned the whole pack to
            // churn.  So the strip fires only for a holder that has sat on
            // the SAME Reserved episode past the window — the stall it
            // insures against, never the healthy µs-holder.
            //
            // The strip demotes the holder to an ordinary contender (its
            // preempt-recovery clears m_registered_privileged; it may
            // re-claim).  It must never hit a fellow HIGHEST — that would
            // invite strip wars — which the stamp's own PRIO field decides:
            // `cur` is HIGHEST ⇒ fall through ⇒ do not strip.
            bool _strip_foreign_priv = false;
            if(_cur_is_priv && highest_mask_current_()) {
                if( !NC::stamp_is_highest(cur)) {
                    const int64_t _now = (int64_t)NC::now_us();
                    if(cur != m_seen_priv_stamp) {
                        m_seen_priv_stamp = cur;      // new holder episode
                        m_seen_priv_first_us = _now;
                    }
                    else if(_now - m_seen_priv_first_us
                                >= (int64_t)KAME_STM_PREEMPT_WINDOW_US)
                        _strip_foreign_priv = true;
                }
            }
            // Rule 0c (per user, 2026-08-11): PRIORITY SITS ABOVE AGE for
            // HIGHEST tags — a non-HIGHEST tagger never overwrites a
            // validated HIGHEST tag, plain or Reserved, however old its own
            // stamp is.  Age order (the TLA+ older-wins argument) remains
            // the ordering WITHIN the non-HIGHEST population; HIGHEST's
            // forward progress never depended on tags (it never parks) —
            // its tags exist to feed its livelock probe, and that is what
            // overwrites were breaking: a tag lost to an older peer leaves
            // tags_owned < tags_total (a Linkage stays in the list whoever
            // owns its slot), and that condition blocked 8.5 of
            // 11.8 probe ticks per slow commit — the reason the rebuild
            // count had NO reachable bound.  HIGHEST is also structurally
            // the YOUNGEST contender (stamps are fixed per Tx and it
            // commits fastest, so its stamp is always freshest), so pure
            // age order systematically hands its slots to whoever is stuck.
            // The class comes off `cur` itself (PRIO field), so there is
            // nothing to validate and no way for the answer to be stale:
            // the word carrying the class IS the word being tested.  This
            // replaced a per-Linkage side word whose tid had to match the
            // tag's, and whose mismatches — raced writers, a word published
            // for a tag that then lost its CAS — fell back to age order.
            // Exposure: a dead thread's HIGHEST tag is shielded from lower
            // tiers until cleared by an equal tier — the same class as
            // never-expiring NORMAL/HIGHEST privilege, accepted on the same
            // grounds.
            // MEASURED (RT host, 3 x 300 s each side, knob-free) — with the
            // side word, i.e. before the PRIO field absorbed it:
            //   shields ~83/s (mostly guarding FAST commits)
            //   no_tags per slow commit 8.4-10.2 -> 2.3-4.9 (residue =
            //     side-word validation races falling back to age order)
            // Whether deleting the side word (PRIO field) removes that
            // residue is UNRESOLVED — see RT_READINESS.md.  An A/B said
            // 4.60 -> 0.81 and it was published here; the next A/B put the
            // same build at 4.33, and the two line up by which slot of the
            // interleaved pair the arm ran in.  The same build reproduced
            // its acq (0.3 %) and its MAX distribution across that slot
            // swap, so the fault is in this statistic, not the sessions: it
            // averages over the run's slow commits, and at
            // KAME_MIX_SLOW_NS=15000 there are 0-6 of those per 300 s.
            // Lowering KAME_MIX_SLOW_NS does NOT rescue it: at 7000 the
            // event count goes 0-6 -> ~500 per 60 s but no_tags reads 0.00,
            // because MAX in those runs is 12.9-14.0 us and the >= 15 us
            // population is simply absent — a different and benign set, not
            // more samples of the same one.  Use `slow_n` (the COUNT over a
            // threshold) as the tail metric instead; it is high-count, +-8 %,
            // and it is what the budget contract asks about.  (Leaf count matters too and in the other direction:
            // at KAME_MIX_LEAVES=16 the residue does not arise at all,
            // 0.08-0.32 on both sides, so an A/B there is null for want of
            // the phenomenon.  The figure above is the DEFAULT 4 leaves.)
            //   organic grants 4 -> 118 per 900 s (~30x); verdicts now fire
            //     0.8-1.7 per slow commit with no fast-path assistance
            //   slow (>=15 us) commits 62 -> 15 per 900 s (~5.4 sigma)
            //   MAX band 24.3-34.6 -> 20.4-23.7 us (bands disjoint)
            //   p99 1,280 -> 1,024 ns; mean -4 %; throughput +4-6 %
            // The throughput/median gain is the tag slots going quiet:
            // ~25 k refused overwrites per 300 s that no longer cascade
            // into re-tagging churn.
            // NO TIER PAYS FOR IT, checked rather than argued (60 s, same
            // shape): acq 125.7 k/s, UI 76.1 k, SCRIPTING 217.6 k, NORMAL
            // 914.6 k — three up, SCRIPTING -1.7 % (noise) against the
            // closest same-shape baseline.  Attribute the GAINS to nothing:
            // that baseline predates the sysfs fix, which taxed the peers
            // too.  What the check establishes is the absence of a cost.
            // The structural reason there is none: the shield needs the
            // tagger to be non-HIGHEST AND the slot's validated owner to be
            // HIGHEST, so peer-vs-peer tagging never reaches this branch at
            // all, and the shields that do fire are 79-83/s against ~1.2 M
            // peer commits/s — 0.0065 %.
            const bool _shield_highest =
                !highest_mask_current_() && NC::stamp_is_highest(cur);
            if(_strip_foreign_priv) {
                detail::g_priv_strips.fetch_add(1, std::memory_order_relaxed);
                _preempt = true;
            } else if(_shield_highest) {
                detail::count_highest_tag_shield();
                _preempt = false;
            } else if(NC::stamp_is_expired_lowprio(cur)
                      && !NC::stamp_is_expired_lowprio(my_stamp)
                      && (NC::stamp_tid(cur) != NC::stamp_tid(my_stamp))) {
                // An expired stamp holds nobody back, so it must not keep the
                // slot by its age either: we could not claim privilege, and
                // younger writers with a ScopedWaitBudget would go on
                // committing before us.  Two expired ones go by age, below.
                _preempt = true;
            } else if(NC::stamp_is_expired_lowprio(my_stamp)
                      && !NC::stamp_is_lowprio(cur)
                      && (NC::stamp_tid(cur) != NC::stamp_tid(my_stamp))) {
                // Nor does an expired one take the slot back by its age from a
                // NORMAL Tx, which would lose its privilege again and again.
                // Among the low priorities the age decides, below: a fresh stamp
                // there expires as well, and sparing it halved the throughput.
                _preempt = false;
            } else if(claims_all()) {
                // By age alone, without the burst window; also over our own
                // plain tag.
                _preempt = (_diff > 0) || ((_diff == 0) && !_cur_is_priv);
            } else if(_diff > 0) {
                // I'm older.  cur is younger.
                if(!_i_am_priv && _cur_is_priv) {
                    // Older non-priv vs younger priv: respect the
                    // burst window starting at cur's m_started_time.
                    int64_t _cur_age_us = (int64_t)NC::diff_us(
                        NC::now_us(), NC::stamp_us(cur));
                    _preempt = (_cur_age_us >= KAME_STM_PREEMPT_WINDOW_US);
                } else {
                    // older priv, older non-priv-vs-non-priv, etc.: standard older-wins.
                    _preempt = true;
                }
            } else {
                // I'm younger than cur (or cur is my own).
                if(_i_am_priv && !_cur_is_priv) {
                    // Younger priv vs older non-priv: within the burst
                    // window from MY start, priv may preempt the older
                    // non-priv tag — symmetric with the older-tagging
                    // branch above (same WINDOW boundary).
                    int64_t _my_age_us = (int64_t)NC::diff_us(
                        NC::now_us(), NC::stamp_us(my_stamp));
                    // HIGHEST always may: the tag of a NORMAL one in a closure is
                    // as old as the transaction around that, and stays as long.
                    _preempt = (_my_age_us < KAME_STM_PREEMPT_WINDOW_US)
                        || (highest_mask_current_() && !NC::stamp_is_highest(cur));
                } else {
                    // Same-class younger, or younger non-priv vs older priv,
                    // or younger priv vs older priv: yield (older wins).
                    _preempt = false;
                }
            }
        }
        if(_preempt) {
            // No side word to publish: `my_stamp` already carries this Tx's
            // priority class in its PRIO field, folded in by `now_us_tagged`
            // at construction, so the tag we are about to store describes
            // itself.  That also disposes of the ordering this block used to
            // need (side word released BEFORE the slot store, or a peer
            // could read the new tag against the old owner's class) and of
            // the priority-change hazard: one thread tagging at HIGHEST for
            // the record and at NORMAL for the demoted downstream now plants
            // two stamps that differ, instead of two tags sharing one word.
#if defined(KAME_ADAPT_INSTRUMENT) && KAME_ADAPT_INSTRUMENT
            // ====== PREEMPT-RESERVED DIAGNOSTIC (opt-in) ======
            // If we are about to overwrite a Reserved-kind slot (= we
            // are preempting someone's priv), log it once per ~50ms
            // globally.  The owner's TID is in the upper 16 bits of cur.
            if(NC::is_priv_stamp(cur)) {
                static std::atomic<int64_t> s_next_preempt_print_us{0};
                int64_t now_us_p = NC::now_us();
                int64_t exp_p = s_next_preempt_print_us.load(
                    std::memory_order_relaxed);
                if(now_us_p >= exp_p
                   && s_next_preempt_print_us.compare_exchange_strong(
                          exp_p, now_us_p + 50000,
                          std::memory_order_relaxed)) {
                    fprintf(stderr,
                        "[PREEMPT-RES] me_tid=%u me_stamp=0x%llx "
                        "victim_tid=%u victim_stamp=0x%llx age_diff_us=%lld "
                        "link=%p\n",
                        (unsigned)ProcessCounter::id(),
                        (unsigned long long)my_stamp,
                        (unsigned)NC::stamp_tid(cur),
                        (unsigned long long)cur,
                        (long long)NC::signed_diff_us_packed(cur, my_stamp),
                        (void*)link.get());
                }
            }
            // ====== end PREEMPT-RESERVED DIAGNOSTIC ======
#endif
            if( !slot.compare_exchange_strong(cur, my_stamp,
                    std::memory_order_release, std::memory_order_relaxed)) [[unlikely]]
                // Somebody came first — don't add to list
                return claims_all() ? tag_as_contender(link) : false;
            if(claims_all() && !m_registered_privileged && !highest_mask_current_()) {
                m_registered_privileged = true;
                NC::add_priv_count_slot();
            }

            // Per-Linkage recent-ops log (m_recent_ops_state) is updated only
            // at confirmed publish points (bundle Phase 4 success with
            // !missing, unbundle final CAS success) via
            // Linkage::record_successful_op.  Tag time (= here) is just
            // an *intent* signal; recording it would mix speculative
            // tag events (retries, failures, snapshot's outer scope)
            // into the period EMA and pollute the gate-return signal.
        }

        // Whether our stamp owns the slot now, as a privilege claim.  When we
        // preempted, the CAS above already proved that it is there (we would have
        // returned false otherwise), and its kind tells the rest: a thread at
        // HIGHEST may run a Tx whose stamp is NORMAL.  When we did not, the
        // slot is somebody's -- possibly OURS, from an earlier touch in this
        // Snapshot -- and the test is the one `i_am_privileged_now` applies,
        // evaluated on the `cur` we loaded at the top rather than on a fresh
        // read.
        const bool _mine_now = _preempt
            ? NC::is_priv_stamp(my_stamp)
            : (NC::is_priv_stamp(cur)
                && NC::stamp_tid(cur) == NC::stamp_tid(my_stamp));

        // In the list already, or in that of the transaction around this one,
        // which has the same stamp and clears it.
        if(_ours)
            return _mine_now;
        // Dedup: ++tr re-tags the same primary-node linkage on every
        // retry, which otherwise piles duplicate shared_ptr entries
        // onto m_tagged_linkages.
        for(auto &&l: m_tagged_linkages)
            if(l.get() == link.get())
                return _mine_now; //duplicated.
        if(held) {
            auto &h = ( *held)[ !NC::stamp_is_lowprio(m_started_time)];
            if(h.count++ <= 0) // < 0: a Transaction of another thread has ended here.
                h.stamp = m_started_time;
        }
        m_tagged_linkages.push_back(link);
        return _mine_now;
    }
    //! A transaction (or Snapshot) inside the closure of another one takes the
    //! stamp of that, priority and all, once the outer one has tagged a Linkage.
    //! With a stamp of its own it would wait behind transactions that are younger
    //! than the outer one, while these, or what runs inside them, wait for the
    //! outer one: nobody would ever go on.  This way a thread waits only for
    //! older threads, or for HIGHEST.
    //!
    //! Not from LOWEST, UI_DEFERRABLE or SCRIPTING: nobody sees to it that such
    //! an outer one ends, and the inner ones would go before NORMAL again and
    //! again.  \sa _negotiate_internal() for these.
    std::array<detail::HeldTags, 2> &inherit_stamp() noexcept {
        auto &held = *detail::s_held_tags;
        if(held[1].count > 0) [[unlikely]]
            m_started_time = held[1].stamp;
        return held;
    }

    //! While this exists, a transaction inside \a outer takes the stamp of that
    //! even if \a outer has not tagged any Linkage (an older transaction may have
    //! been there).  For those that insert() starts: \a outer cannot go on
    //! before they end, so they must be as old as it is.  \sa inherit_stamp().
    struct LendStamp {
        explicit LendStamp(const Snapshot &outer) noexcept
            : m_held(( *detail::s_held_tags)[ !Node<XN>::NegotiationCounter::stamp_is_lowprio(outer.m_started_time)]) {
            if(m_held.count++ <= 0)
                m_held.stamp = outer.m_started_time;
        }
        ~LendStamp() { --m_held.count; }
        LendStamp(const LendStamp &) = delete;
        LendStamp &operator=(const LendStamp &) = delete;
    private:
        detail::HeldTags &m_held;
    };

    //! Whether this transaction stamps every Linkage before it looks at it.
    //! \sa KAME_STM_CLAIM_ALL_RETRIES.
    bool claims_all() const noexcept {
#if KAME_STM_COMPACT_STATE || !KAME_PER_LINKAGE_PRIVILEGE
        return false; // no privilege on a Linkage there.
#else
        return m_retries.count >= KAME_STM_CLAIM_ALL_RETRIES;
#endif
    }
    //! \a link is about to be read without a ScopedNegotiateLinkage.
    void claim_to_look(const local_shared_ptr<typename Node<XN>::Linkage> &link) noexcept {
        if(claims_all()) [[unlikely]] {
            tag_as_contender(link);
            std::atomic_thread_fence(std::memory_order_seq_cst); // \sa ScopedNegotiateLinkage.
        }
    }

    //! Walks m_tagged_linkages, clears each linkage's tag if it is still
    //! ours, and gives back the privilege.  Called at the commit
    //! (finalizeCommitment()), by ~Transaction(), and when a stand-alone
    //! Snapshot has been taken or its constructor throws.  A second call
    //! does nothing, as the list is empty by then.
    //!
    //! A tag that is not ours any more (an older transaction, say, has
    //! overwritten it) is left alone: its owner clears it.
    void drop_tags_n_privilege() noexcept {
        using NC = typename Node<XN>::NegotiationCounter;
#if KAME_STM_NEG_DIAG
        //! \sa detail::note_tx_linkages — L for the 2L bound.  Here because
        //! this runs once per Tx with the tag list complete.
        detail::note_tx_linkages((std::uint64_t)m_tagged_linkages.size());
#endif
        // Identity = (us, tid) — kind bits ignored because tag_as_contender
        // may have stamped the linkage with kind=BUNDLE/UNBUNDLE (driven by
        // the thread-local ScopedOpKind) or Reserved, while m_started_time
        // still has kind=NONE.
        const auto my_id = NC::strip_kind(m_started_time);
        for(auto &sp : m_tagged_linkages) {
            // CAS-based mine-only clear, mirroring the global-mode
            // release_privileged_tidstamp(): a plain store after the
            // identity check could erase an older preemptor's stamp that
            // landed on this slot between the load and the store, silently
            // dropping its priority claim for one negotiation round (an
            // adversarial-scheduler window — measure-zero in practice but
            // not logically excluded, so the machine-checked "oldest
            // completes in finite CASes" is otherwise idealised past it).
            // expected = the raw read value `cur` (kind bits included), NOT
            // the stripped `my_id`, so the CAS matches the exact stored word.
            auto cur = sp->m_transaction_started_time.load(
                std::memory_order_relaxed);
            if(NC::strip_kind(cur) == my_id) {
                sp->m_transaction_started_time.compare_exchange_strong(
                    cur, 0,
                    std::memory_order_seq_cst,
                    std::memory_order_relaxed);
                // CAS fail = an older Tx preempted our slot meanwhile;
                // it clears the slot from its own destructor.
            }
        }
        // Note: there is no "if priv flag is true then some Linkage still
        // carries our Reserved" invariant.  A peer's tag_as_contender can
        // preempt our Reserved on every Linkage (symmetric window rule)
        // between negotiate calls without us noticing — our local flag is
        // not synced.  The accounting decrement below stays paired with
        // the increment regardless of what peers did to the slots.
        // If we held the fair-mode privilege, release it on commit so
        // subsequent stuck Txs can claim it.  Reset the local flag so
        // ~Transaction() won't attempt a redundant (and now stale)
        // clear.
        //
        // Per-Linkage mode (KAME_PER_LINKAGE_PRIVILEGE=1): the
        // Reserved-kind stamps were already cleared by the
        // strip_kind-matching loop above (it clears any slot
        // whose identity matches ours, regardless of kind bits).
        // No global slot was ever claimed, so the global release
        // CAS is skipped.
        //
        // Global mode (=0): CAS-release the singleton slot.
        if (this->m_registered_privileged) {
#if !KAME_PER_LINKAGE_PRIVILEGE
            Node<XN>::NegotiationCounter::release_privileged_tidstamp(this->m_started_time);
#endif
            // Pair with the increment in the per-Tx privilege claim
            // path of `_negotiate_internal`.  Applies in both modes
            // (per-Linkage / global): each `m_registered_privileged`
            // transition true→false yields exactly one decrement.
            Node<XN>::NegotiationCounter::release_priv_count_slot();
            this->m_registered_privileged = false;
        }
        // Clear after walking — otherwise a downstream `++tr` would
        // re-tag through stale entries and grow the vector unboundedly.
        if( !m_tagged_linkages.empty()) {
            m_tagged_linkages.clear();
            --( *detail::s_held_tags)[ !NC::stamp_is_lowprio(m_started_time)].count;
        }
    }

protected:
    friend class Node<XN>;
    //! 1-entry memoization of the last successful payload lookup, shared by
    //! Snapshot::at() and Transaction::operator[].  Skips the per-access
    //! reverseLookup hint walk (one tag-ref RMW on a *live* Linkage per
    //! ancestry level — cross-core traffic on cache lines writers contend
    //! on, degrading to an O(tree) forwardLookup scan once the live tree
    //! has moved past this snapshot).
    //!
    //! Two tiers.  Tier 0 (`mru`) is byte-identical to the original
    //! single-slot memo: one atomic Payload*, hit = 1 load + the immutable
    //! m_node back-pointer compare.  Repeated same-node access — and, just
    //! as importantly, the miss-dominated commit workload (a fresh
    //! Transaction whose every subscript misses) — costs exactly what the
    //! single-slot design did.  A naive flat 4-slot scan regressed the
    //! payload-integrity commit stress by ~5 %: with one subscript per
    //! transaction the memo never hits, so the extra scan/clear/copy/init
    //! traffic was pure overhead.
    //!
    //! Tier 1 (`slots`) is a fully associative, FIFO-replaced history that
    //! is populated ONLY when a different node displaces the MRU (set()
    //! archives the outgoing payload).  The `used` flag gates the tier-1
    //! scan, clear() and copy_(), so single-node transactions never touch
    //! it.  Together the tiers memoize a working set of up to 1 + SLOTS
    //! alternating nodes — the dominant driver idiom, e.g. consecutive
    //! tr[*a]/tr[*b] field assignments.  (A direct-mapped address hash was
    //! rejected: pool-allocator size-class strides make it brittle, and
    //! with 4 keys in 4 slots the birthday collisions drop a 4-node
    //! rotation to ~40 % hits.)
    //!
    //! Concurrency: the memo is single-threaded, so its members are PLAIN
    //! (non-atomic).  This is not a new constraint — a Snapshot is ALREADY
    //! single-threaded by construction: m_packet is a `local_shared_ptr`,
    //! the non-atomic smart pointer whose embedded local refcount is unsafe
    //! to touch from two threads (the whole reason `atomic_shared_ptr`
    //! exists as the separate cross-thread variant).  One Snapshot object
    //! has therefore never been usable from two threads; the plain memo
    //! merely matches what the enclosing type already is.  (Talker confirms
    //! this in practice: it stores the Snapshot BY VALUE in its Event and
    //! re-copies it for each deferred listener — transaction_signal.h — so
    //! each thread holds its own copy.)  Atomics were deliberately NOT used:
    //! they would imply a cross-thread sharing the type does not support,
    //! misleading future readers, while the relaxed loads/stores also
    //! blocked the compiler from caching the memo across repeated subscripts.
    //!
    //! find() recovers identity from the payload itself: a hit requires
    //! &payload->node() == node (tier 0 stores no node; m_node is immutable —
    //! set once at construction, copied verbatim by clone()).  Staleness
    //! invariant: a node's tier-1 entry can lag its latest payload only while
    //! the MRU holds that latest payload (find checks tier 0 first, shadowing
    //! the stale entry), and the next displacement archives the latest
    //! payload over the stale slot (archive_ overwrites in place — one entry
    //! per node), so a tier-1 hit always returns the node's current payload.
    //!
    //! Validity: a node found in this snapshot is owned by the snapshot's
    //! packet tree (NodeList holds shared_ptr), so a cached Payload can
    //! neither dangle nor see address reuse while the snapshot lives.  For a
    //! Transaction, structural mutators (insert/release/swap) invalidate via
    //! ScopedLookupMemoInvalidate, and the snapshot-refill entry
    //! (Node::snapshot) clears before replacing m_packet.  The Transaction hit
    //! path additionally checks p->serial() == m_serial so only this
    //! transaction's clone is returned without a lookup.
    //! Layout note: the tier-0 head (mru / used / cursor) is the FIRST
    //! Snapshot member, so on a miss-dominated commit cycle every memo access
    //! lands on the same cache line as m_packet / m_serial / m_started_time —
    //! exactly like the original single-slot memo, whose "free ride" on the
    //! hot head line turned out to matter more than the operation counts
    //! (giving the memo its own line cost ~10 ns per commit).  The cold
    //! tier-1 slot array is a SEPARATE member (m_lookup_slots) placed at the
    //! tail of Snapshot; thanks to the lazy initialisation its cache line is
    //! never touched unless a displacement actually occurs.  Tier 1
    //! deliberately does NOT survive Snapshot copies (Slot's copy/assign are
    //! no-ops; copy_() drops `used`): copies re-warm on their first
    //! displacement, and copying the slots would tax every message /
    //! return-value Snapshot copy on the commit path.
    struct LookupMemo {
        enum : unsigned {SLOTS = 4};
        //! Tier 0 — the original single-slot memo, checked first.
        typename Node<XN>::Payload *mru = nullptr;
        bool used = false;
        unsigned cursor = 0;
        //! One tier-1 entry.  Members are deliberately NOT initialised:
        //! zeroing them would tax every Snapshot/Transaction construction for
        //! a tier most transactions never touch.  Lifecycle discipline
        //! instead: find() reads the slots only when `used` is set, and
        //! `used` is set only after archive_() has null-initialised every
        //! node gate (first use after construction, clear() or copy) and
        //! written its entry — so no indeterminate value is ever read.
        //! Copy/assign are no-ops (see the layout note).
        struct Slot {
            const Node<XN> *node;                  // no init — see above
            typename Node<XN>::Payload *payload;   // no init — see above
            Slot() noexcept {}
            Slot(const Slot &) noexcept {}
            Slot &operator=(const Slot &) noexcept { return *this; }
        };
        LookupMemo() noexcept = default;
        //! Copy carries tier 0 over (the copy shares m_packet's tree); the
        //! tier-1 slots are NOT copied, so `used` drops — the copy's own
        //! (indeterminate or stale) slots stay unreachable until its first
        //! archive_() re-initialises them.
        LookupMemo(const LookupMemo &x) noexcept { copy_(x); }
        LookupMemo &operator=(const LookupMemo &x) noexcept {
            copy_(x);
            return *this;
        }
        void copy_(const LookupMemo &x) noexcept {
            mru = x.mru;
            used = false;
        }
        //! O(1): stale slots are left in place but unreachable (`used` gates
        //! them) and re-initialised by the next archive_().
        void clear() noexcept {
            mru = nullptr;
            used = false;
        }
        //! Tier-0 fast path — kept tiny so it inlines into operator[] / at()
        //! byte-identically to the original single-slot memo: one load + the
        //! immutable m_node back-pointer compare.  A miss (including
        //! single-node transactions, which never set `used`) returns nullptr;
        //! the caller then consults find_slow_().
        typename Node<XN>::Payload *find_mru(const Node<XN> *n) const noexcept {
            auto *p = mru;
            if(p && (p->m_node == n))
                return p;
            return nullptr;
        }
        //! Tier-1 path — outlined so its scan never bloats the inlined hot
        //! site.  `used` gates it: an unused memo (the common single-node-Tx
        //! case) returns after one load.  A slot whose node matches yields
        //! its payload directly: the uniqueness + staleness invariants
        //! guarantee it is the node's current payload (see doc-block).
        KAME_STM_NOINLINE typename Node<XN>::Payload *find_slow_(
            const Node<XN> *n, const Slot *slotv) const noexcept {
            // NOTE: parameter is `slotv`, NOT `slots` — `slots` is a Qt
            // moc macro (`#define slots`); using it as an identifier here
            // makes `slots[i]` expand to `[i]` (a stray lambda) and breaks
            // every Qt TU that transitively includes this header.
            if( !used)
                return nullptr;
            for(unsigned i = 0; i < SLOTS; ++i)
                if(slotv[i].node == n)
                    return slotv[i].payload;
            return nullptr;
        }
        void set(const Node<XN> *n, typename Node<XN>::Payload *p,
            Slot *slotv) noexcept {
            auto *old = mru;
            mru = p;
            // Archive the displaced payload so alternating working sets stay
            // memoized.  Same-node replacement (e.g. committed -> clone) must
            // NOT archive: the outgoing payload is outdated for that node and
            // tier 1 may hold no fresher entry.
            if(old && (old->m_node != n))
                archive_(old, slotv);
        }
    private:
        // `slotv` (not `slots`): see find_slow_ — `slots` is a Qt macro.
        KAME_STM_NOINLINE void archive_(typename Node<XN>::Payload *old, Slot *slotv) noexcept {
            const Node<XN> *on = old->m_node;
            if( !used) {
                // First use since construction, clear() or copy: the slots
                // are indeterminate or stale.  Null every node gate before
                // matching/inserting below.
                for(unsigned i = 0; i < SLOTS; ++i)
                    slotv[i].node = nullptr;
            }
            for(unsigned i = 0; i < SLOTS; ++i) {
                if(slotv[i].node == on) {
                    slotv[i].payload = old;
                    return;   // in-place: keeps one entry per node.
                }
            }
            auto &s = slotv[cursor++ % SLOTS];   // FIFO replacement
            s.payload = old;
            s.node = on;
            used = true;
        }
    };
    //! Tier-0 memo head — FIRST member, sharing the hot cache line with
    //! m_packet / m_serial / m_started_time (see the layout note above).
    mutable LookupMemo m_lookup_memo;
    //! The snapshot.
    local_shared_ptr<typename Node<XN>::Packet> m_packet;
    int64_t m_serial;
    //! When this snapshot attempt started. Negotiation / backoff uses this
    //! (vs. the peer linkage's m_transaction_started_time) to decide who is
    //! "older" and therefore earns priority to commit first.
    //!
    //! Promoted from Transaction<XN> so snapshot() tree-walk paths and
    //! negotiate() helpers can be rewritten to take a single Snapshot&
    //! parameter instead of threading a separate started_time argument.
    //!
    //! Set once per object by either the standalone-Snapshot ctor
    //! (Snapshot(const Node&)) or the Transaction ctor — never reset by
    //! retries. The µs component (via NegotiationCounter::stamp_us)
    //! is what the livelock probe reports as `tx_age_us`; that label
    //! covers both Snapshot age and Transaction age depending on which
    //! ctor stamped this field.
    typename Node<XN>::NegotiationCounter::cnt_t m_started_time = {};
    //! Per-attempt TID observation bitset for the contention estimate.
    //! Also promoted from Transaction<XN>. The standalone-Snapshot ctor
    //! fills this in tree-walk; Transaction<XN> inherits and reuses.
    TidBitset m_tid_bitset;
    //! Retry count consumed by the livelock probe.
    //!
    //! Bumped from **two** distinct sites:
    //!   1. `Transaction::operator++()` — once per outer iterate_commit retry
    //!      (Tx-layer retry; covers Tx that never bundle).
    //!   2. `Node::snapshot()` retry loop — once per pure-Snapshot bundle retry
    //!      (Snapshot/bundle-layer retry; can fire without any Tx).
    //!
    //! The `m_tx_` prefix is therefore historical (predates the snapshot-side
    //! increment): the field aggregates both Tx-retry and bundle-retry counts.
    //! The name is retained for log-format / ABI continuity (the probe prints
    //! it as `my_tx_retries=…`); no single short prefix captures both sources
    //! without lying at one site or the other.
    //!
    //! Stays 0 for a pure Snapshot that needs no retry, and for a fresh
    //! Transaction (default-initialized). Consumed by the optional livelock
    //! probe to separate "CAS retries piling up (normal under contention)"
    //! from "Tx/bundle retries piling up while the linkage's CAS commits
    //! continue" — livelock at the Tx-or-bundle layer.
    uint32_t m_tx_retry_count = 0;
    //! Whether THIS Tx has taken privilege: Reserved stamps on Linkages it
    //! has tagged, or, with KAME_PER_LINKAGE_PRIVILEGE=0, the global
    //! `s_privileged_tidstamp` slot.  Set where that happens, by the probe in
    //! _negotiate_internal or by tag_as_contender() once claims_all(); the
    //! Reserved tags of a HIGHEST Tx alone do not set it.  Cleared by
    //! drop_tags_n_privilege(), and by _negotiate_internal when no Reserved
    //! stamp of ours is left (or the slot is not ours any more) or before it sleeps.
    //! It is counted (add_priv_count_slot()), so the Tx that has set it gives
    //! it back, once.  An inner Tx on the same thread has a flag of its own,
    //! and its destructor does not give back the outer's privilege.
    //!
    //! Not copied, moved or assigned with a Snapshot: \sa TagList.
    struct PrivilegeFlag {
        PrivilegeFlag() noexcept = default;
        PrivilegeFlag(const PrivilegeFlag &) noexcept {}
        PrivilegeFlag &operator=(const PrivilegeFlag &) noexcept {return *this;}
        PrivilegeFlag &operator=(bool x) noexcept {m_flag = x; return *this;}
        operator bool() const noexcept {return m_flag;}
    private:
        bool m_flag = false;
    };
    PrivilegeFlag m_registered_privileged;
    //! Retries of this transaction so far: attempts, and passes of the loops
    //! inside one.  Unlike m_tx_retry_count it never goes back.  Not copied or
    //! assigned with a Snapshot: \sa TagList.
    struct Retries {
        uint16_t count = 0; //!< stays at its maximum.  Two bytes fit in the padding.
        Retries() noexcept = default;
        Retries(const Retries &) noexcept {}
        Retries &operator=(const Retries &) noexcept {return *this;}
        void operator++() noexcept {count += (count != UINT16_MAX);}
    };
    Retries m_retries;
    //! Rule-0 patience (see tag_as_contender): the foreign Reserved stamp this
    //! Tx is currently waiting behind, and when it first saw it.  Single slot:
    //! if a grand-scope Tx alternates between different holders on different
    //! Linkages the memory thrashes and the patience never elapses — that is
    //! the conservative direction, and the pathological case this exists for
    //! is being stuck behind ONE holder.
    typename Node<XN>::NegotiationCounter::cnt_t m_seen_priv_stamp = 0;
    int64_t m_seen_priv_first_us = 0;
    //! Linkages whose m_transaction_started_time this Tx has tagged, or
    //! found tagged by an older one.  Held as shared_ptr to keep the Linkage
    //! alive until drop_tags_n_privilege() runs; otherwise dynamic-node
    //! release could leave a dangling reference in the cleanup loop.
    //! Inline-first-16 (fast_vector) keeps low-contention workloads
    //! zero-alloc.
    //!
    //! The tags, and the privilege (m_registered_privileged), have to be cleared
    //! once, by the object that has them: a Transaction, or a Snapshot still
    //! being taken.  So a copy, a move or an assignment of a Snapshot leaves them
    //! where they are, and only the move constructor of Transaction hands them
    //! over.  With all members copied and moved alike (until 2026-12-26), the
    //! privilege of a moved Transaction was given back twice (Python's
    //! `Transaction(node)` is moved, by pybind11), and a Snapshot moved from a
    //! Transaction that had not committed took its tags, and never cleared them.
    struct TagList : public fast_vector<local_shared_ptr<typename Node<XN>::Linkage>, 16> {
        TagList() = default;
        TagList(const TagList &) noexcept : TagList() {}
        TagList &operator=(const TagList &) noexcept {return *this;}
        void take(TagList &x) {
            using Base = fast_vector<local_shared_ptr<typename Node<XN>::Linkage>, 16>;
            Base::operator=(static_cast<Base &&>(x));
            x.clear();
        }
    };
    TagList m_tagged_linkages;

    // Per-Tx (= per-Snapshot) gate-return adaptive tightener.
    //
    //   m_last_gate_returned: set true on each gate-return, cleared
    //   by ScopedNeg::_on_cas_success.  Read at gate-return decision
    //   to detect "previous gate-return didn't lead to a CAS success"
    //   (= we stepped on peer's anti-phase).
    //
    //   m_gate_return_tighten: how far the band of the spin gate is
    //   narrowed.  Incremented on each detected fail, up to
    //   KAME_GATE_RETURN_MAX_TIGHTEN; reset to 0 on any CAS success.
    //   From the 2nd fail on, each step halves the upper bound of the band.
    //   \sa ScopedNegotiateLinkage::_neg_spin_block().
    bool     m_last_gate_returned = false;
    uint8_t  m_gate_return_tighten = 0;

    //! Tier-1 memo slots — LAST member so the cold 64 B stay off the hot
    //! head cache line; lazily initialised, not copied (see LookupMemo's
    //! layout note).
    mutable typename LookupMemo::Slot m_lookup_slots[LookupMemo::SLOTS];
#if defined(KAME_ADAPT_INSTRUMENT) && KAME_ADAPT_INSTRUMENT
    // INSTRUMENT: wall-clock (low 32 bits) at the most recent
    // gate-return decision.  Read in ScopedNeg::_on_cas_success to
    // compute the gate-return → CAS-success latency for the latency
    // histogram.  Also: my_kind at the time of gate-return for the
    // success/fail attribution.
    uint32_t m_gate_return_time_us = 0;
    uint8_t  m_gate_return_my_kind = 0;
#endif

    Snapshot() = default;
};
//! \brief Snapshot class which does not care of contents (Payload) for subnodes.\n
//! See \ref stmintro for basic ideas of this STM and code examples.
//! \sa Node, Snapshot, Transaction, SingleTransaction.
template <class XN, typename T>
class DECLSPEC_KAME SingleSnapshot : protected Snapshot<XN> {
public:
    explicit SingleSnapshot(const T &node) : Snapshot<XN>(node, false) {}
    SingleSnapshot(SingleSnapshot&&x) noexcept = default;

    //! \return a pointer to Payload for \a node.
    const typename T::Payload *operator->() const {
        return static_cast<const typename T::Payload *>(this->m_packet->payload().get());
    }
    //! \return reference to Payload for \a node.
    const typename T::Payload &operator*() const {
        return *operator->();
    }
protected:
};

// KAME_STM_ASSERT_PRIVILEGE knob lives in transaction_definitions.h.

// ScopedNegotiateLinkage<XN> definition lives in transaction_impl.h
// (only used by impl-side retry loops). Forward-declared near the top
// of this file; friend-declared in Node<XN> and Snapshot<XN>.

//! \brief A class supporting transactional writing for a subtree.\n
//! See \ref stmintro for basic ideas of this STM and code examples.\n
//!
//! Transaction inherits features of Snapshot.
//! Do something like the following to avoid a copy-on-write due to Transaction::operator[]():
//! \code
//! const Snapshot<NodeA> &shot(transaction_A);
//! double x = shot[chidnode].m_x; //reading a value of m_x stored in transaction_A.
//! \endcode
//! \sa Node, Snapshot, SingleSnapshot, SingleTransaction.
template <class XN>
class DECLSPEC_KAME Transaction : public Snapshot<XN> {
public:
    // Inherited bookkeeping now lives on Snapshot<XN> (base). Pull the
    // names into scope so member-function bodies don't need this->
    // qualification for every use.
    using Snapshot<XN>::m_started_time;
    using Snapshot<XN>::m_tid_bitset;
    using Snapshot<XN>::m_packet;
    using Snapshot<XN>::m_serial;
    using Snapshot<XN>::m_tagged_linkages;

    //! Be sure for the persistence of the \a node.
    //! \param[in] multi_nodal If false, the snapshot and following commitment are not aware of the contents of the child nodes.
    explicit Transaction(Node<XN>&node, bool multi_nodal = true) :
        Snapshot<XN>(), m_oldpacket(), m_multi_nodal(multi_nodal) {
        // `now_us_tagged()` auto-folds the lowprio bit — see
        // Snapshot ctor above for the priority-gated timeout rationale.
        m_started_time = Node<XN>::NegotiationCounter::now_us_tagged();
        // m_oneup (the running-slot acquire) is a by-value member, bumped in
        // the member-init list above — no per-Tx heap allocation.
        //
        // Same mid-construction-throw gap as the plain Snapshot ctor above
        // (see its comment): ~Transaction() — the only other place that drops
        // tags — is never invoked for an object whose constructor did not
        // complete.  The base ~Snapshot() DOES run, but carries no drop.
        try {
            node.snapshot( *this, multi_nodal);
        }
        catch(...) {
            this->drop_tags_n_privilege();
            throw;
        }
        assert( &m_packet->node() == &node);
        assert( &m_oldpacket->node() == &node);
    }
    //! \param[in] x The snapshot containing the old value of \a node.
    //! \param[in] multi_nodal If false, the snapshot and following commitment are not aware of the contents of the child nodes.
    explicit Transaction(const Snapshot<XN> &x, bool multi_nodal = true) noexcept : Snapshot<XN>(x),
        m_oldpacket(m_packet), m_multi_nodal(multi_nodal) {
        // A serial of our own.  operator[] takes a Payload (and reverseLookup()
        // a PacketList) that carries our m_serial for a clone this transaction
        // has made already, and writes to it in place.  The Snapshot returned
        // by iterate_commit(), or handed to a listener, still has the serial of
        // the transaction that made it, and so do the payloads that one
        // committed: under an inherited serial the first write went straight to
        // the live tree and to every Snapshot sharing it, and commit(), seeing
        // no change of packet, reported success without a CAS.  gen() keeps the
        // order of the Lamport clock: newer than \a x, hence newer than the
        // PacketWrapper that \a x was read from.
        m_serial = Node<XN>::SerialGenerator::gen(m_serial);
        m_started_time = Node<XN>::NegotiationCounter::now_us_tagged();
        // m_oneup bumped by its by-value member-init — no heap allocation.
    }
    //! Takes over the tags and the privilege too, which the move of the Snapshot leaves.
    Transaction(Transaction&&x) : Snapshot<XN>(static_cast<Snapshot<XN>&&>(x)),
        m_oldpacket(std::move(x.m_oldpacket)), m_multi_nodal(x.m_multi_nodal),
        m_messages(std::move(x.m_messages)), m_list_changes(std::move(x.m_list_changes)),
        m_inserted(std::move(x.m_inserted)),
        m_oneup(std::move(x.m_oneup)) {
        this->m_tagged_linkages.take(x.m_tagged_linkages);
        this->m_registered_privileged = (bool)x.m_registered_privileged;
        x.m_registered_privileged = false;
        this->m_retries.count = x.m_retries.count;
    }
    //! Releases any tagged linkages (clearing m_transaction_started_time
    //! when it is still ours) so later contenders don't race against
    //! a stale owner, and gives back the privilege if THIS Transaction has
    //! taken it (covers the abort path, so a fair-mode escape doesn't
    //! outlive its issuing Tx).
    ~Transaction() {
        Snapshot<XN>::drop_tags_n_privilege();
    }

    //! \return Copy-constructed Payload instance for \a node, which will be included in the commitment.
    template <class T>
    typename T::Payload &operator[](const shared_ptr<T> &node) {
        return operator[]( *node);
    }
    //! \return Copy-constructed Payload instance for \a node, which will be included in the commitment.
    template <class T>
    typename T::Payload &operator[](T &node) {
        assert(isMultiNodal() || ( &node == &this->m_packet->node()));
        // Memo hit only when the cached Payload is THIS transaction's clone
        // (serial match) — a mismatch means the copy-on-write below must run.
        // find_mru/find_slow_ validate node identity; see Snapshot::LookupMemo.
        typename Node<XN>::Payload *p = this->m_lookup_memo.find_mru( &node);
        if(p && (p->serial() == this->m_serial)) [[likely]]    // tier 0, inlined
            return *static_cast<typename T::Payload *>(p);
        if((p = this->m_lookup_memo.find_slow_( &node, this->m_lookup_slots))
                && (p->serial() == this->m_serial))            // tier 1
            return *static_cast<typename T::Payload *>(p);
        auto &packet(node.reverseLookup(this->m_packet, true, this->m_serial));
        auto &payload(packet->payload());
        if(payload->m_serial != this->m_serial)
            payload = payload->clone( *this, this->m_serial);
        this->m_lookup_memo.set( &node, payload.get(), this->m_lookup_slots);
        return *static_cast<typename T::Payload *>(payload.get());
    }
    bool isMultiNodal() const noexcept {return m_multi_nodal;}

    //! Reserves an event, to be emitted from \a talker with \a arg after the transaction is committed.
    template <typename T, typename ...Args>
    void mark(T &talker, Args&&...args) {
        if(auto m = talker.createMessage(this->m_serial, std::forward<Args>(args)...)) {
            m_messages.emplace_back(std::move(m));
        }
    }
    //! Cancels reserved events made toward \a x.
    //! \return # of unmarked events.
    int unmark(const shared_ptr<Listener> &x) {
        int canceled = 0;
        for(auto &&msg: m_messages)
            canceled += msg->unmark(x);
        return canceled;
    }

    bool isModified() const noexcept {
        return (this->m_packet != this->m_oldpacket);
    }
    //! \return true if succeeded.
    bool commit() {
        Node<XN> &node(this->m_packet->node());
        if( !isModified() || node.commit( *this)) {
            finalizeCommitment(node);
            return true;
        }
        return false;
    }
    //! Combination of commit() and operator++().
    bool commitOrNext() {
        if(commit())
            return true;
        ++( *this);
        return false;
    }
    //! Prepares for a next transaction after taking a snapshot for \a supernode.
    //! \return a snapshot for \a supernode.
    //! \throw NodeNotFoundError if the node of this transaction is no longer below
    //! \a supernode.  Only destroy the transaction then.
    Snapshot<XN> newTransactionUsingSnapshotFor(Node<XN> &supernode) {
        Snapshot<XN> shot( *this); //for node persistence.
        Node<XN> &node(this->m_packet->node());
        this->operator++();
        supernode.snapshot( *this, true);
        Snapshot<XN> shot_super( *this);
        Snapshot<XN> shot_this(node, shot_super);
        // Re-anchor the snapshot CONTENT only.  The stamps planted by the ++
        // above and by supernode.snapshot()'s bundling have to keep their
        // owner, or they are a ghost every negotiator waits behind.  Their
        // ledger (m_tagged_linkages) and the privilege stay with *this: an
        // assignment does not touch them (see TagList).  The rest of the
        // negotiation bookkeeping, m_started_time (the identity in the stamps)
        // first, is preserved EXPLICITLY, although shot_this, copied from *this
        // via shot_super, has the same values now.
        // transaction_reanchor_test pins the invariant.
        const auto saved_started = this->m_started_time;
        const auto saved_retry = this->m_tx_retry_count;
        const auto saved_bits = this->m_tid_bitset;
        this->Snapshot<XN>::operator=(shot_this);
        this->m_started_time = saved_started;
        this->m_tx_retry_count = saved_retry;
        this->m_tid_bitset = saved_bits;
        this->m_oldpacket = this->m_packet;
        return shot_super;
    }
    Transaction(const Transaction &tr) = delete; //non-copyable.
    Transaction& operator=(const Transaction &tr) = delete; //non-copyable.
private:
    friend class Node<XN>;
//	bool commitAt(Node<XN> &supernode) {
//		if(supernode.commit_at_super( *this)) {
//			finalizeCommitment(this->m_packet->node());
//			return true;
//		}
//		return false;
//	}
    //! Takes another snapshot and prepares for a next transaction.
    Transaction &operator++() {
        // The one commit-side site; see throw_if_starved_ for why here and not
        // in the three iterate_commit variants.
        Node<XN>::throw_if_starved_( *this);
        // Tx-layer retry counter feeding the livelock probe. Counts outer
        // iterate_commit iterations. The same field (m_tx_retry_count on
        // the Snapshot base, zero-initialised by default) is also bumped
        // from Node::snapshot()'s retry loop — see the doc-block at the
        // field declaration. The probe consumes the aggregated value.
        ++this->m_tx_retry_count;
        ++this->m_retries;
        Node<XN> &node(this->m_packet->node());
        // Pre-commit retry tag: kind = BUNDLE for multilevel
        // (multi-nodal) Tx, NONE for SingleTransaction.  See
        // Node::commit() comment.  An inner snapshot()/bundle() may
        // push BUNDLE on top (= same value, idempotent).  Previously
        // stamped `MultiNodalCommit` (=3), but that was an alias of
        // BUNDLE in every production path; slot 3 is now Reserved.
        detail::ScopedOpKind _op_kind_scope(
            isMultiNodal() ? detail::StampKind::BUNDLE
                           : detail::StampKind::NONE);
        if(isMultiNodal())
            this->tag_as_contender(node.m_link);
        // Preserve m_tid_bitset across retry cycles: contention evidence
        // from the previous attempt is directly relevant to the next one
        // (same linkages, same contenders). Clearing would reset C=1 on
        // every ++tr, losing adaptive jitter benefit.
        m_messages.clear();
        m_list_changes.clear();
        m_inserted.clear();
        // m_oneup is still held from ctor; nested-safe AcquireOneCount
        // means we must not re-acquire on every retry.
        this->m_packet->node().snapshot( *this, m_multi_nodal);
        return *this;
    }

    void finalizeCommitment(Node<XN> &node);

    local_shared_ptr<typename Node<XN>::Packet> m_oldpacket;
    const bool m_multi_nodal;
    // m_started_time, m_tid_bitset and m_tagged_linkages
    // live on Snapshot<XN> (the base class). Transaction retains only its
    // Transaction-specific members below.
    using MessageList = fast_vector<shared_ptr<Message_<Snapshot<XN>>>, 16>;
    MessageList m_messages;
    //! What this attempt has inserted with \a online_after_insertion (packet = null),
    //! or has released along with its packet.
    //! release() and a second insert() rely on it. The serial of the child's wrapper
    //! does not tell it: bundle() stamps it also on a wrapper that the release() of
    //! another transaction has left there.
    //! Linkages, not nodes, so that no other node can have the same address.
    using LinkagePtr = local_shared_ptr<typename Node<XN>::Linkage>;
    struct ListChange {
        LinkagePtr parent, child;
        local_shared_ptr<typename Node<XN>::Packet> packet;
    };
    fast_vector<ListChange, 2> m_list_changes;
    //! All that this attempt has inserted, released since or not, but not what insert()
    //! has thrown an exception for.  \sa Node::leadsBackTo().
    struct Inserted {
        LinkagePtr parent;
        shared_ptr<XN> child;
    };
    fast_vector<Inserted, 2> m_inserted;
    bool hasInsertedOnline(const Node<XN> &parent, const Node<XN> &child) const {
        for(auto &&x: m_list_changes) {
            if( !x.packet && (x.parent == parent.m_link) && (x.child == child.m_link))
                return true;
        }
        return false;
    }
    //! Running-slot RAII held BY VALUE (movable, disarm-on-move) — formerly
    //! a std::unique_ptr, which cost one heap allocation per Transaction
    //! (~26 % of a single-node commit's instructions were malloc/free in a
    //! system-allocator profile; this removes one alloc/free pair).
    typename Node<XN>::NegotiationCounter::AcquireOneCount m_oneup;
};

//! \brief Transaction which does not care of contents (Payload) of subnodes.\n
//! See \ref stmintro for basic ideas of this STM and code examples.
//! \sa Node, Transaction, Snapshot, SingleSnapshot.
template <class XN, typename T>
class DECLSPEC_KAME SingleTransaction : public Transaction<XN> {
public:
    explicit SingleTransaction(T &node) : Transaction<XN>(node, false) {}

    //! \return Copy-constructed Payload instance for \a node, which will be included in the commitment.
    typename T::Payload &operator*() noexcept {
        return ( *this)[static_cast<T &>(this->m_packet->node())];
    }
    //! \return Copy-constructed Payload instance for \a node, which will be included in the commitment.
    typename T::Payload *operator->() noexcept {
        return &( **this);
    }
protected:
};

template <class XN>
void Transaction<XN>::finalizeCommitment(Node<XN> &node) {
    // Bump the per-root-linkage Transaction-commit counter consumed by
    // the optional livelock probe. Relaxed load + store, not an RMW: a
    // winner whose finalizeCommitment() overlaps ours may lose one count
    // (see Linkage::m_tx_commit_count), and its readers tolerate that.
    auto &commits = node.m_link->m_tx_commit_count;
    commits.store(commits.load(std::memory_order_relaxed) + 1,
        std::memory_order_relaxed);
    // Clears our stamps, those on child linkages included, and the privilege.
    // Before m_started_time is zeroed: drop_tags_n_privilege() compares with it.
    this->drop_tags_n_privilege();
    m_started_time = 0;
    m_oneup.release();   // yield the running slot before messaging

    m_oldpacket.reset();
    //Messaging.
    // The listeners below are other people's code.  Two lines up, this function
    // already sheds the running slot "before messaging"; shedding a realtime
    // priority is the same idea and for a sharper reason — an immediate listener
    // that widens scope (the secondary-driver interface snapshots the whole
    // driver list) would otherwise do it at HIGHEST, putting two realtime
    // acquisition threads on one Linkage.  Demotes HIGHEST only; see
    // ScopedDemoteRealtime for why raising a lowprio committer would be wrong.
    // Gated on emptiness: a commit with no listeners -- most settings commits
    // -- has nothing to demote around.
    if( !m_messages.empty()) {
        ScopedDemoteRealtime _no_realtime_in_listeners;
        for(auto &&msg: m_messages) {
            // The commit is done and visible.  A std::bad_alloc that left here
            // would reach iterate_commit()'s handler, which is meant for a
            // failure BEFORE the commit and runs the closure again: the update
            // was applied twice.  talk() has served the other listeners first.
            try {
                msg->talk( *this);
            }
            catch (const std::bad_alloc &e) {
                Node<XN>::print_recoverable_error(e.what());
            }
        }
        m_messages.clear();
    }
}

//! Starvation check for the revocable priorities — see
//! KAME_STM_LOWPRIO_STARVE_MS.
//!
//! Called from exactly two places, which between them cover every unbounded
//! retry loop in the STM:
//!
//!   * `Transaction::operator++` — the commit retry step.  `iterate_commit`,
//!     `_if` and `_while` all reach it through `for(...;;++tr)`, and Python's
//!     `Transaction.__next__` reaches it through `commitOrNext()`, which calls
//!     `++(*this)` when the commit fails.  One site instead of four.
//!   * `Node::snapshot()`'s `for(int retry = 0;; ++retry)` — a Snapshot is
//!     read-only and has no `operator++`, so its retry loop would otherwise be
//!     unbounded.  This is the path a graph redraw takes when it snapshots an
//!     ancestor, i.e. the GUI-freeze case, so it matters at least as much as
//!     the commit side.
//!
//! Takes a `Snapshot` rather than a `Transaction` for that reason: both fields
//! it reads live on the base.  The lowprio bit comes off the object's own stamp
//! (folded at construction by `now_us_tagged`) rather than the thread-local
//! priority, so it reflects what the operation started as and costs no TLS
//! access, and the retry-count gate keeps the clock out of the fast path.
template <class XN>
inline void Node<XN>::throw_if_starved_(const Snapshot<XN> &shot) {
#if KAME_STM_LOWPRIO_STARVE_MS > 0
    using NC = typename Node<XN>::NegotiationCounter;
    if(shot.m_tx_retry_count < (uint32_t)KAME_STM_LOWPRIO_STARVE_MIN_RETRIES)
        return;
    if( !NC::stamp_is_lowprio(shot.m_started_time)) [[likely]]
        return;
    const int64_t age = (int64_t)NC::diff_us_packed(
        (typename NC::cnt_t)NC::now_us(), shot.m_started_time);
    if(age <= (int64_t)KAME_STM_LOWPRIO_STARVE_MS * 1000) [[likely]]
        return;
    // Null handler = no throw = today's behaviour.  See StarvationHandler.
    if(StarvationHandler h = starvationHandler())
        h((unsigned)shot.m_tx_retry_count, (long long)age);
#else
    (void)shot;
#endif
}

template <class XN>
template <typename Closure>
Snapshot<XN> Node<XN>::iterate_commit_if(Closure &&closure) {
    for(Transaction<XN> tr( *this);;++tr) {
        try {
            if( !closure(tr))
                continue; //skipping.
            if(tr.commit()) {
                return std::move(tr);
            }
        }
        catch (const std::bad_alloc &e) {
            Node<XN>::print_recoverable_error(e.what());
        }
    }
}
template <class XN>
template <typename Closure>
Snapshot<XN> Node<XN>::iterate_commit(Closure &&closure) {
    for(Transaction<XN> tr( *this);;++tr) {
          try {
              closure(tr);
              if(tr.commit()) {
                  return std::move(tr);
              }
          }
          catch (const std::bad_alloc &e) {
              Node<XN>::print_recoverable_error(e.what());
          }
    }
}
template <class XN>
template <typename Closure>
void Node<XN>::iterate_commit_while(Closure &&closure) {
    for(Transaction<XN> tr( *this);;++tr) {
        try {
            if( !closure(tr)) {
                 return;
            }
            if(tr.commit()) {
                return;
            }
        }
        catch (const std::bad_alloc &e) {
            Node<XN>::print_recoverable_error(e.what());
        }
    }
}

} //namespace Transactional

#endif /*TRANSACTION_H*/
