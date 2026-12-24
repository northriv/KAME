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
//! A closure's update reaches the tree exactly once, and only by a commit.
//!
//! (1) `Transaction(const Snapshot &)` must have a serial of its own.  With
//!     the serial of the Snapshot, which iterate_commit() hands out together
//!     with payloads carrying the same serial, operator[] took the committed
//!     payload for a clone of its own: the write changed the live tree and
//!     the Snapshot without a commit, and commit() reported success although
//!     it had done nothing.
//! (2) A listener that runs out of memory must not repeat the transaction
//!     whose commit it was told about.  The std::bad_alloc went up through
//!     commit() to iterate_commit()'s handler, which ran the closure again.
//!
//! Both found on 2026-12-24 while comparing the code with the TLA+ models,
//! which cover neither: serials that decide on copy-on-write, and what
//! happens after a commit.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include "xthread.cpp"
#include <cstdio>
#include <new>

class LongNode : public Transactional::Node<LongNode> {
public:
    struct Payload : public Transactional::Node<LongNode>::Payload {
        long m_x = 0;
        Transactional::Talker<Transactional::Snapshot<LongNode>, int> m_tlk;
        Transactional::TalkerOnce<Transactional::Snapshot<LongNode>, int> m_tlkOnce;
    };
};
template class Transactional::Node<LongNode>;
using Snapshot = Transactional::Snapshot<LongNode>;
using Transaction = Transactional::Transaction<LongNode>;

// What an application supplies for listeners; none here is deferred.
namespace Transactional {
Listener::Listener(FLAGS f) : m_flags(f) {}
unsigned int Listener::delay_ms() const {return 0;}
void BufferedEvent::registerEvent(std::unique_ptr<BufferedEvent>) {}
}
XKameError::XKameError(const XString &s, const char *f, int l) :
    std::runtime_error("XKameError"), m_msg(s), m_file(f), m_line(l), m_errno(0) {}
void XKameError::print() {}
const char *XKameError::what() const throw() {return "XKameError";}

static int s_failures = 0;
#define VERIFY(cond) do { if( !(cond)) { \
    fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    ++s_failures; } } while(0)

struct Counter {
    int calls = 0, throws = 0;
    void on(const Snapshot &, int) {
        ++calls;
        if(throws > 0) {
            --throws;
            throw std::bad_alloc();
        }
    }
};
struct Writer {
    shared_ptr<LongNode> node;
    long during = -1;
    bool committed = false;
    void on(const Snapshot &shot, int) {
        Transaction tr(shot);
        tr[ *node].m_x += 100;
        during = Snapshot( *node)[ *node].m_x;
        committed = tr.commit();
    }
};

static void snapshot_to_transaction() {
    // top -> mid -> {a, b}: the write has to copy packet lists on two levels.
    shared_ptr<LongNode> top(LongNode::create<LongNode>()), mid(LongNode::create<LongNode>()),
        a(LongNode::create<LongNode>()), b(LongNode::create<LongNode>());
    top->insert(mid);
    mid->insert(a);
    mid->insert(b);
    {
        Snapshot shot = top->iterate_commit([&](Transaction &tr){ tr[ *a].m_x = 1; });
        Transaction tr(shot);
        VERIFY( !tr.isModified());
        VERIFY(shot.isOlderThan(tr));
        tr[ *a].m_x += 100;
        tr[ *b].m_x += 100;
        VERIFY(tr.isModified());
        VERIFY(shot[ *a].m_x == 1);
        VERIFY(shot[ *b].m_x == 0);
        VERIFY(Snapshot( *top)[ *a].m_x == 1);
        VERIFY(tr.commit());
        VERIFY(shot[ *a].m_x == 1);
        VERIFY(Snapshot( *top)[ *a].m_x == 101);
        VERIFY(Snapshot( *b)[ *b].m_x == 100);
    }
    {   // Never committed: nothing may show.
        Snapshot shot = a->iterate_commit([&](Transaction &tr){ tr[ *a].m_x = 1; });
        {
            Transaction tr(shot);
            tr[ *a].m_x += 100;
        }
        VERIFY(shot[ *a].m_x == 1);
        VERIFY(Snapshot( *a)[ *a].m_x == 1);
    }
    {   // Somebody else commits first: fails, and the retry sees that commit.
        Snapshot shot = a->iterate_commit([&](Transaction &tr){ tr[ *a].m_x = 1; });
        Transaction tr(shot);
        tr[ *a].m_x += 100;
        a->iterate_commit([&](Transaction &tr2){ tr2[ *a].m_x += 10; });
        VERIFY( !tr.commitOrNext());
        tr[ *a].m_x += 100;
        VERIFY(tr.commit());
        VERIFY(Snapshot( *a)[ *a].m_x == 111);
    }
    {   // Two transactions from one Snapshot: independent, one wins.
        Snapshot shot = a->iterate_commit([&](Transaction &tr){ tr[ *a].m_x = 1; });
        Transaction tr1(shot), tr2(shot);
        tr1[ *a].m_x += 100;
        tr2[ *a].m_x += 200;
        VERIFY(tr1[ *a].m_x == 101);
        VERIFY(tr2[ *a].m_x == 201);
        VERIFY(tr1.commit());
        VERIFY( !tr2.commit());
        VERIFY(Snapshot( *a)[ *a].m_x == 101);
    }
    {   // TalkerOnce drops a second message of the SAME transaction only.
        Counter counter;
        shared_ptr<Transactional::Listener> lsn;
        a->iterate_commit([&](Transaction &tr){
            lsn = tr[ *a].m_tlkOnce.connect(counter, &Counter::on); });
        Snapshot shot = a->iterate_commit([&](Transaction &tr){
            tr[ *a].m_x = 1;
            tr.mark(tr[ *a].m_tlkOnce, 1);
            tr.mark(tr[ *a].m_tlkOnce, 2);
        });
        VERIFY(counter.calls == 1);
        Transaction tr(shot);
        tr[ *a].m_x = 2;
        tr.mark(tr[ *a].m_tlkOnce, 3);
        VERIFY(tr.commit());
        VERIFY(counter.calls == 2);
    }
}
static void snapshot_in_listener() {
    shared_ptr<LongNode> a(LongNode::create<LongNode>());
    Writer writer;
    writer.node = a;
    shared_ptr<Transactional::Listener> lsn;
    a->iterate_commit([&](Transaction &tr){ lsn = tr[ *a].m_tlk.connect(writer, &Writer::on); });
    Snapshot shot = a->iterate_commit([&](Transaction &tr){
        tr[ *a].m_x = 1;
        tr.mark(tr[ *a].m_tlk, 0);
    });
    VERIFY(writer.during == 1);
    VERIFY(writer.committed);
    VERIFY(shot[ *a].m_x == 1);
    VERIFY(Snapshot( *a)[ *a].m_x == 101);
}
static void out_of_memory_in_listener() {
    shared_ptr<LongNode> a(LongNode::create<LongNode>());
    Counter failing, next, other;
    shared_ptr<Transactional::Listener> lsn1, lsn2, lsn3;
    a->iterate_commit([&](Transaction &tr){
        lsn1 = tr[ *a].m_tlk.connect(failing, &Counter::on);
        lsn2 = tr[ *a].m_tlk.connect(next, &Counter::on);
        lsn3 = tr[ *a].m_tlkOnce.connect(other, &Counter::on);
    });
    int runs = 0;
    long expected = 0;
    auto update = [&](Transaction &tr) {
        ++runs;
        tr[ *a].m_x += 1;
        tr.mark(tr[ *a].m_tlk, 0);
        tr.mark(tr[ *a].m_tlkOnce, 0);
    };
    // Every variant: the closure once, the value once, every listener once.
    auto check = [&](const char *variant) {
        ++expected;
        long x = Snapshot( *a)[ *a].m_x;
        if((runs != expected) || (x != expected) || (failing.calls != expected)
            || (next.calls != expected) || (other.calls != expected)) {
            fprintf(stderr, "FAIL %s: closure %d, value %ld, listeners %d %d %d, expected %ld each\n",
                variant, runs, x, failing.calls, next.calls, other.calls, expected);
            ++s_failures;
            runs = failing.calls = next.calls = other.calls = (int)expected;
            a->iterate_commit([&](Transaction &tr){ tr[ *a].m_x = expected; });
        }
    };
    failing.throws = 1;
    a->iterate_commit(update);
    check("iterate_commit");
    failing.throws = 1;
    a->iterate_commit_if([&](Transaction &tr){ update(tr); return true; });
    check("iterate_commit_if");
    failing.throws = 1;
    a->iterate_commit_while([&](Transaction &tr){ update(tr); return true; });
    check("iterate_commit_while");
    failing.throws = 1;
    try {
        for(Transaction tr( *a);;) {
            update(tr);
            if(tr.commitOrNext())
                break;
        }
    }
    catch (const std::bad_alloc &) {
        VERIFY( !"commitOrNext() threw after its commit");
    }
    check("commitOrNext");

    // A failure BEFORE the commit is still retried.
    int attempts = 0;
    a->iterate_commit([&](Transaction &tr){
        tr[ *a].m_x += 1;
        if( !attempts++)
            throw std::bad_alloc();
    });
    ++expected;
    VERIFY(attempts == 2);
    VERIFY(Snapshot( *a)[ *a].m_x == expected);

    // Without a transaction the caller hears of it, after everybody was served.
    int before = next.calls;
    failing.throws = 1;
    bool thrown = false;
    Snapshot shot( *a);
    try {
        shot.talk(shot[ *a].m_tlk, 0);
    }
    catch (const std::bad_alloc &) {
        thrown = true;
    }
    VERIFY(thrown);
    VERIFY(next.calls == before + 1);
}

int main() {
    snapshot_to_transaction();
    snapshot_in_listener();
    out_of_memory_in_listener();
    if(s_failures) {
        fprintf(stderr, "%d failure(s)\n", s_failures);
        return -1;
    }
    printf("succeeded\n");
    return 0;
}
