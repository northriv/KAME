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
//! What a FLAG_AVOID_DUP listener is left with, however the threads that talk
//! to it interleave: the newest event.
//!
//! (1) A thread that talks late takes a newer event out and puts it back.
//!     What came out in exchange was thrown away unseen, also if a third
//!     thread had put in a newer one still.  The listener ended with an old
//!     value until the next change.
//! (2) If the registration of the event ran out of memory, the event stayed
//!     with the listener.  Every later one was then merged into it, and
//!     nothing was registered any more.
//!
//! Not covered, and not promised: a thread that talks of an older commit after
//! a newer event has been issued.

#include "support_standalone.h"
#include "transaction.h"
#include "transaction_impl.h"
#include "xthread.cpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

class LongNode : public Transactional::Node<LongNode> {
public:
    struct Payload : public Transactional::Node<LongNode>::Payload {
        Transactional::Talker<Transactional::Snapshot<LongNode>, int> m_tlk;
    };
};
template class Transactional::Node<LongNode>;
using Snapshot = Transactional::Snapshot<LongNode>;
using Transaction = Transactional::Transaction<LongNode>;
using Transactional::Listener;

// The application's side: a queue, which drain() empties as KAME's main thread
// does with its own.
static std::mutex s_mutex;
static std::deque<std::unique_ptr<Transactional::BufferedEvent>> s_queue;
static int s_fail = 0;
static int s_registered = 0;
namespace Transactional {
Listener::Listener(FLAGS f) : m_flags(f) {}
unsigned int Listener::delay_ms() const {return 0;}
void BufferedEvent::registerEvent(std::unique_ptr<BufferedEvent> e) {
    std::lock_guard<std::mutex> lock(s_mutex);
    if(s_fail) {
        --s_fail;
        throw std::bad_alloc();
    }
    ++s_registered;
    s_queue.push_back(std::move(e));
}
}
XKameError::XKameError(const XString &s, const char *f, int l) :
    std::runtime_error("XKameError"), m_msg(s), m_file(f), m_line(l), m_errno(0) {}
void XKameError::print() {}
const char *XKameError::what() const throw() {return "XKameError";}

static void drain() {
    for(;;) {
        std::unique_ptr<Transactional::BufferedEvent> e;
        {
            std::lock_guard<std::mutex> lock(s_mutex);
            if(s_queue.empty())
                return;
            e = std::move(s_queue.front());
            s_queue.pop_front();
        }
        e->talkBuffered();
    }
}

static int s_failures = 0;
#define VERIFY(cond) do { if( !(cond)) { \
    fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    ++s_failures; } } while(0)

//! Of a Snapshot, only the order counts here.  The hook runs once, at the next
//! comparison: between the two exchanges of the thread that talks.
struct Shot {
    int serial;
    static std::function<void()> s_hook;
    bool isOlderThan(const Shot &x) const {
        if(s_hook) {
            auto hook = std::move(s_hook);
            s_hook = nullptr;
            hook();
        }
        return serial < x.serial;
    }
    bool operator==(const Shot &x) const {return serial == x.serial;}
};
std::function<void()> Shot::s_hook;

struct Receiver {
    int last = -1, calls = 0;
    void onNode(const Snapshot &, int v) {last = v; ++calls;}
    void onShot(const Shot &, int v) {last = v; ++calls;}
};
static constexpr int FLAGS_MERGE = Listener::FLAG_MAIN_THREAD_CALL | Listener::FLAG_AVOID_DUP;

struct Fixture {
    Transactional::Talker<Shot, int> talker;
    Receiver receiver;
    std::shared_ptr<Listener> listener;
    Fixture() : listener(talker.connect(receiver, &Receiver::onShot, FLAGS_MERGE)) {s_registered = 0;}
    void talk(int serial, int value) {talker.talk(Shot{serial}, value);}
    void talk(int serial) {talk(serial, serial);}
};

static void events_in_any_order() {
    {
        Fixture f;
        f.talk(1); f.talk(2); f.talk(3);
        drain();
        VERIFY((f.receiver.last == 3) && (f.receiver.calls == 1) && (s_registered == 1));
    }
    {
        Fixture f;
        f.talk(3); f.talk(1); f.talk(2);
        drain();
        VERIFY((f.receiver.last == 3) && (f.receiver.calls == 1) && (s_registered == 1));
    }
    {
        // Two events of one Snapshot: the later one counts.
        Fixture f;
        f.talk(5, 50); f.talk(5, 51);
        drain();
        VERIFY((f.receiver.last == 51) && (f.receiver.calls == 1));
    }
}

static void newer_event_while_putting_back() {
    {
        Fixture f;
        f.talk(2);
        Shot::s_hook = [&]{ f.talk(3); };
        f.talk(1); // has taken 2 out when 3 comes in
        drain();
        VERIFY((f.receiver.last == 3) && (f.receiver.calls == 1) && (s_registered == 1));
    }
    {
        // Twice in a row.
        Fixture f;
        f.talk(2);
        Shot::s_hook = [&]{
            f.talk(3);
            Shot::s_hook = [&]{ f.talk(4); };
        };
        f.talk(1);
        drain();
        VERIFY((f.receiver.last == 4) && (f.receiver.calls == 1) && (s_registered == 1));
    }
    {
        // The older event is issued before the newer one is put back.
        Fixture f;
        f.talk(2);
        Shot::s_hook = [&]{ drain(); };
        f.talk(1);
        drain();
        VERIFY((f.receiver.last == 2) && (f.receiver.calls == 2) && (s_registered == 2));
    }
}

static void registration_out_of_memory() {
    std::shared_ptr<LongNode> node(LongNode::create<LongNode>());
    Receiver receiver;
    std::shared_ptr<Listener> listener;
    node->iterate_commit([&](Transaction &tr){
        listener = tr[ *node].m_tlk.connect(receiver, &Receiver::onNode, FLAGS_MERGE);
    });
    auto put = [&](int v) {
        node->iterate_commit([&](Transaction &tr){
            tr.mark(tr[ *node].m_tlk, v);
        });
        drain();
    };
    put(1);
    VERIFY(receiver.last == 1);
    s_fail = 1;
    put(2);
    VERIFY(s_fail == 0);
    VERIFY(receiver.last == 1); // this one is lost,
    put(3);
    VERIFY(receiver.last == 3); // the next one is not.
    put(4);
    VERIFY(receiver.last == 4);
}

//! Before the fix, about one round in fifty ended with an old value.
static void many_threads() {
    constexpr int THREADS = 4, TALKS = 3;
    Fixture f;
    std::atomic<int> round{0}, done{0}, serial{0};
    std::atomic<bool> quit{false};
    std::vector<std::thread> threads;
    for(int t = 0; t < THREADS; ++t)
        threads.emplace_back([&]{
            for(int k = 1;; ++k) {
                while(round < k) {
                    if(quit) return;
                    std::this_thread::yield();
                }
                for(int i = 0; i < TALKS; ++i)
                    f.talk(++serial);
                ++done;
            }
        });
    int rounds = 0, stale = 0;
    auto start = std::chrono::steady_clock::now();
    while((rounds < 200000) && (std::chrono::steady_clock::now() - start < std::chrono::seconds(2))) {
        done = 0;
        ++round;
        ++rounds;
        while(done < THREADS)
            std::this_thread::yield();
        drain();
        if(f.receiver.last != serial)
            ++stale;
    }
    quit = true;
    for(auto &t: threads)
        t.join();
    printf("%d rounds of %d threads, %d ended with an old value\n", rounds, THREADS, stale);
    VERIFY(stale == 0);
}

int main() {
    events_in_any_order();
    newer_event_while_putting_back();
    registration_out_of_memory();
    many_threads();
    if(s_failures) {
        fprintf(stderr, "%d failure(s)\n", s_failures);
        return 1;
    }
    printf("OK\n");
    return 0;
}
