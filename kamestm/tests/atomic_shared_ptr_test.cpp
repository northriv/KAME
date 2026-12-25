//#define msecsleep(x) (x)

//#include "xtime.h"

#include "support_standalone.h"

#include <stdint.h>
#include <thread>
#include <vector>

#include "atomic_smart_ptr.h"
#include "xthread.cpp"

atomic<int> objcnt = 0;
atomic<long> total = 0;
atomic<int> xxx = 0;

class A {
public:
	A(long x) : m_x(x) {
//		fprintf(stdout, "c", x);
       ++objcnt;
       total += x;
       if(x < 0)
       		fprintf(stderr, " ??%d", (int)m_x);
	}
	virtual ~A() {
//		fprintf(stdout, "d", m_x);
		--objcnt;
       total -= m_x;
       assert(objcnt >= 0);
       if(total < 0)
       		fprintf(stderr, " ?%d,%d", (int)m_x, (int)total);
	}
    virtual long x() const {return m_x;}

long m_x;
};
class B : public A {
public:
    B(long x) : A(x) {
        ++objcnt;
//        fprintf(stdout, "C");
    }
    ~B() {
		--objcnt;
//        fprintf(stdout, "D");
    }
    virtual long x() const {return -m_x;}
    virtual long xorg() const {return m_x;}
};


atomic_shared_ptr<A> gp1, gp2, gp3;

void
start_routine() {
	printf("start\n");
	for(int i = 0; i < 400000; i++) {
    	local_shared_ptr<A> p1(new A(4));
    	assert(p1);
    	assert(p1.use_count() == 1);
    	local_shared_ptr<A> p2(new B(9));
    	local_shared_ptr<A> p3;
    	assert(!p3);

    	p2.swap(gp1);
    	gp2.reset(new A(32));
    	gp3.reset(new A(1001));

    	gp3.reset();
        gp1 = std::move(p2);
        assert( !p2);
    	p2 = gp1;
    	//! Self-assignment, on purpose: the classic way to break a refcounted
    	//! pointer is release-then-acquire, which destroys the pointee.  clang
    	//! flags it as -Wself-assign-overloaded, which is exactly the shape we
    	//! want to keep exercising — do not "fix" it.
    	gp1 = gp1;
    	p2.swap(p3);

    	// 4 CAS variants selected by i % 4 (against gp1):
    	//   0: compareAndSet      (strong, const oldr)
    	//   1: compareAndSetWeak  (weak,   const oldr)
    	//   2: compareAndSwap     (strong, mutable oldr — updates on mismatch)
    	//   3: compareAndSetWeak  (weak,   scoped_atomic_view; ADAPTIVE)
    	switch(i % 4) {
    	case 0:
        	for(;;) {
        		local_shared_ptr<A> p(gp1);
        		if(p) xxx = p->x();
            	if(gp1.compareAndSet(p, p1)) break;
        	}
        	break;
    	case 1:
        	for(;;) {
        		local_shared_ptr<A> p(gp1);
        		if(p) xxx = p->x();
            	if(gp1.compareAndSetWeak(p, p1)) break;
        	}
        	break;
    	case 2:
        	for(local_shared_ptr<A> p(gp1);;) {
        		if(p) xxx = p->x();
            	if(gp1.compareAndSwap(p, p1)) break;
        	}
        	break;
    	case 3:
        	for(;;) {
            	scoped_atomic_view<A> sp(gp1,
            		scoped_atomic_view<A>::ADAPTIVE_THRESHOLD);
        		if(sp) xxx = sp->x();
            	if(gp1.compareAndSetWeak(sp, p1)) break;
        	}
        	break;
    	}
    	// Always exercise compareAndSwap on gp3 every iteration.
    	for(local_shared_ptr<A> p(gp3);;) {
    		if(p)
    			xxx = p->x();
	    	if(gp3.compareAndSwap(p, p1)) {
	    		break;
	    	}
//    		printf("f");
    	}
	}
	printf("finish\n");
    return;
}

#define NUM_THREADS 4

//! Test class for local_weak_ptr — opt-in via atomic_weakable marker
//! triggers `make_local_shared<W>(args)` to do single-allocation
//! combined buffer + weak_refcnt.
class W : public atomic_weakable {
public:
    explicit W(long x) : m_x(x) { ++objcnt; total += x; }
    ~W() { --objcnt; total -= m_x; }
    long x() const { return m_x; }
private:
    long m_x;
};

//! Test class for DEFAULT local_weak_ptr — no marker inheritance.
//! Uses separate allocation (gref_<T> with weak_refcnt).
class WDefault {
public:
    explicit WDefault(long x) : m_x(x) { ++objcnt; total += x; }
    ~WDefault() { --objcnt; total -= m_x; }
    long x() const { return m_x; }
private:
    long m_x;
};

//! Basic local_weak_ptr sanity: construct from local_shared_ptr,
//! lock() while alive, expired() after the last strong drops, CB
//! deleted only when both counters hit zero.
static void test_local_weak_ptr_basic() {
    printf("test_local_weak_ptr_basic\n");
    int objcnt_before = objcnt;
    {
        local_shared_ptr<W> sp = make_local_shared<W>(42);
        assert(objcnt == objcnt_before + 1);
        local_weak_ptr<W> wp(sp);
        assert( !wp.expired());
        {
            local_shared_ptr<W> locked = wp.lock();
            assert(locked);
            assert(locked->x() == 42);
            assert(sp.use_count() == 2);
        }
        assert(sp.use_count() == 1);
        sp.reset();
        //!< Object is destroyed (strong=0) but CB lives for the weak.
        assert(objcnt == objcnt_before);
        assert(wp.expired());
        assert( !wp.lock());
    }
    //!< wp out of scope → CB freed.
}

//! Concurrent lock() racing strong destruction: stresses try_promote
//! CAS loop + release_strong_zero's fast-path branch.
static void test_local_weak_ptr_race() {
    printf("test_local_weak_ptr_race\n");
    constexpr int N = 4;
    static constexpr int ITERS = 10000;  // static: usable in the no-capture lambda on MSVC
    int objcnt_before = objcnt;
    std::thread ths[N];
    for(int t = 0; t < N; ++t) {
        ths[t] = std::thread([](){
            for(int i = 0; i < ITERS; ++i) {
                local_shared_ptr<W> sp = make_local_shared<W>(i + 1);
                local_weak_ptr<W> wp(sp);
                {
                    auto l = wp.lock();
                    assert(l && l->x() == i + 1);
                }
                sp.reset();
                assert(wp.expired());
            }
        });
    }
    for(auto &t : ths) t.join();
    assert(objcnt == objcnt_before);
}

//! Test local_weak_ptr with DEFAULT class (no marker) — validates that
//! weak_refcnt is present in gref_<T> by default.  Uses 2-alloc path
//! (separate T + control block).
static void test_local_weak_ptr_default() {
    printf("test_local_weak_ptr_default\n");
    int objcnt_before = objcnt;
    {
        //!< 2-allocation path: new WDefault + new gref_<WDefault>
        local_shared_ptr<WDefault> sp(new WDefault(99));
        assert(objcnt == objcnt_before + 1);
        local_weak_ptr<WDefault> wp(sp);
        assert( !wp.expired());
        {
            local_shared_ptr<WDefault> locked = wp.lock();
            assert(locked);
            assert(locked->x() == 99);
            assert(sp.use_count() == 2);
        }
        assert(sp.use_count() == 1);
        sp.reset();
        //!< Object destroyed (strong=0) but CB lives for weak.
        assert(objcnt == objcnt_before);
        assert(wp.expired());
        assert( !wp.lock());
    }
    //!< wp out of scope → CB freed.
}

//! Race test for default-T weak_ptr.
static void test_local_weak_ptr_default_race() {
    printf("test_local_weak_ptr_default_race\n");
    constexpr int N = 4;
    static constexpr int ITERS = 10000;  // static: usable in the no-capture lambda on MSVC
    int objcnt_before = objcnt;
    std::thread ths[N];
    for(int t = 0; t < N; ++t) {
        ths[t] = std::thread([](){
            for(int i = 0; i < ITERS; ++i) {
                local_shared_ptr<WDefault> sp(new WDefault(i + 1));
                local_weak_ptr<WDefault> wp(sp);
                {
                    auto l = wp.lock();
                    assert(l && l->x() == i + 1);
                }
                sp.reset();
                assert(wp.expired());
            }
        });
    }
    for(auto &t : ths) t.join();
    assert(objcnt == objcnt_before);
}

//! Something that tells, outside of itself, that it has been destroyed.
template <class Base>
struct Tells : public Base {
    explicit Tells(std::atomic<bool> &destroyed) : m_destroyed(destroyed) {}
    ~Tells() { m_destroyed = true; }
private:
    std::atomic<bool> &m_destroyed;
};
struct NoMarker {};

//! One thread lets go of the last strong reference while another one, that has
//! no strong reference, makes one by lock().  Either lock() is late and gives
//! null, or the object lives until that reference is gone too.  reset() used to
//! read the count (1), then store 0 and destroy; a lock() in between was lost.
template <class Base>
static void test_local_weak_ptr_last_reset(const char *name) {
    printf("test_local_weak_ptr_last_reset, %s\n", name);
    typedef Tells<Base> X;
    constexpr int ROUNDS = 300000;
    std::atomic<int> begun{0}, locked{0}, ended{0};
    std::atomic<bool> destroyed{false};
    local_shared_ptr<X> strong;
    local_weak_ptr<X> weak;
    std::thread reader([&]() {
        for(int i = 1; i <= ROUNDS; ++i) {
            while(begun < i)
                std::this_thread::yield();
            while(auto p = weak.lock()) {
                for(int k = 0; k < 10; ++k) {
                    if(destroyed || (p.use_count() < 1)) {
                        fprintf(stderr, "failed: lock() gave an object that was being destroyed, round %d\n", i);
                        fflush(stderr);
                        std::_Exit(1);
                    }
                }
                locked = i;
            }
            locked = i;
            ended = i;
        }
    });
    for(int i = 1; i <= ROUNDS; ++i) {
        destroyed = false;
        if constexpr (std::is_base_of<atomic_emplaced, X>::value)
            strong = make_local_shared<X>(destroyed);
        else
            strong = local_shared_ptr<X>(new X(destroyed));
        weak = strong;
        begun = i;
        while(locked < i)
            std::this_thread::yield();
        for(volatile int k = 0; k < i % 50; k = k + 1) {}
        strong.reset();
        while(ended < i)
            std::this_thread::yield();
        if( !destroyed) {
            fprintf(stderr, "failed: never destroyed, round %d\n", i);
            fflush(stderr);
            std::_Exit(1);
        }
    }
    reader.join();
}

//! Counts its destructions, and stays in place for the next use.
struct Stays : public atomic_countable {
    static std::atomic<long> s_destroyed;
    static void atomic_intrusive_dispose(Stays *) { ++s_destroyed; }
    alignas(128) long pad;      //!< one to a cache line
};
std::atomic<long> Stays::s_destroyed{0};

//! A scoped_atomic_view is moved into a local_shared_ptr, which is let go at
//! once, while another thread copies the same atomic_shared_ptr and by that
//! turns the tag of the view into a count.  Nobody takes the object out of the
//! atomic_shared_ptr, so it must stay.  On weakly ordered CPUs, the count that
//! reset() read could be an old 1, when the tag was found gone by a relaxed load.
static void test_scoped_view_to_local() {
    printf("test_scoped_view_to_local\n");
    constexpr int ROUNDS = 6000, N = 8192;
    struct alignas(128) Slot { atomic_shared_ptr<Stays> ptr; };
    std::vector<Stays> objs(N);
    std::vector<Slot> slots(N);
    std::vector<scoped_atomic_view<Stays>> views(N);
    std::vector<local_shared_ptr<Stays>> copies(N);
    std::atomic<int> begun{0}, ended{0};
    std::thread copier([&]() {
        for(int r = 1; r <= ROUNDS; ++r) {
            while(begun < r)
                std::this_thread::yield();
            for(int i = 0; i < N; ++i)
                copies[i] = local_shared_ptr<Stays>(slots[i].ptr);
            ended = r;
        }
    });
    for(int r = 1; r <= ROUNDS; ++r) {
        for(int i = 0; i < N; ++i) {
            objs[i].refcnt = 1;
            slots[i].ptr = local_shared_ptr<Stays>( &objs[i]);
        }
        for(int i = 0; i < N; ++i)
            views[i] = scoped_atomic_view<Stays>(slots[i].ptr);
        Stays::s_destroyed = 0;
        begun = r;
        for(volatile int k = 0; k < r * 37 % 900; k = k + 1) {}
        for(int i = 0; i < N; ++i)
            local_shared_ptr<Stays> p(std::move(views[i]));
        while(ended < r)
            std::this_thread::yield();
        long early = Stays::s_destroyed;
        for(int i = 0; i < N; ++i) {
            slots[i].ptr.reset();
            copies[i].reset();
        }
        if(early || (Stays::s_destroyed != N)) {
            fprintf(stderr, "failed: %ld of %d destroyed while in use, %ld in all, round %d\n",
                early, N, (long)Stays::s_destroyed, r);
            fflush(stderr);
            std::_Exit(1);
        }
    }
    copier.join();
}

//! A move of an atomic_shared_ptr empties the source and leaves the pointer
//! in the destination, by construction and by assignment, to the same type,
//! a base and a const one.  It used to copy (the source kept its pointer),
//! and the converting move did not compile.
static void test_atomic_move() {
    printf("test_atomic_move\n");
    int objcnt_before = objcnt;
    {
        local_shared_ptr<B> b(new B(5));
        atomic_shared_ptr<B> s1(b);
        atomic_shared_ptr<B> s2(std::move(s1));
        assert( !s1 && local_shared_ptr<B>(s2) == b);
        atomic_shared_ptr<B> s3(new B(6));
        s3 = std::move(s2);                             //!< B(6) dropped
        assert( !s2 && local_shared_ptr<B>(s3) == b);
        atomic_shared_ptr<A> s4(std::move(s3));
        assert( !s3 && local_shared_ptr<A>(s4) == b);
        atomic_shared_ptr<const A> s5(std::move(s4));
        assert( !s4 && local_shared_ptr<const A>(s5) == b);
        assert(b.use_count() == 2);                     //!< b and s5: nothing left behind
        assert(objcnt == objcnt_before + 2);            //!< b alone (a B counts twice)
    }
    assert(objcnt == objcnt_before);
}

//! A move assigned to itself keeps the pointer and its count, as
//! std::shared_ptr's and std::weak_ptr's do ([util.smartptr.shared.assign],
//! [util.smartptr.weak.assign]): a vector compacted in place moves an element
//! onto itself (`v[keep++] = std::move(v[q])` with keep == q).  Until
//! 2026-11-19 `t.swap(*this); t.reset();` left it null (moe-dreams' lander
//! then read through a null HostRows and crashed).
static void test_self_move() {
    printf("test_self_move\n");
    int objcnt_before = objcnt;
    {
        local_shared_ptr<W> sp = make_local_shared<W>(7);
        local_shared_ptr<W> &same = sp;
        sp = std::move(same);
        assert(sp && sp->x() == 7 && sp.use_count() == 1);
        local_weak_ptr<W> wp(sp);
        local_weak_ptr<W> &wsame = wp;
        wp = std::move(wsame);
        assert( !wp.expired() && wp.lock() == sp);
        std::vector<local_shared_ptr<W>> v;
        for(long i = 0; i < 6; ++i) v.push_back(make_local_shared<W>(i + 1));
        size_t keep = 0;
        for(size_t q = 0; q < v.size(); ++q)          //!< the even ones kept in place: moved onto themselves first
            if(q % 2 == 0) v[keep++] = std::move(v[q]);
        v.resize(keep);
        assert(v.size() == 3 && v[0]->x() == 1 && v[1]->x() == 3 && v[2]->x() == 5);
        assert(objcnt == objcnt_before + 4);          //!< sp and the three kept
    }
    assert(objcnt == objcnt_before);
}

int
main(int argc, char **argv)
{
    test_local_weak_ptr_basic();
    test_local_weak_ptr_race();
    test_local_weak_ptr_default();
    test_local_weak_ptr_default_race();
    test_local_weak_ptr_last_reset<atomic_weakable>("atomic_weakable");
    test_local_weak_ptr_last_reset<NoMarker>("default");
    test_scoped_view_to_local();
    test_atomic_move();
    test_self_move();

    std::thread threads[NUM_THREADS];

    for(int i = 0; i < NUM_THREADS; i++) {
        std::thread th( &start_routine);
        threads[i].swap(th);
    }
    for(int i = 0; i < NUM_THREADS; i++) {
        threads[i].join();
    }
	printf("join\n");
	gp1.reset();
	gp2.reset();
	gp3.reset();
	if(objcnt != 0) {
    	printf("failed\n");
    	return -1;
    }
    if(total != 0) {
    	printf("failed\n");
    	return -1;
    }
	printf("succeeded\n");
	return 0;
}
