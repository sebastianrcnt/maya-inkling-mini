// src/ik2/ik2_ssd.hpp - maya-ik2's SSD tier for the offload path's routed experts (host code only, no GPU runtime:
// tests/ik2_ssd_test.cpp runs it over a file of fake experts).
//
// The offload path keeps three tiers when the experts do not all fit in RAM beside the system:
//  - VRAM: the tier ExpertCache plans, as without this file;
//  - RAM: the experts the profile (IK2_WARM's picks) values most a byte, read once at load and pinned in place in the
//    layers' blocks (plan_ram: as many as the budget - MemAvailable less a margin, or IK2_RAM_STORE_GB - holds);
//  - disk: the rest, read from the model's files when a token picks one, into the read cache below (Store): whole
//    experts in slots of RAM of its own (pinned and mapped, so the GPU fetches from a slot as from the pinned tier),
//    read past the page cache (O_DIRECT, maya-ds4's RAM store's choice: the page cache knows nothing of which experts
//    are hot and reads a page at a time), by several reader threads, the least recently used slot given up first.
// The bytes are the file's either way, so every tier gives the same experts and the same sums.
//
// The slot holds an expert as the pinned tier does: gate, up, down back to back (Geo::dst), so the fetch and the CPU
// lane read it as they read a pinned one.  An unbuffered read lands the aligned span in the reader's own buffer and its
// bytes are copied into place (a matrix seldom starts on a page in the file).
//
// Server answers the GPU's mailboxes (ik2_ssd_box.h): a visit's disk experts read (or found in a slot) and their
// slots' addresses given back, held until the next job; the next layer's likely experts read ahead on a guess.
#pragma once

#include "../ds4/ds4_os.hpp"
#include "ik2_ssd_box.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ik2::ssd {

namespace os = maya::ds4::os;

// ---- the RAM tier's size and contents

/// the margin kept free beside the RAM tier and the read cache: IK2_RAM_MARGIN_GB, else an eighth of the RAM, at least
/// 8 GiB (the system, the server, the other services on the box)
inline uint64_t default_margin(uint64_t total) { return std::max<uint64_t>((uint64_t) 8 << 30, total / 8); }
/// the RAM there is for the experts: what is free now less the margin (0: none)
inline uint64_t ram_budget(uint64_t avail, uint64_t margin) { return avail > margin ? avail - margin : 0; }

/// The RAM tier: of the experts the VRAM tier does not hold (vram[key] 0), the ones of the most value a byte - the
/// profile's picks (value empty: every expert alike, the lower layers first) over the expert's bytes (sb[layer]) - while
/// the budget holds them.  ram[key] 1: pinned in RAM; 0 and not in VRAM: on disk.  Returns the bytes taken.
inline uint64_t plan_ram(const std::vector<double>& value, const std::vector<char>& vram, const std::vector<size_t>& sb,
                         int E, uint64_t budget, std::vector<uint8_t>& ram) {
    const int L = (int) sb.size();
    const size_t n = (size_t) L * E;
    ram.assign(n, 0);
    std::vector<int> idx;
    idx.reserve(n);
    for (size_t k = 0; k < n; ++k)
        if (!vram[k]) idx.push_back((int) k);
    auto val = [&](int k) { return value.size() == n ? value[(size_t) k] / (double) sb[(size_t) (k / E)] : 0.0; };
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return val(a) > val(b); });
    uint64_t used = 0;
    for (int k : idx) {
        const size_t b = sb[(size_t) (k / E)];
        if (used + b > budget) continue;   // (a smaller expert of another layer may still fit)
        ram[(size_t) k] = 1;
        used += b;
    }
    return used;
}

// ---- the read cache

class Store {
public:
    /// a layer's experts in the files: expert e's part r is bytes[r] at off[r] + e stride[r] of file file[r], and goes
    /// to dst[r] in the slot - a part a read: gate, up, down, or a fused gate_up and down (bytes[2] 0); n_exp 0: a layer
    /// not read from disk
    struct Geo {
        int n_exp = 0;
        int file[3] = {-1, -1, -1};
        uint64_t off[3] = {0, 0, 0}, stride[3] = {0, 0, 0}, bytes[3] = {0, 0, 0};
        size_t dst[3] = {0, 0, 0};
    };
    struct Cfg {
        size_t budget = 0;    // bytes (whole slots)
        int readers = 8;      // reading threads
        bool direct = true;   // O_DIRECT where the file system takes it (else the page cache, dropped after each read)
        // the slots' memory once allocated (pinned and mapped for the GPU there; false: the store fails) and before it
        // is freed
        std::function<bool(void*, size_t)> on_alloc;
        std::function<void(void*, size_t)> on_free;
        std::function<void(int layer, int e, int r)> before_read;   // (tests) a reader about to read
    };
    struct Counts {
        std::atomic<int64_t> asks{0}, hits{0}, misses{0}, reads{0}, bytes{0}, direct_bytes{0}, wait_ns{0}, guesses{0},
            guess_used{0}, guess_wasted{0}, guess_dropped{0}, evicted{0}, failed{0}, no_slot{0};
    };

    Store() = default;
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;
    ~Store() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            quit_ = true;
            demand_q_.clear();
            guess_q_.clear();
        }
        q_cv_.notify_all();
        for (std::thread& t : th_) t.join();
        for (os::fd_t f : fd_buf_) os::close_fd(f);
        for (os::fd_t f : fd_dir_) os::close_fd(f);
        if (base_) {
            if (cfg_.on_free) cfg_.on_free(base_, bytes_);
            os::anon_free(base_, bytes_);
        }
    }

    bool init(const Cfg& c, const std::vector<Geo>& geo, const std::vector<std::string>& paths, std::string& err) {
        cfg_ = c;
        geo_ = geo;
        size_t sb = 0;
        span_ = 0;
        for (const Geo& g : geo_) {
            if (g.n_exp <= 0) continue;
            if (g.bytes[0] == 0) {
                err = "the SSD tier: a layer's experts of no bytes";
                return false;
            }
            for (int r = 0; r < 3; ++r) {
                if (g.bytes[r] == 0) continue;
                if (g.file[r] < 0 || (size_t) g.file[r] >= paths.size()) {
                    err = "the SSD tier: a layer's expert matrix in no file";
                    return false;
                }
                sb = std::max<size_t>(sb, g.dst[r] + (size_t) g.bytes[r]);
                for (int e : {0, g.n_exp - 1})
                    span_ = std::max<uint64_t>(span_, os::direct_span(g.off[r] + (uint64_t) e * g.stride[r], g.bytes[r]));
            }
        }
        // (a slot's size: the largest expert's, rounded to whole pages - each slot starts on a page)
        slot_ = (sb + 4095) / 4096 * 4096;
        if (slot_ == 0) {
            err = "the SSD tier: no layer of experts on disk";
            return false;
        }
        n_ = cfg_.budget / slot_;
        if (n_ < 2) {
            err = "the SSD tier: its read cache holds fewer than two experts";
            return false;
        }
        bytes_ = n_ * slot_;
        base_ = (uint8_t*) os::anon_alloc(bytes_, -1, 1);
        if (!base_) {
            err = "the SSD tier: no RAM for the read cache";
            return false;
        }
        std::memset(base_, 0, bytes_);   // (the pages taken now, not on the first reads)
        if (cfg_.on_alloc && !cfg_.on_alloc(base_, bytes_)) {
            os::anon_free(base_, bytes_);
            base_ = nullptr;
            err = "the SSD tier: the read cache could not be pinned";
            return false;
        }
        for (const std::string& p : paths) {
            fd_buf_.push_back(os::open_par(p));
            fd_dir_.push_back(cfg_.direct ? os::open_direct(p) : os::kBadFd);
            if (fd_buf_.back() == os::kBadFd) {
                err = "the SSD tier: cannot open " + p;
                return false;
            }
        }
        slots_.reset(new Slot[n_]);
        for (size_t s = n_; s-- > 0;) free_.push_back((int) s);
        where_.resize(geo_.size());
        for (size_t l = 0; l < geo_.size(); ++l) where_[l].assign((size_t) std::max(0, geo_[l].n_exp), -1);
        for (int i = 0; i < std::max(1, cfg_.readers); ++i) th_.emplace_back([this] { reader(); });
        return true;
    }

    size_t slot_bytes() const { return slot_; }
    size_t slots() const { return n_; }
    size_t bytes() const { return bytes_; }
    const Counts& counts() const { return counts_; }
    bool covers(int layer, int e) const {
        return layer >= 0 && layer < (int) geo_.size() && e >= 0 && e < geo_[(size_t) layer].n_exp;
    }
    const uint8_t* ptr(int s) const { return base_ + (size_t) s * slot_; }

    /// (layer, e) pinned in a slot: there already (read or on its way: a guess becomes a demand read), else its reads
    /// queued before every guess.  -1: no slot free of pins (the caller reads it another way).
    int request(int layer, int e) {
        if (!covers(layer, e)) return -1;
        counts_.asks.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu_);
        int s = where_[(size_t) layer][(size_t) e];
        if (s >= 0 && slots_[(size_t) s].pin == 0 && slots_[(size_t) s].left.load(std::memory_order_acquire) == 0 &&
            slots_[(size_t) s].bad.load(std::memory_order_acquire)) {
            drop(s);   // (a guess whose read failed: read again)
            s = -1;
        }
        if (s >= 0) {
            Slot& sp = slots_[(size_t) s];
            if (sp.guess) {
                sp.guess = false;
                counts_.guess_used.fetch_add(1, std::memory_order_relaxed);
                if (sp.left.load(std::memory_order_acquire) > 0) promote(s);
            } else {
                counts_.hits.fetch_add(1, std::memory_order_relaxed);
            }
            ++sp.pin;
            touch(s);
            return s;
        }
        s = take();
        if (s < 0) {
            counts_.no_slot.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        counts_.misses.fetch_add(1, std::memory_order_relaxed);
        fill(s, layer, e, false);
        slots_[(size_t) s].pin = 1;
        return s;
    }
    /// until slot s's reads have landed; false: one failed (its bytes are not the expert's)
    bool wait(int s) {
        Slot& sp = slots_[(size_t) s];
        if (sp.left.load(std::memory_order_acquire) > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return sp.left.load(std::memory_order_acquire) == 0; });
            counts_.wait_ns.fetch_add(
                (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                std::memory_order_relaxed);
        }
        return !sp.bad.load(std::memory_order_acquire);
    }
    bool ready(int s) const { return slots_[(size_t) s].left.load(std::memory_order_acquire) == 0; }
    void unpin(int s) {
        std::lock_guard<std::mutex> lk(mu_);
        Slot& sp = slots_[(size_t) s];
        if (sp.pin > 0) --sp.pin;
        if (sp.pin == 0 && sp.bad.load(std::memory_order_acquire) && sp.left.load(std::memory_order_acquire) == 0)
            drop(s);   // (a failed read: read again on the next ask)
    }
    /// (layer, e) read on a guess, behind every demand read, unpinned - unless it is here or on its way
    bool guess(int layer, int e) {
        if (!covers(layer, e)) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (where_[(size_t) layer][(size_t) e] >= 0) return false;
        const int s = take();
        if (s < 0) return false;
        fill(s, layer, e, true);
        counts_.guesses.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    /// the guesses still all queued (none of their reads begun): dropped, their slots free.  Returns how many.
    size_t drop_guesses() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<int> gone;
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            if (guess_q_.empty()) return 0;
            std::vector<int> per;   // (slot -> its jobs queued)
            for (const Job& j : guess_q_) {
                if ((int) per.size() <= j.slot) per.resize((size_t) j.slot + 1, 0);
                ++per[(size_t) j.slot];
            }
            for (size_t s = 0; s < per.size(); ++s)
                if (per[s] > 0 && slots_[s].guess && slots_[s].pin == 0 &&
                    per[s] == parts(geo_[(size_t) slots_[s].layer]))
                    gone.push_back((int) s);
            if (gone.empty()) return 0;
            guess_q_.erase(std::remove_if(guess_q_.begin(), guess_q_.end(),
                                          [&](const Job& j) {
                                              return std::find(gone.begin(), gone.end(), j.slot) != gone.end();
                                          }),
                           guess_q_.end());
        }
        for (int s : gone) {
            slots_[(size_t) s].left.store(0, std::memory_order_release);
            drop(s);
        }
        counts_.guess_dropped.fetch_add((int64_t) gone.size(), std::memory_order_relaxed);
        return gone.size();
    }
    /// (layer, e) here and read (no pin: for estimates)
    bool has(int layer, int e) const {
        if (!covers(layer, e)) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        return s >= 0 && slots_[(size_t) s].left.load(std::memory_order_acquire) == 0;
    }

private:
    struct Slot {
        int layer = -1, e = -1, pin = 0;
        bool used = false;                 // holds an expert (or is reading one)
        bool guess = false;                // read on a guess, not asked for since
        int prev = -1, next = -1;          // the order of use (oldest first): every used slot
        std::atomic<int> left{0};          // its matrices' reads still to land
        std::atomic<bool> bad{false};
    };
    struct Job {
        int slot = -1, layer = -1, e = -1, r = 0;
    };

    static int parts(const Geo& g) { return g.bytes[2] ? 3 : g.bytes[1] ? 2 : 1; }
    void unlink(int s) {
        Slot& sp = slots_[(size_t) s];
        if (sp.prev >= 0) slots_[(size_t) sp.prev].next = sp.next;
        else if (head_ == s) head_ = sp.next;
        if (sp.next >= 0) slots_[(size_t) sp.next].prev = sp.prev;
        else if (tail_ == s) tail_ = sp.prev;
        sp.prev = sp.next = -1;
    }
    void link_back(int s) {
        Slot& sp = slots_[(size_t) s];
        sp.prev = tail_;
        sp.next = -1;
        if (tail_ >= 0) slots_[(size_t) tail_].next = s;
        else head_ = s;
        tail_ = s;
    }
    void touch(int s) {
        unlink(s);
        link_back(s);
    }
    void drop(int s) {   // (mu_)
        Slot& sp = slots_[(size_t) s];
        if (sp.layer >= 0 && where_[(size_t) sp.layer][(size_t) sp.e] == s) where_[(size_t) sp.layer][(size_t) sp.e] = -1;
        unlink(s);
        sp.layer = sp.e = -1;
        sp.pin = 0;
        sp.used = sp.guess = false;
        free_.push_back(s);
    }
    // a slot for a new expert: a free one, else the least recently used one with no pin and no read under way (mu_)
    int take() {
        if (free_.empty())
            for (int s = head_; s >= 0; s = slots_[(size_t) s].next) {
                Slot& sp = slots_[(size_t) s];
                if (sp.pin > 0 || sp.left.load(std::memory_order_acquire) > 0) continue;
                if (sp.guess) counts_.guess_wasted.fetch_add(1, std::memory_order_relaxed);
                counts_.evicted.fetch_add(1, std::memory_order_relaxed);
                drop(s);
                break;
            }
        if (free_.empty()) return -1;
        const int s = free_.back();
        free_.pop_back();
        return s;
    }
    void fill(int s, int layer, int e, bool guess) {   // (mu_)
        Slot& sp = slots_[(size_t) s];
        sp.layer = layer, sp.e = e, sp.pin = 0, sp.used = true, sp.guess = guess;
        const Geo& g = geo_[(size_t) layer];
        const int np = parts(g);
        sp.bad.store(false, std::memory_order_relaxed);
        sp.left.store(np, std::memory_order_release);
        where_[(size_t) layer][(size_t) e] = s;
        link_back(s);
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            for (int r = 0; r < np; ++r) (guess ? guess_q_ : demand_q_).push_back(Job{s, layer, e, r});
        }
        q_cv_.notify_all();
    }
    void promote(int s) {   // (mu_) a guess's queued reads now demand reads
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            for (auto it = guess_q_.begin(); it != guess_q_.end();) {
                if (it->slot == s) {
                    demand_q_.push_back(*it);
                    it = guess_q_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        q_cv_.notify_all();
    }
    bool read(const Job& j, uint8_t* bounce) {
        const Geo& g = geo_[(size_t) j.layer];
        const size_t f = (size_t) g.file[j.r];
        const uint64_t off = g.off[j.r] + (uint64_t) j.e * g.stride[j.r], n = g.bytes[j.r];
        uint8_t* dst = base_ + (size_t) j.slot * slot_ + g.dst[j.r];
        if (cfg_.before_read) cfg_.before_read(j.layer, j.e, j.r);
        if (fd_dir_[f] != os::kBadFd && os::pread_direct(fd_dir_[f], bounce, n, off)) {
            std::memcpy(dst, bounce + off % os::kDirectAlign, (size_t) n);
            counts_.direct_bytes.fetch_add((int64_t) n, std::memory_order_relaxed);
            return true;
        }
        if (!os::pread_par(fd_buf_[f], dst, n, off)) return false;
#ifdef POSIX_FADV_DONTNEED
        ::posix_fadvise((int) fd_buf_[f], (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);   // (the page cache not kept)
#endif
        return true;
    }
    void reader() {
        // (the thread's own aligned buffer for the unbuffered reads: the largest span)
        const size_t bb = (size_t) span_ + os::kDirectAlign;
        uint8_t* bounce = (uint8_t*) os::anon_alloc(bb, -1, 1, false);
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [&] { return quit_ || !demand_q_.empty() || !guess_q_.empty(); });
                if (quit_) break;
                std::deque<Job>& q = !demand_q_.empty() ? demand_q_ : guess_q_;
                j = q.front();
                q.pop_front();
            }
            const bool ok = bounce && read(j, bounce);
            Slot& sp = slots_[(size_t) j.slot];
            if (!ok) {
                sp.bad.store(true, std::memory_order_release);
                counts_.failed.fetch_add(1, std::memory_order_relaxed);
            }
            counts_.bytes.fetch_add((int64_t) geo_[(size_t) j.layer].bytes[j.r], std::memory_order_relaxed);
            if (sp.left.fetch_sub(1, std::memory_order_acq_rel) == 1) counts_.reads.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(done_mu_);
            }
            done_cv_.notify_all();
        }
        if (bounce) os::anon_free(bounce, bb);
    }

    Cfg cfg_;
    std::vector<Geo> geo_;
    uint64_t span_ = 0;
    size_t slot_ = 0, n_ = 0, bytes_ = 0;
    uint8_t* base_ = nullptr;
    std::vector<os::fd_t> fd_buf_, fd_dir_;
    std::unique_ptr<Slot[]> slots_;
    std::vector<int> free_;
    std::vector<std::vector<int>> where_;   // [layer][e]: its slot, -1
    int head_ = -1, tail_ = -1;
    mutable std::mutex mu_;   // (the slots' bookkeeping; before q_mu_ when both)
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<Job> demand_q_, guess_q_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::vector<std::thread> th_;
    Counts counts_;
};

// ---- the GPU's mailboxes answered

/// A thread polls the job and ahead words (spins while they come, naps once they stop): a job's experts requested
/// (pinned), waited for, their slots' device addresses (host address + dev_off) written back and its seq last; the
/// previous job's pins let go then (the GPU has copied those before it posts another).  An ahead note's experts on
/// disk (is_disk) read on a guess, the guesses not begun dropped first.
class Server {
public:
    Server(Store& st, SsdJob* job, SsdDone* done, SsdAhead* ahead, std::function<bool(int, int)> is_disk,
           intptr_t dev_off = 0)
        : st_(st), job_(job), done_(done), ahead_(ahead), is_disk_(std::move(is_disk)), dev_off_(dev_off) {
        // (the words as they are now, before the thread: a job posted while it starts is not taken as old)
        last_ = *(volatile uint32_t*) &job_->seq;
        last_a_ = ahead_ ? *(volatile uint32_t*) &ahead_->seq : 0;
        th_ = std::thread([this] { loop(); });
    }
    ~Server() {
        quit_.store(true);
        if (th_.joinable()) th_.join();
        for (int s : held_) st_.unpin(s);
    }
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    unsigned long long jobs() const { return jobs_.load(); }
    unsigned long long experts() const { return experts_.load(); }
    unsigned long long aheads() const { return aheads_.load(); }

private:
    void serve_job(uint32_t seq) {
        const int n = std::clamp((int) *(volatile int*) &job_->n, 0, (int) kBoxMax);
        const int layer = *(volatile int*) &job_->layer;
        int e[kBoxMax];
        for (int i = 0; i < n; ++i) e[i] = *(volatile int*) &job_->e[i];
        for (int s : held_) st_.unpin(s);
        held_.clear();
        uint32_t err = 0;
        int sl[kBoxMax];
        for (int i = 0; i < n; ++i) {
            sl[i] = st_.request(layer, e[i]);
            if (sl[i] < 0) err = 1;
            else held_.push_back(sl[i]);
        }
        for (int i = 0; i < n; ++i) {
            const bool ok = sl[i] >= 0 && st_.wait(sl[i]);
            if (!ok) err = 1;
            done_->src[i] = ok ? (const uint8_t*) ((intptr_t) st_.ptr(sl[i]) + dev_off_) : nullptr;
        }
        done_->err = err;
        experts_.fetch_add((unsigned long long) n);
        jobs_.fetch_add(1);
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t*) &done_->seq = seq;
    }
    void serve_ahead() {
        const int n = std::clamp((int) *(volatile int*) &ahead_->n, 0, (int) kAheadMax);
        const int layer = *(volatile int*) &ahead_->layer;
        st_.drop_guesses();
        for (int i = 0; i < n; ++i) {
            const int e = *(volatile int*) &ahead_->e[i];
            if (is_disk_(layer, e)) st_.guess(layer, e);
        }
        aheads_.fetch_add(1);
    }
    void loop() {
        uint32_t last = last_, last_a = last_a_;
        auto idle_since = std::chrono::steady_clock::now();
        while (!quit_.load(std::memory_order_relaxed)) {
            bool did = false;
            if (ahead_) {
                const uint32_t a = *(volatile uint32_t*) &ahead_->seq;
                if (a != last_a) {
                    last_a = a;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    serve_ahead();
                    did = true;
                }
            }
            const uint32_t seq = *(volatile uint32_t*) &job_->seq;
            if (seq != last) {
                last = seq;
                std::atomic_thread_fence(std::memory_order_acquire);
                serve_job(seq);
                did = true;
            }
            if (did) {
                idle_since = std::chrono::steady_clock::now();
                continue;
            }
            const double idle = std::chrono::duration<double>(std::chrono::steady_clock::now() - idle_since).count();
            if (idle < 0.02) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(idle < 1.0 ? 50 : 500));
            }
        }
    }

    Store& st_;
    SsdJob* job_;
    SsdDone* done_;
    SsdAhead* ahead_;
    std::function<bool(int, int)> is_disk_;
    intptr_t dev_off_;
    std::vector<int> held_;
    uint32_t last_ = 0, last_a_ = 0;
    std::atomic<bool> quit_{false};
    std::atomic<unsigned long long> jobs_{0}, experts_{0}, aheads_{0};
    std::thread th_;
};

}  // namespace ik2::ssd
