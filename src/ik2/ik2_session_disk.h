// src/ik2/ik2_session_disk.h - the session cache's disk tier (IK2_SESSION_DISK_DIR, off when unset).
//
// Every session the RAM cache (IK2_SESSION_CACHE_GB) puts aside is also written to a file in the directory, by a
// thread of its own (the request that put it aside does not wait); a later request - after the RAM cache let it go, or
// after the engine restarted - that starts with a file's tokens (and adapter set: the per-position signature) reads it
// back into the RAM cache and takes it up from there.  The directory holds at most IK2_SESSION_DISK_GB (64), the least
// recently used file going first; a session written again at a later turn replaces the files of its earlier turns.
//
// A file is used only by an engine that would compute the same state: its header carries a key over the engine's
// binary (size and time), the model and drafter files (path, size, time), the command line and every IK2_* setting
// but IK2_SESSION_*; a file with another key, or whose checksum does not match, is deleted, not read.  Files are 0600
// in a 0700 directory: they hold the conversations' state.
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace ik2::sdisk {

/// a session's state as the RAM cache keeps it (main's Stash adds its bookkeeping)
struct Data {
    std::vector<int> tok;                           // the session's tokens up to its snapshot (pos)
    std::vector<uint64_t> sig;
    int pos = 0;
    std::vector<std::vector<float>> h;              // [visit * 4 + conv]
    std::vector<std::vector<uint8_t>> kv_k, kv_v;   // [visit]: a full layer's rows 0 .. pos - 1, a window's Snap copy
    std::vector<uint8_t> draft;
};

inline uint64_t hash_bytes(uint64_t h, const void* p, size_t n) {   // (8 bytes a step; not cryptographic)
    const uint8_t* b = (const uint8_t*) p;
    uint64_t a = h ^ 0xcbf29ce484222325ull, c = 0x6a09e667f3bcc909ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        a = (a ^ w) * 0x100000001b3ull;
        c += w ^ (c >> 29);
    }
    for (; i < n; ++i) a = (a ^ b[i]) * 0x100000001b3ull;
    return a ^ (c * 0x9e3779b97f4a7c15ull) ^ (uint64_t) n;
}
inline uint64_t hash_str(uint64_t h, const std::string& s) { return hash_bytes(h, s.data(), s.size()); }
/// a file's identity: its path, size and modification time (0 when it does not exist)
inline uint64_t file_id(uint64_t h, const std::string& path) {
    struct stat st{};
    if (path.empty() || stat(path.c_str(), &st) != 0) return hash_str(h, "-");
    char* rp = realpath(path.c_str(), nullptr);
    h = hash_str(h, rp ? rp : path);
    std::free(rp);
    const int64_t v[3] = {(int64_t) st.st_size, (int64_t) st.st_mtim.tv_sec, (int64_t) st.st_mtim.tv_nsec};
    return hash_bytes(h, v, sizeof v);
}
/// the IK2_* settings but IK2_SESSION_*, sorted
inline uint64_t env_id(uint64_t h) {
    std::vector<std::string> v;
    for (char** e = environ; e && *e; ++e)
        if (!std::strncmp(*e, "IK2_", 4) && std::strncmp(*e, "IK2_SESSION_", 12)) v.emplace_back(*e);
    std::sort(v.begin(), v.end());
    for (const auto& s : v) h = hash_str(h, s) + 1;
    return h;
}

struct Entry {
    std::string file;
    std::vector<int> tok;
    std::vector<uint64_t> sig;
    int pos = 0;
    size_t bytes = 0;
    double used = 0;   // (seconds since the epoch: the file's time)
};

class Tier {
  public:
    static constexpr uint32_t kMagic = 0x53324b49;   // "IK2S"
    static constexpr uint32_t kVersion = 1;

    bool on() const { return !dir_.empty(); }
    size_t bytes() const { return total_; }
    size_t files() const { return idx_.size(); }

    /// open the directory (made 0700 if missing), index its files, delete those of another key; false: off
    bool init(const std::string& dir, size_t cap, uint64_t key, std::string& note) {
        if (dir.empty() || !cap) return false;
        if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return note = "cannot make " + dir, false;
        DIR* d = opendir(dir.c_str());
        if (!d) return note = "cannot open " + dir, false;
        dir_ = dir, cap_ = cap, key_ = key;
        int dropped = 0;
        while (dirent* de = readdir(d)) {
            const std::string n = de->d_name;
            const std::string path = dir_ + "/" + n;
            if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {   // (a write cut short)
                unlink(path.c_str()), ++dropped;
                continue;
            }
            if (n.size() < 6 || n.compare(n.size() - 5, 5, ".ik2s") != 0) continue;
            Entry e;
            if (read_head(path, e)) idx_.push_back(std::move(e)), total_ += idx_.back().bytes;
            else unlink(path.c_str()), ++dropped;
        }
        closedir(d);
        evict(std::string());
        char b[160];
        std::snprintf(b, sizeof b, "%zu sessions (%.1f GiB) on disk, up to %.1f GiB; %d stale or broken deleted",
                      idx_.size(), total_ / 1073741824.0, cap_ / 1073741824.0, dropped);
        note = b;
        th_ = std::thread([this] { loop(); });
        return true;
    }
    ~Tier() {
        if (!th_.joinable()) return;
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        th_.join();
    }

    /// write d in the background (d must stay as it is until wait(id)); the id to wait for
    uint64_t put(const Data* d) {
        if (!on()) return 0;
        std::lock_guard<std::mutex> g(mu_);
        q_.push_back({++last_id_, d});
        cv_.notify_all();
        return last_id_;
    }
    /// until every write asked for is done (the engine's QUIT)
    void flush() {
        uint64_t id;
        {
            std::lock_guard<std::mutex> g(mu_);
            id = last_id_;
        }
        wait(id);
    }
    /// until put's id is written (or given up)
    void wait(uint64_t id) {
        if (!id || !on()) return;
        std::unique_lock<std::mutex> g(mu_);
        cv_.wait(g, [&] { return done_id_ >= id; });
    }
    /// the longest file whose session `ids` starts with (and has a token past), longer than min_pos
    bool find(const std::vector<int>& ids, const std::vector<uint64_t>& sig, int min_pos, Entry& out) {
        if (!on()) return false;
        std::lock_guard<std::mutex> g(mu_);
        const Entry* best = nullptr;
        for (const auto& e : idx_) {
            if (e.pos >= (int) ids.size() || e.pos <= min_pos || (best && e.pos <= best->pos)) continue;
            bool m = true;
            for (int i = 0; m && i < e.pos; ++i)
                m = e.tok[i] == ids[i] && (i < (int) e.sig.size() ? e.sig[i] : (uint64_t) 0) == sig[i];
            if (m) best = &e;
        }
        if (best) out = *best;
        return best != nullptr;
    }
    /// read a file found into d; false (the file deleted) when it does not read back whole
    bool load(const Entry& e, Data& d, std::string& err) {
        const std::string path = dir_ + "/" + e.file;
        const int fd = open(path.c_str(), O_RDONLY);
        bool ok = fd >= 0;
        uint64_t h = 0;
        auto rd = [&](void* p, size_t n, bool sum = true) {
            uint8_t* b = (uint8_t*) p;
            for (size_t o = 0; ok && o < n;) {
                const ssize_t r = ::read(fd, b + o, std::min<size_t>(n - o, 1 << 26));
                if (r <= 0) ok = false;
                else o += (size_t) r;
            }
            if (ok && sum) h = hash_bytes(h, p, n);
            return ok;
        };
        uint32_t hd[2] = {};
        uint64_t key = 0, cnt[6] = {};
        int32_t pos = 0;
        rd(hd, sizeof hd), rd(&key, 8), rd(&pos, 4), rd(cnt, sizeof cnt);
        ok = ok && hd[0] == kMagic && hd[1] == kVersion && key == key_ && pos == e.pos && cnt[0] == (uint64_t) pos;
        if (ok) {
            d.pos = pos;
            d.tok.resize(cnt[0]), d.sig.resize(cnt[1]), d.h.resize(cnt[2]), d.kv_k.resize(cnt[3]), d.kv_v.resize(cnt[3]);
            d.draft.resize(cnt[4]);
            rd(d.tok.data(), d.tok.size() * 4), rd(d.sig.data(), d.sig.size() * 8);
            for (auto& v : d.h) {
                uint64_t n = 0;
                if (rd(&n, 8) && n < (1ull << 40)) v.resize(n), rd(v.data(), n * 4);
                else ok = false;
            }
            for (size_t l = 0; ok && l < d.kv_k.size(); ++l)
                for (auto* v : {&d.kv_k[l], &d.kv_v[l]}) {
                    uint64_t n = 0;
                    if (rd(&n, 8) && n < (1ull << 40)) v->resize(n), rd(v->data(), n);
                    else ok = false;
                }
            rd(d.draft.data(), d.draft.size());
            uint64_t sum = 0;
            ok = ok && rd(&sum, 8, false) && sum == h;
        }
        if (fd >= 0) close(fd);
        if (!ok) {
            err = "the file did not read back whole: deleted";
            std::lock_guard<std::mutex> g(mu_);
            drop_file(e.file);
            return false;
        }
        std::lock_guard<std::mutex> g(mu_);   // (used now: the last to go)
        for (auto& x : idx_)
            if (x.file == e.file) x.used = now_s();
        utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
        return true;
    }

  private:
    std::string dir_;
    size_t cap_ = 0, total_ = 0;
    uint64_t key_ = 0;
    std::vector<Entry> idx_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<uint64_t, const Data*>> q_;
    uint64_t last_id_ = 0, done_id_ = 0;
    bool stop_ = false;
    std::thread th_;

    static double now_s() {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }
    // a file's header and tokens (the index); false: not this engine's, or cut short
    bool read_head(const std::string& path, Entry& e) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        bool ok = true;
        auto rd = [&](void* p, size_t n) {
            ok = ok && ::read(fd, p, n) == (ssize_t) n;   // (small reads of a local file: whole or an error)
        };
        uint32_t hd[2] = {};
        uint64_t key = 0, cnt[6] = {};
        int32_t pos = 0;
        rd(hd, sizeof hd), rd(&key, 8), rd(&pos, 4), rd(cnt, sizeof cnt);
        ok = ok && hd[0] == kMagic && hd[1] == kVersion && key == key_ && pos > 0 && cnt[0] == (uint64_t) pos &&
             cnt[1] <= cnt[0];
        if (ok) {
            e.tok.resize(cnt[0]), e.sig.resize(cnt[1]);
            rd(e.tok.data(), e.tok.size() * 4), rd(e.sig.data(), e.sig.size() * 8);
        }
        struct stat st{};
        ok = ok && fstat(fd, &st) == 0 && (uint64_t) st.st_size == cnt[5];
        close(fd);
        if (!ok) return false;
        e.file = path.substr(path.rfind('/') + 1);
        e.pos = pos, e.bytes = (size_t) st.st_size;
        e.used = st.st_mtim.tv_sec + st.st_mtim.tv_nsec * 1e-9;
        return true;
    }
    void drop_file(const std::string& f) {   // (mu_ held)
        for (auto it = idx_.begin(); it != idx_.end(); ++it)
            if (it->file == f) {
                total_ -= it->bytes;
                idx_.erase(it);
                break;
            }
        unlink((dir_ + "/" + f).c_str());
    }
    void evict(const std::string keep) {   // (mu_ held, or before the thread starts) the least recently used past the cap
        while (total_ > cap_) {
            auto lru = idx_.end();
            for (auto it = idx_.begin(); it != idx_.end(); ++it)
                if (it->file != keep && (lru == idx_.end() || it->used < lru->used)) lru = it;
            if (lru == idx_.end()) return;
            const std::string f = lru->file;
            drop_file(f);
        }
    }
    void loop() {
        for (;;) {
            std::pair<uint64_t, const Data*> job;
            {
                std::unique_lock<std::mutex> g(mu_);
                cv_.wait(g, [&] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                job = q_.front();
            }
            write_one(*job.second);
            {
                std::lock_guard<std::mutex> g(mu_);
                q_.pop_front();
                done_id_ = job.first;
            }
            cv_.notify_all();
        }
    }
    void write_one(const Data& d) {
        const double t0 = now_s();
        uint64_t nh = hash_bytes(key_, d.tok.data(), d.tok.size() * 4);
        nh = hash_bytes(nh, d.sig.data(), d.sig.size() * 8);
        char name[40];
        std::snprintf(name, sizeof name, "%016llx.ik2s", (unsigned long long) nh);
        const std::string fin = dir_ + "/" + name, tmp = fin + ".tmp";
        const int fd = open(tmp.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd < 0) return;
        bool ok = true;
        uint64_t h = 0, size = 0;
        std::vector<uint8_t> buf;
        buf.reserve(1 << 24);
        auto flush = [&] {
            for (size_t o = 0; ok && o < buf.size();) {
                const ssize_t r = ::write(fd, buf.data() + o, buf.size() - o);
                if (r <= 0) ok = false;
                else o += (size_t) r;
            }
            buf.clear();
        };
        auto wr = [&](const void* p, size_t n, bool sum = true) {
            if (sum) h = hash_bytes(h, p, n);
            size += n;
            if (n >= (1 << 22)) {   // (a large array straight from its memory)
                flush();
                const uint8_t* b = (const uint8_t*) p;
                for (size_t o = 0; ok && o < n;) {
                    const ssize_t r = ::write(fd, b + o, std::min<size_t>(n - o, 1 << 26));
                    if (r <= 0) ok = false;
                    else o += (size_t) r;
                }
                return;
            }
            buf.insert(buf.end(), (const uint8_t*) p, (const uint8_t*) p + n);
            if (buf.size() >= (1 << 24)) flush();
        };
        // (the file's size goes in the header: computed first)
        uint64_t total = 8 + 8 + 4 + 6 * 8 + d.tok.size() * 4 + d.sig.size() * 8 + d.draft.size() + 8;
        for (const auto& v : d.h) total += 8 + v.size() * 4;
        for (size_t l = 0; l < d.kv_k.size(); ++l) total += 16 + d.kv_k[l].size() + d.kv_v[l].size();
        const uint32_t hd[2] = {kMagic, kVersion};
        const int32_t pos = d.pos;
        const uint64_t cnt[6] = {d.tok.size(), d.sig.size(), d.h.size(), d.kv_k.size(), d.draft.size(), total};
        wr(hd, sizeof hd), wr(&key_, 8), wr(&pos, 4), wr(cnt, sizeof cnt);
        wr(d.tok.data(), d.tok.size() * 4), wr(d.sig.data(), d.sig.size() * 8);
        for (const auto& v : d.h) {
            const uint64_t n = v.size();
            wr(&n, 8), wr(v.data(), n * 4);
        }
        for (size_t l = 0; l < d.kv_k.size(); ++l)
            for (const auto* v : {&d.kv_k[l], &d.kv_v[l]}) {
                const uint64_t n = v->size();
                wr(&n, 8), wr(v->data(), n);
            }
        wr(d.draft.data(), d.draft.size());
        wr(&h, 8, false);
        flush();
        ok = ok && size == total && fdatasync(fd) == 0;
        close(fd);
        if (!ok || rename(tmp.c_str(), fin.c_str()) != 0) {
            unlink(tmp.c_str());
            return;
        }
        Entry e;
        e.file = name, e.tok = d.tok, e.sig = d.sig, e.pos = d.pos, e.bytes = total, e.used = now_s();
        std::lock_guard<std::mutex> g(mu_);
        // (this session's files at earlier turns - prefixes of it - superseded; the same name: replaced)
        for (size_t i = 0; i < idx_.size();) {
            const Entry& x = idx_[i];
            bool prefix = x.file == e.file || x.pos <= e.pos;
            for (int k = 0; prefix && x.file != e.file && k < x.pos; ++k)
                prefix = x.tok[k] == e.tok[k] &&
                         (k < (int) x.sig.size() ? x.sig[k] : 0) == (k < (int) e.sig.size() ? e.sig[k] : 0);
            if (!prefix) {
                ++i;
                continue;
            }
            total_ -= x.bytes;
            if (x.file != e.file) unlink((dir_ + "/" + x.file).c_str());
            idx_.erase(idx_.begin() + (long) i);
        }
        idx_.push_back(std::move(e));
        total_ += total;
        evict(idx_.back().file);
        std::fprintf(stderr, "session cache disk tier: wrote %d tokens (%.0f MiB) in %.0f ms; %zu sessions, %.1f GiB\n",
                     d.pos, total / 1048576.0, (now_s() - t0) * 1e3, idx_.size(), total_ / 1073741824.0);
    }
};

}  // namespace ik2::sdisk
