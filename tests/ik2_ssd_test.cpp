// tests/ik2_ssd_test.cpp - maya-ik2's SSD tier on the host (src/ik2/ik2_ssd.hpp; no GPU): the RAM tier's plan, the
// read cache over a file of fake experts (every expert read lands its bytes as the pinned tier lays them out - gate,
// up, down back to back - unbuffered and buffered, a fused gate_up and three parts, under eviction and with guesses)
// and the mailbox server answered by a thread standing in for the GPU.
#include "../src/ik2/ik2_ssd.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

using ik2::ssd::Store;

// A fake model file: L layers of E experts; per layer either a fused gate_up tensor and a down tensor, or gate, up,
// down tensors; odd sizes so that nothing is page-aligned.  expect(l, e) = the slot's bytes.
struct Fake {
    int L = 3, E = 20;
    size_t eb[3] = {5000, 5000, 7003};   // (gate, up, down an expert)
    std::string path;
    std::vector<uint8_t> file;
    std::vector<Store::Geo> geo;
    std::vector<int> fused;
    explicit Fake(const std::string& p) : path(p) {
        std::mt19937 rng(7);
        uint64_t off = 123;   // (a header's worth first)
        file.assign(off, 0xEE);
        geo.resize((size_t) L);
        for (int l = 0; l < L; ++l) {
            Store::Geo& g = geo[(size_t) l];
            g.n_exp = E;
            fused.push_back(l % 2 == 0);
            std::vector<std::pair<size_t, size_t>> parts;   // (bytes an expert, dst)
            if (fused.back()) parts = {{eb[0] + eb[1], 0}, {eb[2], eb[0] + eb[1]}};
            else parts = {{eb[0], 0}, {eb[1], eb[0]}, {eb[2], eb[0] + eb[1]}};
            for (size_t p = 0; p < parts.size(); ++p) {
                g.file[p] = 0;
                g.off[p] = off;
                g.stride[p] = parts[p].first;
                g.bytes[p] = parts[p].first;
                g.dst[p] = parts[p].second;
                for (size_t i = 0; i < (size_t) E * parts[p].first; ++i) file.push_back((uint8_t) rng());
                off += (uint64_t) E * parts[p].first + 77;   // (a gap between tensors)
                file.resize(off, 0xAB);
            }
        }
        FILE* f = std::fopen(path.c_str(), "wb");
        std::fwrite(file.data(), 1, file.size(), f);
        std::fclose(f);
    }
    std::vector<uint8_t> expect(int l, int e) const {
        const Store::Geo& g = geo[(size_t) l];
        std::vector<uint8_t> v(eb[0] + eb[1] + eb[2]);
        for (int p = 0; p < 3; ++p)
            if (g.bytes[p])
                std::memcpy(v.data() + g.dst[p], file.data() + g.off[p] + (size_t) e * g.stride[p], (size_t) g.bytes[p]);
        return v;
    }
    bool same(const Store& st, int s, int l, int e) const {
        const auto v = expect(l, e);
        return std::memcmp(st.ptr(s), v.data(), v.size()) == 0;
    }
};

void test_plan() {
    // 2 layers of 4 experts; layer 1's experts twice the bytes
    const std::vector<size_t> sb = {100, 200};
    const std::vector<double> val = {10, 0, 5, 1, 40, 8, 30, 0};
    std::vector<char> vram = {0, 0, 0, 0, 1, 0, 0, 0};   // (expert 4 - layer 1's 0 - in VRAM)
    std::vector<uint8_t> ram;
    // value a byte: 0.10 0 0.05 0.01 | (vram) 0.04 0.15 0 -> 6 (0.15), 0 (0.10), 2 (0.05), 5 (0.04), 3 (0.01) ...
    uint64_t used = ik2::ssd::plan_ram(val, vram, sb, 4, 350, ram);
    CHECK(ram[6] && ram[0] && !ram[4]);
    CHECK(used == 300);   // 6 (200) + 0 (100); 2 (100) would pass 350
    CHECK(!ram[2] && !ram[5]);
    used = ik2::ssd::plan_ram(val, vram, sb, 4, 450, ram);
    CHECK(ram[6] && ram[0] && ram[2] && used == 400);   // then 5 (200) does not fit, 3 (100) does not either
    // no profile: the lower layers first, whole budget
    used = ik2::ssd::plan_ram({}, vram, sb, 4, 450, ram);
    CHECK(ram[0] && ram[1] && ram[2] && ram[3] && !ram[5] && !ram[6] && !ram[7] && used == 400);
    CHECK(ik2::ssd::ram_budget(10, 20) == 0 && ik2::ssd::ram_budget(30, 20) == 10);
    CHECK(ik2::ssd::default_margin((uint64_t) 80 << 30) == (uint64_t) 10 << 30);
    CHECK(ik2::ssd::default_margin((uint64_t) 16 << 30) == (uint64_t) 8 << 30);
}

void test_store(const Fake& fk, bool direct) {
    Store st;
    Store::Cfg c;
    c.budget = 6 * 20480;   // (6 slots of 17003 bytes rounded to 20480)
    c.readers = 3;
    c.direct = direct;
    size_t reg = 0;
    c.on_alloc = [&](void*, size_t n) { return (reg = n) > 0; };
    std::string err;
    CHECK(st.init(c, fk.geo, {fk.path}, err));
    CHECK(st.slot_bytes() == 20480 && st.slots() == 6 && reg == st.bytes());
    // every expert of every layer, one at a time: the bytes the pinned tier would hold
    for (int l = 0; l < fk.L; ++l)
        for (int e = 0; e < fk.E; ++e) {
            const int s = st.request(l, e);
            CHECK(s >= 0);
            CHECK(st.wait(s));
            CHECK(fk.same(st, s, l, e));
            st.unpin(s);
        }
    CHECK(st.counts().failed.load() == 0);
    if (direct) CHECK(st.counts().direct_bytes.load() > 0);   // (tmpfs refuses O_DIRECT: then buffered, still right)
    // a hit: the last expert is still there
    const int64_t h0 = st.counts().hits.load();
    int s = st.request(fk.L - 1, fk.E - 1);
    CHECK(st.wait(s) && fk.same(st, s, fk.L - 1, fk.E - 1));
    CHECK(st.counts().hits.load() == h0 + 1);
    // pins: five more pinned with it - every slot pinned, the next ask finds none
    std::vector<int> held{s};
    for (int e = 0; e < 5; ++e) held.push_back(st.request(0, e));
    for (int x : held) CHECK(x >= 0);
    std::set<int> distinct(held.begin(), held.end());
    CHECK(distinct.size() == 6);
    CHECK(st.request(1, 7) == -1);
    CHECK(!st.guess(1, 7));
    for (int x : held) CHECK(st.wait(x));
    for (int e = 0; e < 5; ++e) CHECK(fk.same(st, held[(size_t) e + 1], 0, e));
    for (int x : held) st.unpin(x);
    // guesses: read behind, then asked for (counted as used), the bytes right
    CHECK(st.guess(2, 3));
    CHECK(!st.guess(2, 3));   // (on its way already)
    s = st.request(2, 3);
    CHECK(s >= 0 && st.wait(s) && fk.same(st, s, 2, 3));
    CHECK(st.counts().guess_used.load() == 1);
    st.unpin(s);
    // the least recently used goes first: ask 0..5 of layer 1, touch 1:0, then a new one evicts 1:1
    for (int e = 0; e < 6; ++e) {
        const int t = st.request(1, e);
        st.wait(t);
        st.unpin(t);
    }
    s = st.request(1, 0);
    st.wait(s);
    st.unpin(s);
    s = st.request(1, 10);
    st.wait(s);
    st.unpin(s);
    CHECK(st.has(1, 0) && !st.has(1, 1) && st.has(1, 2));
}

void test_guess_drop(const Fake& fk) {
    // one reader held up: the guesses queue behind a demand read and are dropped unread
    Store st;
    Store::Cfg c;
    c.budget = 8 * 20480;
    c.readers = 1;
    std::mutex m;
    std::condition_variable cv;
    bool go = false;
    c.before_read = [&](int, int, int) {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return go; });
    };
    std::string err;
    CHECK(st.init(c, fk.geo, {fk.path}, err));
    const int s = st.request(0, 0);
    for (int e = 1; e < 5; ++e) CHECK(st.guess(1, e));
    const size_t dropped = st.drop_guesses();
    CHECK(dropped == 4);
    {
        std::lock_guard<std::mutex> lk(m);
        go = true;
    }
    cv.notify_all();
    CHECK(st.wait(s) && fk.same(st, s, 0, 0));
    CHECK(!st.has(1, 1));
    st.unpin(s);
}

void test_server(const Fake& fk) {
    Store st;
    Store::Cfg c;
    c.budget = 10 * 20480;
    c.readers = 4;
    std::string err;
    CHECK(st.init(c, fk.geo, {fk.path}, err));
    ik2::ssd::SsdJob job{};
    ik2::ssd::SsdDone done{};
    ik2::ssd::SsdAhead ahead{};
    {
        ik2::ssd::Server sv(st, &job, &done, &ahead, [](int l, int e) { return (l + e) % 2 == 0; }, 0);
        // an ahead note: the disk ones of its experts guessed
        ahead.layer = 1, ahead.n = 4;
        for (int i = 0; i < 4; ++i) ahead.e[i] = 10 + i;   // (1+11, 1+13 on disk)
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t*) &ahead.seq = 1;
        for (uint32_t seq = 1; seq <= 5; ++seq) {   // (the GPU: a job, then its answer awaited)
            const int layer = (int) seq % fk.L;
            job.n = 4, job.layer = layer;
            for (int i = 0; i < 4; ++i) job.e[i] = (int) (seq * 3 + (uint32_t) i) % fk.E;
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile uint32_t*) &job.seq = seq;
            while (*(volatile uint32_t*) &done.seq != seq) std::this_thread::yield();
            std::atomic_thread_fence(std::memory_order_acquire);
            CHECK(done.err == 0);
            for (int i = 0; i < 4; ++i) {
                const auto v = fk.expect(layer, job.e[i]);
                CHECK(done.src[i] && std::memcmp(done.src[i], v.data(), v.size()) == 0);
            }
        }
        CHECK(sv.jobs() == 5 && sv.experts() == 20 && sv.aheads() == 1);
    }
    CHECK(st.counts().guesses.load() == 2);
}

}  // namespace

int main() {
    char dir[] = "/tmp/ik2_ssd_testXXXXXX";
    const char* base = getenv("IK2_SSD_TEST_DIR");   // (a directory on a real disk: O_DIRECT; /tmp may be tmpfs)
    std::string d = base ? std::string(base) : std::string(mkdtemp(dir));
    Fake fk(d + "/fake.gguf");
    test_plan();
    test_store(fk, true);
    test_store(fk, false);
    test_guess_drop(fk);
    test_server(fk);
    std::remove(fk.path.c_str());
    if (!base) rmdir(d.c_str());
    if (g_fail) {
        std::fprintf(stderr, "ik2_ssd_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ik2_ssd_test: ok\n");
    return 0;
}
