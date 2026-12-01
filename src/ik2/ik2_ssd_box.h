// src/ik2/ik2_ssd_box.h - maya-ik2's SSD tier: the mailboxes between the GPU's token path and the host's reader (plain
// structs, no CUDA: ik2_off.cu writes and polls them in mapped host memory, ik2_ssd.hpp's Server answers them).
//
// A visit whose misses include experts that are neither in the VRAM tier nor pinned in RAM (their table entry null:
// "on disk") posts them in SsdJob and waits for SsdDone, which gives each one's bytes in RAM (a slot of the read
// cache, pinned and mapped: the GPU fetches it from there as from the pinned tier).  SsdAhead carries the next
// visit's likely experts (the next layer's router on this visit's input) for the reader to start early.
#pragma once

#include <cstdint>

namespace ik2::ssd {

constexpr int kBoxMax = 16;     // experts a job (k::kOffMaxK)
constexpr int kAheadMax = 16;   // guesses an ahead note

struct SsdJob {
    uint32_t seq;
    int n;
    int layer;
    int pad;
    int e[kBoxMax];
};
struct SsdDone {
    uint32_t seq;
    uint32_t err;
    uint32_t pad[2];
    const uint8_t* src[kBoxMax];
};
struct SsdAhead {
    uint32_t seq;
    int layer;
    int n;
    int pad;
    int e[kAheadMax];
};
/// what the GPU side needs (device-visible addresses of the three boxes)
struct SsdBox {
    SsdJob* job = nullptr;
    SsdDone* done = nullptr;
    SsdAhead* ahead = nullptr;
};

}  // namespace ik2::ssd
