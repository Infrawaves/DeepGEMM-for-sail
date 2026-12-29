#pragma once

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdint>

namespace deep_gemm_bf16_common {

struct MemoryExecutionPolicy {
    int b_cache_policy = 1;
    bool nonpersistent = false;
};

// Resolve execution policies after tile selection. A single M tile does not
// reuse B across output tiles, so use the streaming policy regardless of B size.
inline MemoryExecutionPolicy get_memory_execution_policy(
    int m, int n, int block_m, int block_n, int scheduled_sms,
    int blocks_per_cu, int num_sms, int physical_sms) {
    const int64_t tiles_m = (int64_t(m) + block_m - 1) / block_m;
    const int64_t tiles_n = (int64_t(n) + block_n - 1) / block_n;
    const int64_t tiles = tiles_m * tiles_n;
    const int64_t capacity = int64_t(scheduled_sms) * blocks_per_cu;
    MemoryExecutionPolicy policy;
    if (tiles_m == 1)
        policy.b_cache_policy = 3;

    // One-tile CTAs may spread over the whole device. A restricted CU budget
    // is respected only when the total CTA count itself fits that budget.
    const bool fits_budget = num_sms >= physical_sms || tiles <= num_sms;
    // One-tile CTAs remove scheduler-loop overhead through the first wave.
    // Multiple-M problems keep persistent traversal beyond that wave;
    // single-M problems may extend to a second wave.
    policy.nonpersistent = tiles > 0 && capacity > 0 && fits_budget &&
                           (tiles <= capacity || (tiles_m == 1 && tiles <= 2 * capacity));
    return policy;
}

inline bool memory_policies_enabled() {
    const char* enabled = std::getenv("DG_BF16_MEMORY_TUNING");
    return !enabled || std::strcmp(enabled, "0") != 0;
}

struct DenseBf16Schedule {
    int tiles_m, tiles_n, num_tiles, blocks_per_cu, blocks_per_wave, waves;
    bool overlap_on;
    MemoryExecutionPolicy memory_policy;
};

inline DenseBf16Schedule dense_bf16_schedule(int m, int n, int k, int block_m, int block_n, int SMSIZE,
                                             int& num_sms_new, int num_sms, int physical_sms, bool use_memory_policies) {
    const bool limited = num_sms < physical_sms;
    // SMEM-based occupancy heuristic (PPU 890P / ppu1.5: 256 KB shared memory per CU)
    // NOTE: the CuteFree path sets smem_cute_free = SMSIZE, so SMSIZE is equivalent.
    constexpr int kSmemPerCU = 256 * 1024;
    int blocks_per_cu = kSmemPerCU / SMSIZE;
    if (blocks_per_cu < 1) blocks_per_cu = 1;
    if (limited) {
        // A grid with at most num_sms CTAs cannot occupy more than that
        // many CUs, regardless of where the hardware schedules them.
        blocks_per_cu = 1;
        num_sms_new = std::min(num_sms_new, num_sms);
    }

    // Step 2: compute waves and decide overlap. Overlap-prologue gating
    // (acblas parity): wave = ceil(tiles / (num_sms * blocks_per_cu)); enable
    // next-tile prologue overlap only when wave > 3 AND k <= 2048, since the
    // overlap carries overhead. K-sweep A/B (M=2048, N=4096..40960): benefit
    // is +3.8% at K=1024 and +2.8% at K=2048, but drops to ~1% at K=4096 and
    // to noise level (<=0.2%) at K>=8192 -- the larger mainloop amortizes
    // the hidden prologue. acblas uses the same K<=2048 cutoff.
    const int tiles_m = (m + block_m - 1) / block_m;
    const int tiles_n = (n + block_n - 1) / block_n;
    const int num_tiles = tiles_m * tiles_n;
    const int blocks_per_wave = num_sms_new * blocks_per_cu;
    const int waves = blocks_per_wave > 0 ? (num_tiles + blocks_per_wave - 1) / blocks_per_wave : 0;
    bool overlap_on = (waves > 3) && (k <= 2048);
    MemoryExecutionPolicy memory_policy;
    if (use_memory_policies) {
        memory_policy = get_memory_execution_policy(m, n, block_m, block_n,
            num_sms_new, blocks_per_cu, num_sms, physical_sms);
    }

    return {tiles_m, tiles_n, num_tiles, blocks_per_cu, blocks_per_wave, waves, overlap_on, memory_policy};
}

} // namespace deep_gemm_bf16_common
