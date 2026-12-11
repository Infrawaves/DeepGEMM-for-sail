#pragma once

#include <cstdint>

#if defined(__HGGC__)
#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>
#endif

namespace deep_gemm {

// Shared host/device parameter layout for the FC2 atomic-combine epilogue.
// FC2 reads compact activation rows while its route maps retain FC1's padded per-expert layout.
struct EpilogueFc2CombineParams {
    // DeepGemmUniversal / Fp4OverlapPrologue advance ptr_D by scheduler.curr_offset_c().
    // For this epilogue ptr_D points to padded_expert_offsets (one int32 entry per expert).
    const int32_t* ptr_D;
    const int32_t* sorted_token_ids;
    const int32_t* sorted_topk_ids;
    const float*   topk_weights;
    float*         accumulator;
    uint16_t*      out;
    uint32_t*      barrier_counters;
    int32_t        num_tokens;
    int32_t        topk;
    float          routed_scaling_factor;
};

#if defined(__HGGC__)

template <int SHAPE_N>
struct EpilogueFc2Combine {
    using ElementC = float;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;
    using StrideC = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideD = StrideC;
    using Arguments = EpilogueFc2CombineParams;
    using Params = Arguments;
    struct SharedStorage {};

    const Params& params;
    int expert_padded_start;

    CUTLASS_DEVICE EpilogueFc2Combine(const Params& params_, SharedStorage&)
        : params(params_), expert_padded_start(*params_.ptr_D) {}

    CUTLASS_DEVICE static void atomic_add_f32(float* address, float value) {
        asm volatile("ppu.red.global.add.f32 [%0], %1;" :: "l"(address), "f"(value) : "memory");
    }

    // Resolve an expert-local row to its destination token's FP32 accumulator row and top-k weight.
    CUTLASS_DEVICE float* resolve_token_accum(int expert_row, float& weight) const {
        const int padded_idx = expert_padded_start + expert_row;
        const int token_id = params.sorted_token_ids[padded_idx];
        const int topk_slot = params.sorted_topk_ids[padded_idx];
        if (static_cast<unsigned>(token_id) >= static_cast<unsigned>(params.num_tokens) ||
            static_cast<unsigned>(topk_slot) >= static_cast<unsigned>(params.topk)) {
            return nullptr;
        }
        weight = params.topk_weights[static_cast<int64_t>(token_id) * params.topk + topk_slot];
        return params.accumulator + static_cast<int64_t>(token_id) * SHAPE_N;
    }

    template <class ProblemShape, class TileShape, class BlockCoord, class Fragment, class TiledMma, class Residue>
    CUTLASS_DEVICE void operator()(const ProblemShape&, const TileShape& blk_shape,
                                   const BlockCoord& blk_coord, const Fragment& accumulators,
                                   const TiledMma& tiled_mma, const Residue& residue_mnk,
                                   int thread_idx, char*) const {
        using namespace cute;
        auto tCcC = tiled_mma.get_thread_slice(thread_idx).partition_C(
            make_identity_tensor(take<0, 2>(blk_shape)));
        CUTE_STATIC_ASSERT_V(size(accumulators) == size(tCcC));
        const int row_base = get<0>(blk_coord) * get<0>(blk_shape);
        const int col_base = get<1>(blk_coord) * get<1>(blk_shape);
        const int valid_rows = get<0>(residue_mnk);
#if __HGGC_ARCH__ == 150
        // Match the no-TSM fragment order: reuse the resolved route and weight across
        // every adjacent FP32 pair owned by this lane in a given expert row.
        CUTLASS_PRAGMA_UNROLL
        for (int wm = 0; wm < size<1>(tCcC); ++wm) {
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < size<0, 1>(tCcC); ++m) {
                const int local_row = get<0>(tCcC(make_coord(_0{}, m, _0{}), wm, _0{}));
                if (local_row >= valid_rows) continue;
                float weight = 0.0f;
                float* token_accum = resolve_token_accum(row_base + local_row, weight);
                if (!token_accum) continue;
                CUTLASS_PRAGMA_UNROLL
                for (int wn = 0; wn < size<2>(tCcC); ++wn) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int n = 0; n < size<0, 2>(tCcC); ++n) {
                        const int col = col_base + get<1>(tCcC(make_coord(_0{}, m, n), wm, wn));
                        const float* pair = raw_pointer_cast(accumulators(make_coord(_, m, n), wm, wn).data());
                        if (col < SHAPE_N) atomic_add_f32(token_accum + col, pair[0] * weight);
                        if (col + 1 < SHAPE_N) atomic_add_f32(token_accum + col + 1, pair[1] * weight);
                    }
                }
            }
        }
#else
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(tCcC); ++i) {
            const auto coord = tCcC(i);
            const int local_row = get<0>(coord);
            const int col = col_base + get<1>(coord);
            if (local_row >= valid_rows || col >= SHAPE_N) continue;
            float weight = 0.0f;
            float* token_accum = resolve_token_accum(row_base + local_row, weight);
            if (token_accum) atomic_add_f32(token_accum + col, accumulators(i) * weight);
        }
#endif
    }
};

#endif  // defined(__HGGC__)

} // namespace deep_gemm
