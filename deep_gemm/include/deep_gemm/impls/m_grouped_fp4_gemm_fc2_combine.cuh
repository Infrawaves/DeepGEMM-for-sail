#pragma once

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/epilogue/fp4_epilogue_fc2_combine.cuh>
#include <deep_gemm/impls/fused_moe_fp4_gemm.cuh>
#include <deep_gemm/tix/cvt.cuh>

namespace deep_gemm {

// Release every writer warp before CTA arrival, then join via comm::grid_sync
__device__ __forceinline__ void fc2_combine_grid_sync(uint32_t* barrier_counter) {
    __syncwarp();
    if ((threadIdx.x & 31u) == 0)
        __ppu_threadfence_system_uncache();
    comm::grid_sync(barrier_counter, gridDim.x, blockIdx.x, threadIdx.x);
}

// Reuses the standard MGroupedNoPad tile traversal; ptr_D points to padded_expert_offsets,
// so curr_offset_c() advances by expert index (one int32 entry per expert).
template <class BaseScheduler>
struct Fc2CombineScheduler : BaseScheduler {
    CUTLASS_DEVICE explicit Fc2CombineScheduler(const typename BaseScheduler::Params& params)
        : BaseScheduler(params) {}
    CUTLASS_DEVICE uint32_t curr_offset_c() const { return this->curr_group_idx; }
};

template <int SHAPE_N, int SHAPE_K, int NUM_GROUPS,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int kNumStages,
          int N_EXPAND, bool kOverlapPrologue>
struct MGroupedFp4Fc2CombineKernel {
    using DefaultMainloop = typename MockCollectiveMmaScaleFp4<
        BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, kNumStages>::CollectiveMainloop;
    // Rebind only the dispatch policy. Tile, operands and copies match the production
    // FP4 JIT Default and OverlapPrologue variants.
    using DispatchPolicy = cute::conditional_t<
        kOverlapPrologue,
        cutlass::gemm::MainloopWithScalePPU0015AiuOverlapPrologue<kNumStages>,
        typename DefaultMainloop::DispatchPolicy>;
    using CollectiveMainloop = cutlass::gemm::collective::CollectiveMmaScaleFp4<
        DispatchPolicy, typename DefaultMainloop::TileShape,
        typename DefaultMainloop::ElementA, typename DefaultMainloop::StrideA,
        typename DefaultMainloop::ElementB, typename DefaultMainloop::StrideB,
        typename DefaultMainloop::TiledMma,
        typename DefaultMainloop::GmemTiledCopyA, typename DefaultMainloop::SmemLayoutAtomA,
        typename DefaultMainloop::SmemCopyAtomA, typename DefaultMainloop::TransformA,
        typename DefaultMainloop::GmemTiledCopyB, typename DefaultMainloop::SmemLayoutAtomB,
        typename DefaultMainloop::SmemCopyAtomB, typename DefaultMainloop::TransformB,
        typename DefaultMainloop::ElementSFA, typename DefaultMainloop::StrideSFA,
        typename DefaultMainloop::GmemTiledCopySFA, typename DefaultMainloop::SmemLayoutAtomSFA,
        typename DefaultMainloop::ElementSFB, typename DefaultMainloop::StrideSFB,
        typename DefaultMainloop::GmemTiledCopySFB, typename DefaultMainloop::SmemLayoutAtomSFB>;
    static_assert(kOverlapPrologue || cute::is_same_v<CollectiveMainloop, DefaultMainloop>);

    using CollectiveEpilogue = EpilogueFc2Combine<SHAPE_N>;
    using BaseScheduler = DeepGemmScheduler<
        GemmType::MGroupedNoPad, SHAPE_N, SHAPE_K,
        BLOCK_M, BLOCK_N * N_EXPAND, NUM_GROUPS,
        (SHAPE_N + BLOCK_N * N_EXPAND - 1) / (BLOCK_N * N_EXPAND), 2, EpilogueType::Default>;
    using TileScheduler = Fc2CombineScheduler<BaseScheduler>;
    using GemmKernel = typename Fp4GemmKernelSelector<
        cute::Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, TileScheduler,
        false, N_EXPAND, false, EpilogueType::Default>::type;
};

// Cooperative 3-phase FC2 combine kernel:
//   1. Zero FP32 accumulator -> grid barrier 0
//   2. Run production MGroupedNoPad FP4 GEMM with weighted atomic FP32 combine epilogue -> grid barrier 1
//   3. Apply routed_scaling_factor and cast FP32 accumulator to BF16 output
template <class GemmKernel>
CUTLASS_DEVICE void m_grouped_fp4_gemm_fc2_combine_kernel_impl(
    const typename GemmKernel::Params& params, char* smem) {
    using TileScheduler = typename GemmKernel::TileScheduler;
    const auto& epilogue = params.epilogue;
    const int64_t num_elements = static_cast<int64_t>(epilogue.num_tokens) * TileScheduler::SHAPE_N;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    // Phase 1: zero FP32 accumulator
    for (int64_t i = tid; i < num_elements; i += stride)
        epilogue.accumulator[i] = 0.0f;
    fc2_combine_grid_sync(epilogue.barrier_counters);

    // Phase 2: grouped FP4 GEMM + atomic weighted accumulation into FP32 accumulator
    GemmKernel op;
    op(params, smem);

    // Phase 3: scale and downcast FP32 accumulator to BF16 output
    fc2_combine_grid_sync(epilogue.barrier_counters + 1);
    for (int64_t i = tid; i < num_elements; i += stride) {
        const float value = epilogue.accumulator[i] * epilogue.routed_scaling_factor;
        epilogue.out[i] = static_cast<uint16_t>(tix::cvt_rte_bf16x2_f32(value, value));
    }
}

} // namespace deep_gemm
