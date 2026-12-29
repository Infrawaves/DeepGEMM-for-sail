#pragma once

#include <cstdint>
#include <deep_gemm/gemm_comm/all_gather.cuh>
#include <deep_gemm/gemm_comm/reduce_scatter.cuh>

#if defined(__HGGC__)
#include <cutlass/arch/arch.h>
#include <cutlass/arch/memory_ppu.h>
#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cute/arch/mma_ppu0015.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>
#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>
#include <deep_gemm/impls/bf16_buffered_output.cuh>
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ != 150
#include <deep_gemm/impls/ppu0010_bf16_gemm_cutlass3.cuh>
#endif
#endif

#if defined(__HGGC__)
namespace deep_gemm::mainloop {
struct Bf16GemmCommBlockSync {
    static __device__ __forceinline__ void sync() { __syncthreads(); }
};

// =============================================================================
// Mainloop: the collective K-pipeline of the cute-free GEMM kernel.
//
// This is the "collective mainloop" layer in the cutlass3-style stacking,
// symmetric to epilogue::Epilogue. It owns the whole K-dimension
// pipeline and is agnostic to the concrete copy / mma atoms (injected as
// template parameters). The kernel layer (cute_free/kernel/gemm.cuh) only
// orchestrates: scheduler -> Mainloop::run() -> Epilogue::store().
//
// Pipeline (S2R-first double-buffered, G2S interleaved in k_step):
//   - prologue fills STAGES-1 tiles via G2S
//   - 2-level register double buffer indexed by k_step & 1
//   - S2R-first ordering: load next fragment before MMA compute
//   - cross-tile prefetch: at the last k_step, S2R from the next stage's k=0
//   - G2S for the next tile is issued at k_step == kKStepsPerWarp-2
//
// Template parameters:
//   Element     : matrix element type (e.g. cutlass::bfloat16_t)
//   G2SAtomA/B  : global->shared copy atoms for A / B
//   S2RAtomA/B  : shared->register copy atoms for A / B
//   MmaAtom     : warp-level MMA atom (exposes kMmaM/kMmaN/kMmaK/kAccumPerThread)
//   BLOCK_M/N/K : CTA tile shape
//   WARP_M/N    : warp tile shape
//   STAGES      : number of pipeline stages (>= 2)
// =============================================================================

struct Bf16GemmCommNoReadiness {
  static constexpr bool kEnabled = false;
  static __device__ __forceinline__ void before_load(int) {}
};

template <typename Element,
          typename G2SAtomA, typename G2SAtomB,
          typename S2RAtomA, typename S2RAtomB,
          typename MmaAtom,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt, bool OverlapPrologue,
          typename Barrier=Bf16GemmCommBlockSync,bool DedicatedAiuProducer=false, int PrefetchedBStages=0,
          typename Readiness=Bf16GemmCommNoReadiness, bool DrainInput=false>
struct Bf16GemmCommMainloop : public Mainloop<Element, G2SAtomA, G2SAtomB, S2RAtomA, S2RAtomB, MmaAtom,
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue> {
  using Base = Mainloop<Element, G2SAtomA, G2SAtomB, S2RAtomA, S2RAtomB, MmaAtom,
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue>;
  using WarpCoord = typename Base::WarpCoord;
  using Base::kMmaM;
  using Base::kMmaN;
  using Base::kAccumPerThread;
  using Base::kMmasPerWarpM;
  using Base::kMmasPerWarpN;
  using Base::kKStepsPerWarp;
  using Base::kKPairs;
  using Base::kUseKPairUnroll;

  // A/B-side parameters only (decoupled from the kernel's full Params).
  struct Params {
    Element const* ptr_A;
    Element const* ptr_B;
    int M, N, K;
    int lda, ldb;
    Readiness readiness{};
  };

  static __device__ __forceinline__ void join_input_stage() {
#if __HGGC_ARCH__ == 150
    if constexpr (DrainInput) {
      __ppu_wait_vldcnt(0);
      __ppu_wait_sldcnt(0);
      __ppu_wait_tsmcnt(0);
      __ppu_barrier_sync_nocnt(0, 1);
    } else
#endif
      Barrier::sync();
  }

  /// G2S issue point, shared by both unroll shapes. Placed after the MMA of step
  /// kKStepsPerWarp-2 and before the cross-tile prefetch of step kKStepsPerWarp-1,
  /// with the wait schedule kept isomorphic to cutlass3 (see do_k_pair).
  static __device__ __forceinline__ void issue_g2s_and_wait(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next) {
    if constexpr (DenseS2Opt) {
      if constexpr (STAGES > 2) {
        cutlass::arch::cp_async_wait<STAGES - 2>();
        join_input_stage();
      } else {
        join_input_stage();
      }
    } else {
      cutlass::arch::cp_async_wait<STAGES - 2>();
      join_input_stage();
    }
    if (issue_g2s) {
      if (warp_id == 0) {
        issue_copies(g2s_smem_a, g2s_smem_b, params, m_offset, n_offset, k_offset_next, true);
      }
    }
    // Fence stays UNCONDITIONAL: it creates an empty async group in the drain phase so
    // the pending count keeps decaying in FIFO order and wait<STAGES-2> still pops the
    // oldest real group, exactly as cutlass3 does.
    cutlass::arch::cp_async_fence();
    if constexpr (DenseS2Opt && STAGES == 2) {
      // Point of use: the caller's next cross-tile prefetch reads next_stage, so
      // next_stage's G2S must have landed. wait<1> drains the older group while
      // leaving the group just issued -- which targets the stage we have stopped
      // reading -- in flight. That surviving group is the DMA/MMA overlap a
      // wait<0> drain throws away.
      cutlass::arch::cp_async_wait<1>();
      join_input_stage();
    }
  }

  /// Execute one k_pair = 2 consecutive k_steps: (2*KPair) and (2*KPair+1).
  /// This matches cutlass3's "K_ATOM_PER_COPY=2" inner loop that does 2 MMA atoms
  /// per S2R register-pipe slot, halving the recursion depth from 8 to 4.
  ///
  /// Pipeline layout per pair:
  ///   S2R prefetch step 2*KPair+1 into buf_next (for the SECOND step of this pair)
  ///   MMA step 2*KPair (consumes buf_curr)
  ///   S2R prefetch step 2*KPair+2 into buf_curr (for the FIRST step of next pair)
  ///     ↑ at the last pair this becomes the cross-tile prefetch
  ///   MMA step 2*KPair+1 (consumes buf_next)
  ///   [G2S at KPair == kKPairs-1: wait + sync + issue + fence]
  template <int KPair>
  static __device__ __forceinline__ void do_k_pair(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_buf0)[kMmasPerWarpM][4],
      uint32_t (&b_buf0)[kMmasPerWarpN][4],
      uint32_t (&a_buf1)[kMmasPerWarpM][4],
      uint32_t (&b_buf1)[kMmasPerWarpN][4]) {
    static constexpr int S0 = 2 * KPair;      // first step of this pair
    static constexpr int S1 = 2 * KPair + 1;  // second step of this pair

    // --- Step S0: prefetch S1's data into buf1, then MMA with buf0 ---
    Base::template load_next_fragments<S0>(smem, next_stage, warp_coord_a, warp_coord_b,
                            tsm_add_base_a, tsm_add_base_b, a_buf1, b_buf1);
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      #pragma unroll
      for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
        MmaAtom::mma(accum[mma_m][mma_n], a_buf0[mma_m], b_buf0[mma_n], accum[mma_m][mma_n]);
      }
    }
    if constexpr (KPair == kKPairs - 1) {
      issue_g2s_and_wait(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next);
    }

    // --- Step S1: prefetch (S1+1)'s data into buf0, then MMA with buf1 ---
    // At S1 == kKStepsPerWarp-1 this becomes the cross-tile prefetch (next stage step 0).
    Base::template load_next_fragments<S1>(smem, next_stage, warp_coord_a, warp_coord_b,
                            tsm_add_base_a, tsm_add_base_b, a_buf0, b_buf0);
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      #pragma unroll
      for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
        MmaAtom::mma(accum[mma_m][mma_n], a_buf1[mma_m], b_buf1[mma_n], accum[mma_m][mma_n]);
      }
    }
  }

  template <int KPair>
  static __device__ __forceinline__ void run_k_pairs(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_buf0)[kMmasPerWarpM][4],
      uint32_t (&b_buf0)[kMmasPerWarpN][4],
      uint32_t (&a_buf1)[kMmasPerWarpM][4],
      uint32_t (&b_buf1)[kMmasPerWarpN][4]) {
    if constexpr (KPair < kKPairs) {
      do_k_pair<KPair>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                       params, m_offset, n_offset, k_offset_next,
                       smem, next_stage, warp_coord_a, warp_coord_b,
                       tsm_add_base_a, tsm_add_base_b, accum,
                       a_buf0, b_buf0, a_buf1, b_buf1);
      run_k_pairs<KPair + 1>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                             params, m_offset, n_offset, k_offset_next,
                             smem, next_stage, warp_coord_a, warp_coord_b,
                             tsm_add_base_a, tsm_add_base_b, accum,
                             a_buf0, b_buf0, a_buf1, b_buf1);
    }
  }

  template <int KStep>
  static __device__ __forceinline__ void do_k_step(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_curr)[kMmasPerWarpM][4],
      uint32_t (&b_curr)[kMmasPerWarpN][4],
      uint32_t (&a_next)[kMmasPerWarpM][4],
      uint32_t (&b_next)[kMmasPerWarpN][4]) {
    Base::template load_next_fragments<KStep>(smem, next_stage, warp_coord_a, warp_coord_b,
                               tsm_add_base_a, tsm_add_base_b, a_next, b_next);
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      #pragma unroll
      for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
        MmaAtom::mma(accum[mma_m][mma_n], a_curr[mma_m], b_curr[mma_n], accum[mma_m][mma_n]);
      }
    }

    if constexpr (KStep == kKStepsPerWarp - 2) {
      issue_g2s_and_wait(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next);
    }
  }

  template <int KStep>
  static __device__ __forceinline__ void run_k_steps(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_buf0)[kMmasPerWarpM][4],
      uint32_t (&b_buf0)[kMmasPerWarpN][4],
      uint32_t (&a_buf1)[kMmasPerWarpM][4],
      uint32_t (&b_buf1)[kMmasPerWarpN][4]) {
    if constexpr (KStep < kKStepsPerWarp) {
      // Even steps consume buf0 and prefetch into buf1; odd steps do the reverse.
      if constexpr ((KStep & 1) == 0) {
        do_k_step<KStep>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next,
                         smem, next_stage, warp_coord_a, warp_coord_b,
                         tsm_add_base_a, tsm_add_base_b, accum,
                         a_buf0, b_buf0, a_buf1, b_buf1);
      } else {
        do_k_step<KStep>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next,
                         smem, next_stage, warp_coord_a, warp_coord_b,
                         tsm_add_base_a, tsm_add_base_b, accum,
                         a_buf1, b_buf1, a_buf0, b_buf0);
      }
      run_k_steps<KStep + 1>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                             params, m_offset, n_offset, k_offset_next,
                             smem, next_stage, warp_coord_a, warp_coord_b,
                             tsm_add_base_a, tsm_add_base_b, accum,
                             a_buf0, b_buf0, a_buf1, b_buf1);
    }
  }

  /// S2R-first double-buffered mma_tile, expressed with compile-time KStep
  /// selection and two independent register fragments. This avoids the first
  /// dimension `buf[2]` runtime-looking array access and gives the compiler a
  /// CuTe-like def-use shape while preserving the existing wait/G2S pipeline.
  ///
  /// IssueG2S: whether this tile still has a next tile to fetch. Runtime bool -- see
  /// the note in run() for why peeling it into a compile-time constant was rejected.
  static __device__ __forceinline__ void mma_tile(
      int stage, int warp_row, int warp_col, int warp_k,
      char* smem,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      // G2S pipeline parameters
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      bool skip_preload,
      int next_stage,
      // Single unified register buffer: [2][mma_dim][4] instead of separate buf0/buf1.
      // This lets the compiler see both ping-pong slots as offsets into the same object,
      // enabling register reuse without the s.mov shuffling it inserts for independent arrays.
      uint32_t (&a_reg)[2][kMmasPerWarpM][4],
      uint32_t (&b_reg)[2][kMmasPerWarpN][4]) {

    const WarpCoord warp_coord_a{warp_row * WARP_M, warp_k * WARP_K};
    const WarpCoord warp_coord_b{warp_col * WARP_N, warp_k * WARP_K};
    arch::TsmBase tsm_add_base_a[kMmasPerWarpM], tsm_add_base_b[kMmasPerWarpN];
    Base::template fragment_bases<S2RAtomA, kMmaM>(Base::a_slot(smem, stage), warp_coord_a, tsm_add_base_a);
    Base::template fragment_bases<S2RAtomB, kMmaN>(Base::b_slot(smem, stage), warp_coord_b, tsm_add_base_b);

    if (!skip_preload) {
      Base::template issue_s2r_pair<0>(tsm_add_base_a, tsm_add_base_b, a_reg[0], b_reg[0]);
    }

    if constexpr (kUseKPairUnroll) {
      run_k_pairs<0>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                     params, m_offset, n_offset, k_offset_next,
                     smem, next_stage, warp_coord_a, warp_coord_b,
                     tsm_add_base_a, tsm_add_base_b, accum,
                     a_reg[0], b_reg[0], a_reg[1], b_reg[1]);
    } else {
      run_k_steps<0>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                     params, m_offset, n_offset, k_offset_next,
                     smem, next_stage, warp_coord_a, warp_coord_b,
                     tsm_add_base_a, tsm_add_base_b, accum,
                     a_reg[0], b_reg[0], a_reg[1], b_reg[1]);
    }
  }

  struct NoProgress {
    __device__ __forceinline__ void progress() const {}
  };

  /// Run the whole K-pipeline for one output tile: prologue + mainloop.
  template <class Progress = NoProgress>
  static __device__ __forceinline__ void run(
      Params const& params,
      char* smem,
      int warp_id, int warp_row, int warp_col, int warp_k,
      int m_offset, int n_offset,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      Progress const& progress = Progress{}) {

    int total_k_tiles = math::ceil_div(params.K, BLOCK_K);

    // Smem base pointers
    Element* smem_a = reinterpret_cast<Element*>(smem);
    Element* smem_b = smem_a + STAGES * BLOCK_M * BLOCK_K;

    // Prologue: fill STAGES tiles (overlap variant starts from stage 1).
    int k_tile_to_load = OverlapPrologue ? 1 : 0;
    int s_start = OverlapPrologue ? 1 : 0;
    #pragma unroll
    for (int s = s_start; s < STAGES && k_tile_to_load < total_k_tiles; ++s) {
      if (warp_id == 0) {
        issue_copies(smem_a + s * BLOCK_M * BLOCK_K, smem_b + s * BLOCK_N * BLOCK_K,
                     params, m_offset, n_offset, k_tile_to_load * BLOCK_K, s >= PrefetchedBStages);
      }
      cutlass::arch::cp_async_fence();
      ++k_tile_to_load;
    }
    if (k_tile_to_load >= STAGES) {
      cutlass::arch::cp_async_wait<STAGES - 1>();
    } else {
      cutlass::arch::cp_async_wait<0>();
    }
    Barrier::sync();

    int read_stage = 0;

    uint32_t a_reg[2][kMmasPerWarpM][4];
    uint32_t b_reg[2][kMmasPerWarpN][4];

    for (int k_iter = 0; k_iter < total_k_tiles; ++k_iter) {
      bool issue_g2s = (k_tile_to_load < total_k_tiles);
      int next_read_stage = (read_stage + 1 >= STAGES) ? 0 : read_stage + 1;

      if constexpr (DedicatedAiuProducer) {
        if (warp_id==0) {
          // Same stage wait/barrier as every math warp, without S2R/MMA.
          issue_g2s_and_wait(warp_id,issue_g2s,
              smem_a+read_stage*BLOCK_M*BLOCK_K,
              smem_b+read_stage*BLOCK_N*BLOCK_K,
              params,m_offset,n_offset,k_tile_to_load*BLOCK_K);
        } else {
      mma_tile(read_stage, warp_row, warp_col, warp_k, smem, accum,
               warp_id, issue_g2s,
               smem_a + read_stage * BLOCK_M * BLOCK_K,
               smem_b + read_stage * BLOCK_N * BLOCK_K,
               params, m_offset, n_offset, k_tile_to_load * BLOCK_K,
               /*skip_preload=*/ (k_iter > 0),
               /*next_stage=*/ next_read_stage,
               a_reg, b_reg);
        }
      } else {
      mma_tile(read_stage, warp_row, warp_col, warp_k, smem, accum,
               warp_id, issue_g2s,
               smem_a + read_stage * BLOCK_M * BLOCK_K,
               smem_b + read_stage * BLOCK_N * BLOCK_K,
               params, m_offset, n_offset, k_tile_to_load * BLOCK_K,
               /*skip_preload=*/ (k_iter > 0),
               /*next_stage=*/ next_read_stage,
               a_reg, b_reg);
      }
      progress.progress();

      if (issue_g2s) ++k_tile_to_load;
      if (++read_stage >= STAGES) read_stage = 0;
    }

    cutlass::arch::cp_async_wait<0>();
    Barrier::sync();
  }

  static __device__ __forceinline__ void issue_weight(
      Element* dst, Params const& p, int n, int k) {
    if constexpr (S2RAtomB::kTrans)
      G2SAtomB::load(dst, p.ptr_B, p.K, p.ldb, k, n);
    else
      G2SAtomB::load(dst, p.ptr_B, p.N, p.ldb, n, k);
  }

  static __device__ __forceinline__ void issue_weight_prologue(
      char* smem, int warp_id, Params const& params, int n_offset) {
    static_assert(PrefetchedBStages <= STAGES);
    if constexpr (PrefetchedBStages > 0) {
      Element* smem_b = reinterpret_cast<Element*>(smem) + STAGES * BLOCK_M * BLOCK_K;
      if (warp_id == 0) {
        #pragma unroll
        for (int stage = 0; stage < PrefetchedBStages; ++stage) {
          if (stage * BLOCK_K < params.K)
            issue_weight(smem_b + stage * BLOCK_N * BLOCK_K, params, n_offset, stage * BLOCK_K);
        }
      }
      cutlass::arch::cp_async_fence();
    }
  }

  static __device__ __forceinline__ void issue_copies(
      Element* a, Element* b, Params const& params, int m, int n, int k, bool load_b) {
    // B is independent of arriving A. Issue it before a readiness wait in
    // every K stage, rather than only in the initial weight prologue.
    if constexpr (Readiness::kEnabled)
      if (load_b) issue_weight(b, params, n, k);
    params.readiness.before_load(k);
    G2SAtomA::load(a, params.ptr_A, params.M, params.lda, m, k);
    if constexpr (!Readiness::kEnabled)
      if (load_b) issue_weight(b, params, n, k);
  }

  /// Issue stage-0 G2S for a single tile. Called by the kernel's overlap loop.
  /// Only warp 0 issues; all warps observe the fence.
  static __device__ __forceinline__ void issue_prologue_stage0(
      char* smem, int warp_id, Params const& params,
      int m_offset, int n_offset) {
    Element* smem_a = reinterpret_cast<Element*>(smem);
    Element* smem_b = smem_a + STAGES * BLOCK_M * BLOCK_K;
    if (warp_id == 0) {
      issue_copies(smem_a, smem_b, params, m_offset, n_offset, 0, PrefetchedBStages == 0);
    }
    cutlass::arch::cp_async_fence();
  }
};

} // namespace deep_gemm::mainloop
#endif

namespace deep_gemm::gemm_comm {
// Shared host/device launch payload; dimensions and contiguous strides are
// already part of the fused runtime's compile key and generated definitions.
struct Bf16GemmRSParams {
    const void *ptr_A;
    const void *ptr_B;
    void *ptr_D;
    void *workspace;
};

struct AgGemmParams {
    const void *input;
    const void *weight;
    void *output;
    const int64_t *state;
    int rank;
    uint32_t rank_order = 0;
};

struct Bf16AgWaveLayout {
    int prefix_bn, prefix_n, tail_bn, pair_bn, sibling_bn, owner_bn;
    bool enabled, paired, split_owner;

    constexpr Bf16AgWaveLayout(int m, int n, int k, int world, int sms, int bm, int bn,
                             int bk, int wm, int wn, int wk, int stages, bool vector_store)
        : prefix_bn(0), prefix_n(0), tail_bn(0), pair_bn(0), sibling_bn(0), owner_bn(0),
          enabled(false), paired(false), split_owner(false) {
        int low = 32;
        while (2 * low <= (n + sms - 1) / sms) low *= 2;
        const int high_tiles = n > sms * low ? (n - sms * low + low - 1) / low : 0;
        const int low_tiles = sms - high_tiles;
        prefix_bn = high_tiles > low_tiles ? 2 * low : low;
        prefix_n = (high_tiles > low_tiles ? high_tiles : low_tiles) * prefix_bn;
        tail_bn = high_tiles > low_tiles ? low : 2 * low;
        const int pairs = world / 2 - 1, target = sms;
        const int slots = pairs > 0 && target / pairs > 0 ? target / pairs : 1;
        pair_bn = ((n + slots - 1) / slots + 63) / 64 * 64;
        const int pair_tiles = pairs * ((n + pair_bn - 1) / pair_bn);
        const int sibling_slots = target > pair_tiles ? target - pair_tiles : 1;
        sibling_bn = ((n + sibling_slots - 1) / sibling_slots + 63) / 64 * 64;
        const int rows = m / world;
        paired = !vector_store && world >= 4 && rows >= 128 && rows % 64 == 0 && bm == 2 * rows &&
            wm == bm / 4 && bk == wk && (bm / wm) * (bn / wn) == 16 && k / bk >= 4 * stages &&
            n >= sms * 32 && n <= sms * 128 && pair_tiles < target && pair_bn <= bn &&
            rows + sibling_bn <= bm + bn && prefix_n <= n && low <= 128;
        // A complete owner can run narrower local columns while CEs move the
        // other owners. Keep the same warp count and the remote input box.
        const int columns = ((n + sms - 1) / sms + 63) / 64 * 64;
        owner_bn = columns;
        const int remote_columns = (n + bn - 1) / bn;
        const int owner_tasks = (n + owner_bn - 1) / owner_bn + (world - 1) * remote_columns;
        split_owner = !vector_store && world >= 4 && rows == bm && bm / wm == 4 && bn / wn == 4 &&
            bk == wk && k / bk >= 4 * stages && n >= sms * 32 && n <= sms * 256 &&
            owner_bn < bn && owner_bn % 64 == 0 &&
            (owner_tasks + sms - 1) / sms <= (world * remote_columns + sms - 1) / sms;
        enabled = paired || split_owner;
    }
};

inline constexpr int kTinyBf16K = 16;
inline constexpr int kTinyBf16Warps = 16;
// One 128-byte line between producer flags and reader grants.
inline constexpr int kTinyBf16Counters = 32;

constexpr int tiny_bf16_rows(int rows) {
    return rows <= 8 ? 8 : 16;
}

constexpr int tiny_bf16_parts(int rows) {
    return rows > 8 ? 2 : 1;
}

constexpr bool tiny_bf16_counters_fit(int m, int n) {
    return tiny_bf16_parts(m) == 1 || n <= kTinyBf16Counters * tiny_bf16_rows(m);
}

constexpr int tiny_bf16_shared_k(int m, int k) {
    return k / tiny_bf16_parts(m) + (m <= 8 ? 8 : 0);
}

constexpr int tiny_bf16_shared_bytes(int m, int k) {
    const int rows = tiny_bf16_rows(m);
    return 128 + 4 * tiny_bf16_shared_k(m, k) * rows + rows * rows * kTinyBf16Warps * 4;
}

struct ResidentBf16Params {
    AgGemmParams gemm;
    float *partials;
};

constexpr int resident_bf16_warp_k(int output_warps, int bk, int warp_m, int warp_n) {
    // Small accumulators need more independent warps. Prefer one or two
    // warp groups, accounting for each extra partial that K reduction writes.
    const int target = warp_m * warp_n <= 2 * 16 * 16 ? 16 : 8;
    const int minimum_k = output_warps <= 4 ? 64 : 128;
    int best_parts = 1;
    int best_score = output_warps > target ? output_warps - target : target - output_warps;
    for (int parts = 2; bk / parts >= minimum_k && output_warps * parts <= 32; parts *= 2) {
        const int warps = output_warps * parts;
        const int score = (warps > target ? warps - target : target - warps) + parts - 1;
        if (score < best_score || (score == best_score && output_warps * best_parts < 8 && warps >= 8)) {
            best_parts = parts;
            best_score = score;
        }
    }
    return bk / best_parts;
}

#if defined(__HGGC__)
template <class Native, class BlockSync = GemmCommBlockSync> struct GemmCommWarpKReduce : Native::WarpKReduce {
    using Base = typename Native::WarpKReduce;
    using Base::kAccumTotal;
    using Base::kRegionFloats;
    static constexpr int kWarpsK = Native::kWarpsK;
    static constexpr int kMmasPerWarpM = Native::kMmasPerWarpM;
    static constexpr int kMmasPerWarpN = Native::kMmasPerWarpN;
    static constexpr int kAccumPerThread = Native::kAccumPerThread;
    template <bool FinalJoin = true>
    static __device__ __forceinline__ void run(float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
                                               float *smem, int warp_mn, int warp_k, int lane) {
        if constexpr (kWarpsK <= 1) {
            return;
        } else {
            if (warp_k > 0) {
                float *dst = smem + (warp_k - 1) * kRegionFloats + warp_mn * 32 * kAccumTotal + lane;
                int e = 0;
#pragma unroll
                for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
#pragma unroll
                    for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
#pragma unroll
                        for (int i = 0; i < kAccumPerThread; ++i, ++e) {
                            dst[e * 32] = accum[mma_m][mma_n][i];
                        }
                    }
                }
            }
            BlockSync::sync();

            if (warp_k == 0) {
#pragma unroll
                for (int k = 1; k < kWarpsK; ++k) {
                    float const *src = smem + (k - 1) * kRegionFloats + warp_mn * 32 * kAccumTotal + lane;
                    int e = 0;
#pragma unroll
                    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
#pragma unroll
                        for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
#pragma unroll
                            for (int i = 0; i < kAccumPerThread; ++i, ++e) {
                                accum[mma_m][mma_n][i] += src[e * 32];
                            }
                        }
                    }
                }
            }
            if constexpr (FinalJoin)
                BlockSync::sync();
        }
    }
};

#if defined(__HGGC_ARCH__) && defined(DG_GEMM_RS_M)


#if __HGGC_ARCH__ == 150
// Native CuteFree warps own contiguous WM/WN rectangles. Packet coordinates
// are expressed one MMA atom at a time, independently of the Cutlass warp tiler.
using Bf16PacketAtom = typename cutlass::gemm::config::GetAiuMmaInst<cutlass::arch::PPU0015, cutlass::bfloat16_t,
                                                                     cutlass::bfloat16_t, float>::type;
struct Bf16PacketMma {
    CUTLASS_DEVICE auto get_slice(int) const {
        return cute::make_tiled_mma(cute::MMA_Atom<Bf16PacketAtom>{}).get_slice(0);
    }
};
#endif

#if __HGGC_ARCH__ == 150
// Expose the native warp rectangle through the common packet reducer view.
template <int WM, int WN, int WarpsN> struct Bf16RectangleMma {
    struct Coordinates {
        int row, col;
        CUTLASS_DEVICE auto operator()(int value) const {
            const int packet = value / 8;
            return cute::make_coord(row + packet / (WN / 16) * 16, col + packet % (WN / 16) * 16);
        }
    };
    struct Slice {
        int warp;
        template <class Tensor> CUTLASS_DEVICE auto partition_C(Tensor const&) const {
            return Coordinates{warp / WarpsN * WM, warp % WarpsN * WN};
        }
    };
    CUTLASS_DEVICE auto get_slice(int thread) const { return Slice{thread / 32}; }
};

struct Bf16NoSend {
    CUTLASS_DEVICE void progress() const {}
    CUTLASS_DEVICE void flush() const {}
};

template <bool DrainInput> struct Bf16RSBlockSync : GemmRSBlockSync {
    static __device__ __forceinline__ void join_input_stage() {
        if constexpr (DrainInput) {
            // The AIU wait remains at the call site. Drain input loads while
            // allowing the previous tile's remote output stores to progress.
            __ppu_wait_vldcnt(0);
            __ppu_wait_sldcnt(0);
            __ppu_wait_tsmcnt(0);
        }
        sync();
    }
};
#endif

// A complete native warp rectangle has one row owner. Cache only its
// immutable destination and phase stride for packet emission, after MMA.
struct Bf16PacketStorage {
    int64_t destination, phase_stride;
    CUTLASS_DEVICE int64_t peer(int) const { return destination; }
    CUTLASS_DEVICE int64_t phase_elements() const { return phase_stride; }
};

// Reuse the native BF16 mainloops. Communication replaces only
// the output epilogue; each source rounds its complete partial to BF16 first.
#if __HGGC_ARCH__ == 150
template <int BM, int BN, int BK, int WM, int WN, int WK, int Stages,
          bool DenseS2Opt, bool InputOverlap, bool AlignedN, bool PackedStore,
          class GemmTypeTag, class ElementOutput = cutlass::bfloat16_t,
          int BCachePolicy = 1, bool NonPersistent = false, bool WithC = false,
          bool PrefetchCInPrologue = false, bool AMajorM = false, bool BMajorN = false>
#else
template <class ProblemShape_, class Mainloop_, class Epilogue_, class Scheduler_, bool Overlap = false>
#endif
class Bf16GemmRS {
  public:
#if __HGGC_ARCH__ == 150
    using Base = deep_gemm::BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages,
        DenseS2Opt, InputOverlap, AlignedN, PackedStore, GemmTypeTag, ElementOutput, BCachePolicy,
        NonPersistent, WithC, PrefetchCInPrologue, AMajorM, BMajorN>;
    static_assert(!WithC && !PrefetchCInPrologue && !AMajorM);
    static_assert(std::is_same_v<ElementOutput, cutlass::bfloat16_t>);
    static_assert(!NonPersistent || !InputOverlap);
    using Params = Bf16GemmRSParams;
    using TileShape = cute::Shape<cute::Int<BM>, cute::Int<BN>, cute::Int<BK>>;
#else
    using Base = cutlass::gemm::kernel::DeepGemmUniversal<ProblemShape_, Mainloop_, Epilogue_, Scheduler_, Overlap>;
    using Params = typename Base::Params;
    using TileShape = typename Base::TileShape;
    using TiledMma = typename Base::TiledMma;
    using CollectiveMainloop = Mainloop_;
    using ElementCompute = typename Epilogue_::ElementCompute;
#endif
    using SharedStorage = typename Base::SharedStorage;
    static constexpr int SharedStorageSize = Base::SharedStorageSize;
    static constexpr int MaxThreadsPerBlock = Base::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = Base::MinBlocksPerMultiprocessor;

    CUTLASS_DEVICE void operator()(Params const &params, char *smem) {
        using namespace cute;
        constexpr int M = DG_GEMM_RS_M, N = DG_GEMM_RS_N, K = DG_GEMM_RS_K;
        constexpr int World = DG_GEMM_RS_WORLD, Rank = DG_GEMM_RS_RANK;
        const int thread = threadIdx.x, warp = cutlass::canonical_warp_idx_sync();
        GemmRSState state{static_cast<const int64_t *>(params.workspace)};
#if __HGGC_ARCH__ == 150 && defined(DG_BF16_RS_LOCAL_SHARD)
        const int epoch = begin_warp(state) - 1;
        const auto slots = reduction_slots(state, epoch, Rank);
        wait_sources<World, Rank>(state, epoch);
#elif __HGGC_ARCH__ == 150
        int epoch = NonPersistent ? 0 : begin_epoch(state, smem);
#else
        const int epoch = begin_epoch(state, smem);
#endif
#if __HGGC_ARCH__ == 150
#if defined(DG_BF16_RS_PEER_SHARD) || defined(DG_BF16_RS_LOCAL_SHARD)
        constexpr int Rows = M / World;
        constexpr bool Split = true;
        static_assert(World == 2 && N % BN == 0 && WN % 32 == 0 && WK == BK);
#else
        constexpr int Rows = M;
        constexpr bool Split = false;
#endif
#if defined(DG_BF16_RS_PEER_SHARD)
        constexpr int InputRow = (1 - Rank) * Rows;
#elif defined(DG_BF16_RS_LOCAL_SHARD)
        constexpr int InputRow = Rank * Rows;
#else
        constexpr int InputRow = 0;
#endif
        constexpr int SlotRows = GemmRSPackets<Rows>::StorageRows;
        constexpr int LM = M / World, OwnerTiles = (LM + BM - 1) / BM;
        // Keep a rank boundary between native tiles when this adds no tiles.
        constexpr bool OwnerRows = !Split && can_align_owner_rows(M, World, BM);
        const auto tile_row = [](uint32_t tile) {
            if constexpr (Split)
                return tile;
            else
                return owner_balanced_m_tile<M, World, Rank, BM>(tile);
        };
        DenseGemmScheduler<BM, BN> scheduler{DenseGemmTileSchedulerArguments{Rows, N, K, nullptr}};
        using Native = Base;
        constexpr int SharedPackets = DG_BF16_RS_SHARED_PACKETS;
        using Mainloop = mainloop::Mainloop<cutlass::bfloat16_t, typename Native::G2SAtomA, typename Native::G2SAtomB,
            typename Native::S2RAtomA, typename Native::S2RAtomB, typename Native::MmaAtom,
            BM, BN, BK, WM, WN, WK, Stages, DenseS2Opt, InputOverlap, Bf16RSBlockSync<(SharedPackets > 0 && World == 2)>>;
        constexpr bool Compact = compact_output_packets<World, M, BM, BN>();
        // Stage zero of A/B may be prefetched while retired later stages
        // temporarily hold compact output. Preserve the native overlap window.
        constexpr int AStageBytes = BM * BK * 2, BStageBytes = BN * BK * 2;
        constexpr int OutputBytes = BM * BN * 2;
        constexpr bool FitsA = OutputBytes <= (Stages - 1) * AStageBytes;
        constexpr bool FitsB = OutputBytes <= (Stages - 1) * BStageBytes;
        constexpr bool CompactPrefetch = InputOverlap && Compact && (FitsA || FitsB);
        constexpr int OutputOffset = !CompactPrefetch ? 0 : (FitsA ? AStageBytes : Stages * AStageBytes + BStageBytes);
        char* output_smem = smem + OutputOffset;
        static_assert(!Compact || OutputOffset + OutputBytes <= DG_GEMM_RS_SHARED_BUDGET);
        constexpr bool CompleteSenderWarps = OwnerRows || (M % BM == 0 && LM % WM == 0);
        constexpr bool SendPipeline = !Split && LM >= 16 && SharedPackets > 0;
        static_assert(!NonPersistent || !SendPipeline);
        using Sender = std::conditional_t<SendPipeline,
            GemmRSSendCopy<Bf16NoSend, Bf16RectangleMma<WM, WN, Native::kWarpsN>, TileShape,
                           SharedPackets, N, Native::kWarpsMN * 32, (OwnerRows || M % (World * BM) == 0 ? 0 : LM), N % BN != 0>, Bf16NoSend>;
        Sender sender;
        if constexpr (SendPipeline)
            sender.staging = reinterpret_cast<uint4*>(smem + Base::SharedStorageSize);
        typename Mainloop::Params ml{static_cast<const cutlass::bfloat16_t*>(params.ptr_A) + int64_t(InputRow) * K,
                                     static_cast<const cutlass::bfloat16_t*>(params.ptr_B), Rows, N, K, K,
                                     BMajorN ? N : K};
        const auto owner_input = [&](uint32_t tile) {
            auto input = ml;
            input.ptr_A += int64_t(tile / OwnerTiles) * LM * K;
            input.M = LM;
            return input;
        };
        const auto owner_offset = [](uint32_t tile) { return int(tile % OwnerTiles) * BM; };
        const auto issue_owner_prologue = [&](uint32_t mt, uint32_t nt) {
            const auto tile = tile_row(mt);
            Mainloop::issue_prologue_stage0(smem, warp, owner_input(tile), owner_offset(tile), int(nt) * BN);
        };
#if defined(DG_BF16_RS_PEER_SHARD)
        const int64_t phase = int64_t((epoch - 1) & 1) * state.phase_elements();
        auto peer_output = reinterpret_cast<__ppu_bfloat16*>(state.peer(1 - Rank)) +
                           phase + int64_t(Rank) * SlotRows * N;
#endif
        const int warp_mn = warp % Native::kWarpsMN, warp_k = warp / Native::kWarpsMN;
        const int warp_row = warp_mn / Native::kWarpsN, warp_col = warp_mn % Native::kWarpsN;
        uint32_t mt = 0, nt = 0;
        bool tile_valid = false;
        if constexpr (NonPersistent) {
            scheduler.get_swizzled_block_idx(scheduler.num_aligned_m_blocks, blockIdx.x, mt, nt);
        } else if constexpr (InputOverlap) {
            tile_valid = scheduler.fetch_next_work(mt, nt);
            if (tile_valid) {
                if constexpr (OwnerRows)
                    issue_owner_prologue(mt, nt);
                else
                    Mainloop::issue_prologue_stage0(smem, warp, ml, int(tile_row(mt)) * BM,
                                                    int(nt) * BN);
            }
        }
        while (true) {
            if constexpr (!NonPersistent) {
                if constexpr (InputOverlap) {
                    if (!tile_valid)
                        break;
                } else if (!scheduler.fetch_next_work(mt, nt)) {
                    break;
                }
            }
            const auto row = tile_row(mt);
            const auto col = nt;
            float accumulator[Native::kMmasPerWarpM][Native::kMmasPerWarpN][8] = {};
            if constexpr (OwnerRows)
                Mainloop::run(owner_input(row), smem, warp, warp_row, warp_col, warp_k, owner_offset(row),
                              int(col) * BN, accumulator, sender);
            else
                Mainloop::run(ml, smem, warp, warp_row, warp_col, warp_k, int(row) * BM,
                              int(col) * BN, accumulator, sender);
            Native::WarpKReduce::template run<GemmRSBlockSync>(
                accumulator, reinterpret_cast<float *>(smem), warp_mn, warp_k, thread % 32);
#if !defined(DG_BF16_RS_LOCAL_SHARD)
            // A one-tile CTA snapshots before publishing or completing.
            if constexpr (NonPersistent)
                epoch = begin_warp(state);
#endif
            auto prefetch_next = [&] {
                if constexpr (InputOverlap) {
                    tile_valid = scheduler.fetch_next_work(mt, nt);
                    if (tile_valid) {
                        if constexpr (OwnerRows)
                            issue_owner_prologue(mt, nt);
                        else
                            Mainloop::issue_prologue_stage0(
                                smem, warp, ml, int(tile_row(mt)) * BM, int(nt) * BN);
                    }
                }
            };
            if constexpr (!Compact)
                prefetch_next();
            else {
                compact_begin();
                if constexpr (CompactPrefetch)
                    prefetch_next();
            }
#if defined(DG_BF16_RS_LOCAL_SHARD)
            const int out_row = int(row) * BM + warp_row * WM;
            const int out_col = int(col) * BN + warp_col * WN;
            const int lane = thread % 32;
            auto output = static_cast<__ppu_bfloat16*>(params.ptr_D);
#pragma unroll
            for (int im = 0; im < Native::kMmasPerWarpM; ++im) {
#pragma unroll
                for (int in = 0; in < Native::kMmasPerWarpN; in += 2) {
                    const int atom_row = out_row + im * 16, atom_col = out_col + in * 16;
                    if constexpr (Rows % BM != 0)
                        if (atom_row >= Rows)
                            continue;
                    const int packet = atom_row * N + atom_col * 16;
                    uint32_t packed[2][4];
#pragma unroll
                    for (int atom = 0; atom < 2; ++atom) {
                        const int offset = packet + atom * 256;
                        auto acc = make_tensor(make_rmem_ptr(&accumulator[im][in + atom][0]), make_layout(Int<8>{}));
                        uint4 values[World];
                        values[Rank] = pack_accumulator_packet(acc, 0);
                        // The local contribution is already rounded in registers.
                        values[1 - Rank] = __ppu_global_ldcv_bulk_b32x4(slots + (1 - Rank) * SlotRows * N + offset);
                        sum_rank_packets(values, packed[atom]);
                    }
                    const int result_row = atom_row + lane / 4;
                    const int result_col = atom_col + lane % 4 * 8;
                    if constexpr (Rows % 16 == 0)
                        store_reduced_pair<N>(packed, output, result_row, result_col);
                    else if (result_row < Rows)
                        store_reduced_pair<N>(packed, output, result_row, result_col, true, result_row + 8 < Rows);
                }
            }
#else
            if (warp_k == 0) {
                if constexpr (SendPipeline) {
                    const int owner = OwnerRows ? row / OwnerTiles : (int(row) * BM + warp_row * WM) / LM;
                    if (!CompleteSenderWarps || owner != Rank) {
                        sender.flush();
                        auto acc = make_tensor(make_rmem_ptr(&accumulator[0][0][0]),
                                               make_layout(make_shape(Int<8>{}, Int<WN / 16>{}, Int<WM / 16>{})));
                        sender.stage_packets(acc, warp, thread % 32);
                        const auto phase = int64_t((epoch - 1) & 1) * state.phase_elements() / 2 +
                                           int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N / 2;
                        const int column_offset = int(col) * (BN / 16) * 128;
                        if constexpr (CompleteSenderWarps) {
                            sender.destination = reinterpret_cast<uint32_t*>(state.peer(owner)) + phase + column_offset;
                            if constexpr (OwnerRows)
                                sender.destination += owner_offset(row) / 16 * (N / 16) * 128;
                            else if constexpr (M % (World * BM) == 0)
                                sender.destination += ((int(row) * BM) % LM) / 16 * (N / 16) * 128;
                            else
                                sender.m_offset = int(row) * BM;
                        } else {
                            sender.destination = reinterpret_cast<uint32_t*>(state.ptr<int64_t>(Peers));
                            sender.base_offset = phase + (LM % 16 == 0 ? column_offset : 0);
                            sender.own_rank = Rank;
                            sender.m_offset = int(row) * BM;
                            if constexpr (Sender::ReuseOwnerAddress) {
                                const int last_row = sender.m_offset + (warp_row + 1) * WM - 1;
                                if (last_row < M && owner != Rank && last_row / LM == owner) {
                                    const int row_atom = sender.m_offset / 16 - owner * LM / 16;
                                    sender.destination = reinterpret_cast<uint32_t*>(state.peer(owner)) + phase +
                                                         column_offset + row_atom * (N / 16) * 128;
                                    sender.own_rank = -1;
                                }
                            }
                        }
                        if constexpr (!CompleteSenderWarps || N % BN != 0)
                            sender.n_remaining = N - int(col) * BN;
                        sender.calls = 0;
                        continue;
                    }
                }
                const auto send = [&](auto storage, bool local = false) {
#pragma unroll
                    for (int im = 0; im < Native::kMmasPerWarpM; ++im) {
#pragma unroll
                        for (int in = 0; in < Native::kMmasPerWarpN; ++in) {
                            auto acc = make_tensor(make_rmem_ptr(&accumulator[im][in][0]), make_layout(Int<8>{}));
#if defined(DG_BF16_RS_PEER_SHARD)
                            const int owner_row = int(row) * BM + warp_row * WM + im * 16;
                            const int owner_col = int(col) * BN + warp_col * WN + in * 16;
                            if (Rows % BM == 0 || owner_row < Rows)
                                __ppu_remote_store_bulk_ncp_b32x4(
                                    peer_output + owner_row * N + owner_col * 16, pack_accumulator_packet(acc, 0));
#else
                            if constexpr (OwnerRows) {
                                const int out_row = owner_offset(row) + warp_row * WM + im * 16;
                                const int out_col = int(col) * BN + warp_col * WN + in * 16;
                                if (out_row >= LM || (N % BN != 0 && out_col >= N))
                                    continue;
                                auto* packet = storage + int64_t(out_row) * N + out_col * 16;
                                const auto value = pack_accumulator_packet(acc, 0);
                                if (local)
                                    __ppu_global_store_bulk_b32x4(packet, value);
                                else
                                    __ppu_remote_store_bulk_ncp_b32x4(packet, value);
                            } else if constexpr (Compact) {
                                compact_stage<M, N, BM, BN>(output_smem, acc, Bf16PacketMma{}, make_shape(Int<16>{}, Int<16>{}, Int<16>{}),
                                                           int(row), int(col), warp_row * WM + im * 16, warp_col * WN + in * 16);
                            } else {
                                store_packets<M, N, World, Rank>(storage, epoch, acc, Bf16PacketMma{},
                                                             make_shape(Int<16>{}, Int<16>{}, Int<16>{}),
                                                             int(row) * (BM / 16) + warp_row * (WM / 16) + im,
                                                             int(col) * (BN / 16) + warp_col * (WN / 16) + in);
                            }
#endif
                        }
                    }
                };
                if constexpr (OwnerRows) {
                    const int owner = row / OwnerTiles;
                    const int64_t phase = int64_t((epoch - 1) & 1) * state.phase_elements() +
                                          int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N;
                    send(reinterpret_cast<__ppu_bfloat16*>(state.peer(owner)) + phase, owner == Rank);
                } else if constexpr (!Compact && M % BM == 0 && LM % WM == 0 && LM >= 16) {
                    const int owner = (int(row) * BM + warp_row * WM) / LM;
                    send(Bf16PacketStorage{state.peer(owner), state.phase_elements()});
                } else {
                    send(state);
                }
            }
            if constexpr (Compact) {
                compact_emit<M, N, World, Rank, BM, BN>(state, epoch, output_smem, int(row), int(col));
                if constexpr (!CompactPrefetch)
                    prefetch_next();
            }
#endif
            if constexpr (NonPersistent)
                break;
        }
        sender.flush();
#else
        Scheduler_ scheduler{params.scheduler};
        const auto blk_shape = TileShape{};
        const auto problem = ProblemShape_{M, N, K, 1};
        CollectiveMainloop mainloop{params.mainloop, make_shape(M, N, K)};
        uint32_t mt, nt;
        while (scheduler.fetch_next_work(mt, nt)) {
            const auto row = owner_balanced_m_tile<M, World, Rank, size<0>(TileShape{})>(mt);
            const auto *a = params.mainloop.ptr_A + scheduler.curr_offset_a();
            const auto *b = params.mainloop.ptr_B + scheduler.curr_offset_b(mt);
            auto coord = make_coord(row, nt, _, 0);
            auto inputs = mainloop.load_init(problem, coord, params.mainloop, scheduler.curr_offset_m(), 0, a, b);
            auto ga = get<0>(inputs);
            auto gb = get<1>(inputs);
            auto residue = make_tuple(M - size<0>(ga) * row, N - size<0>(gb) * nt, K - size<1>(ga) * size<2>(ga));
            TiledMma mma;
            auto acc = make_fragment_like<ElementCompute>(partition_fragment_C(mma, take<0, 2>(blk_shape)));
            clear(acc);
            mainloop(acc, inputs, acc, make_coord_iterator(shape<2>(ga)), size<2>(ga), residue, thread, warp, smem);
            store_packets<M, N, World, Rank>(state, epoch, acc, mma, blk_shape, int(row), int(nt), smem);
        }
#endif
#if __HGGC_ARCH__ == 150
        auto* output = static_cast<__ppu_bfloat16*>(params.ptr_D);
        const auto* packet_scratch = output_smem;
#else
        auto* output = reinterpret_cast<__ppu_bfloat16*>(params.epilogue.ptr_D);
        const auto* packet_scratch = smem;
#endif
#if __HGGC_ARCH__ == 150 && defined(DG_BF16_RS_PEER_SHARD)
        finish<M, N, World, Rank, BM, BN, true>(state, epoch, output);
#elif __HGGC_ARCH__ != 150 || !defined(DG_BF16_RS_LOCAL_SHARD)
#if __HGGC_ARCH__ == 150
        if constexpr (OwnerRows)
            finish<M, N, World, Rank, BM, BN, false, true>(state, epoch, output);
        else
#endif
            finish_tiles<M, N, World, Rank, size<0>(TileShape{}), size<1>(TileShape{})>(state, epoch, output, packet_scratch);
#endif
    }
};

#endif

// AllGather owns the vector output layout and terminal reduction policy.
// Native GEMM and ReduceScatter keep their original epilogue implementation.
template <class Base> struct AllGatherEpilogue : Base {
    using Element = typename Base::ElementOutput;
    using ElemTraits = typename Base::ElemTraits;
    using Base::kMmaM;
    using Base::kMmaN;
    using Base::kThreadsCol;
    using Base::kAccumPerThread;
    using Base::kMmasPerWarpM;
    using Base::kMmasPerWarpN;
    static constexpr bool IsAlignedN = Base::kIsAlignedN;
    static constexpr bool UsePackedStore = true;

    // Repack one tc02 16x16 output fragment with register shuffles.
    // Bounds are optional; the output and each stored group require 16-byte alignment.
    template <bool BoundRows = false, bool BoundCols = false>
    static __device__ __forceinline__ void store_vector(
            int row, int col, int lane, Element* output, int ldd,
            float const (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
            int max_row = 0, int max_col = 0) {
        static_assert(cute::is_same_v<Element, cutlass::bfloat16_t> && (IsAlignedN || BoundCols) && UsePackedStore);
        static_assert(kMmaM == 16 && kMmaN == 16 && kThreadsCol == 4 && kAccumPerThread == 8);
#if defined(__HGGCCC_RTC__)
        // HGRTC 2.2 splits the cross-lane shuffle by lane parity. Use the
        // native pair store with this warp's absolute origin.
        Base::store(row, col, 0, 0, lane, output, ldd, max_row, max_col, accum);
#else
        const int r = lane / 4, c = lane % 4;
        #pragma unroll
        for (int mi = 0; mi < kMmasPerWarpM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kMmasPerWarpN; ++ni) {
                const auto& v = accum[mi][ni];
                // Transpose four packed words across each four-lane row group.
                const uint32_t p0 = ElemTraits::cvt_pack(v[1], v[0]);
                const uint32_t p1 = ElemTraits::cvt_pack(v[3], v[2]);
                const uint32_t p2 = ElemTraits::cvt_pack(v[5], v[4]);
                const uint32_t p3 = ElemTraits::cvt_pack(v[7], v[6]);
                const bool odd = c & 1, high = c & 2;
                const uint32_t a = __shfl_xor_sync(0xffffffffu, odd ? p0 : p1, 1, 4);
                const uint32_t b = __shfl_xor_sync(0xffffffffu, odd ? p2 : p3, 1, 4);
                const uint32_t q0 = odd ? a : p0, q1 = odd ? p1 : a;
                const uint32_t q2 = odd ? b : p2, q3 = odd ? p3 : b;
                const uint32_t u = __shfl_xor_sync(0xffffffffu, high ? q0 : q2, 2, 4);
                const uint32_t w = __shfl_xor_sync(0xffffffffu, high ? q1 : q3, 2, 4);
                const auto packed = make_uint4(high ? u : q0, high ? w : q1, high ? q2 : u, high ? q3 : w);
                const int output_row = row + 16 * mi + r + 8 * odd;
                const int output_col = col + 16 * ni + 8 * high;
                auto* dst = output + int64_t(output_row) * ldd + output_col;
                if ((!BoundRows || output_row < max_row) && (!BoundCols || output_col + 7 < max_col))
                    __ppu_global_store_b32x4(dst, packed);
            }
        }
#endif
    }
};

template <class Native> struct AllGatherMath : Native {
    using Epilogue = AllGatherEpilogue<typename Native::Epilogue>;
    using WarpKReduce = GemmCommWarpKReduce<Native>;
};

template <int M, int World, int BM, int ChunkRows>
struct Bf16AgTileRows {
    static constexpr int LM = M / World;

    static __device__ __forceinline__ int swizzle_m(int row, int rank) {
        if constexpr (LM % BM == 0) {
            constexpr int LT = LM / BM, RequestedCT = ChunkRows / BM > 0 ? ChunkRows / BM : 1;
            constexpr int CT = RequestedCT < LT ? RequestedCT : LT;
            if constexpr (LT % CT == 0) {
                if (row < LT)
                    return rank * LT + row;
                const int u = row - LT, chunk = u / ((World - 1) * CT), within = u % ((World - 1) * CT);
                return ((rank + 1 + within / CT) % World) * LT + chunk * CT + within % CT;
            }
            return (row + rank * LT) % (World * LT);
        }
        return row;
    }

    static __device__ __forceinline__ void wait(const int* flags, int capacity, int ready_epoch, int row, int rank) {
        const int last = min(row + BM, M);
        for (int source = row / LM; source <= (last - 1) / LM; ++source) {
            if (source == rank)
                continue;
            const int begin = max(row - source * LM, 0) / ChunkRows;
            const int end = (min(last - source * LM, LM) - 1) / ChunkRows;
            for (int chunk = begin; chunk <= end; ++chunk)
                ag_wait<100>(flags + (source * capacity + chunk) * 32, ready_epoch);
        }
    }
};

struct TwoStageAgSchedule {
    // Within a group visit the same chunk of each owner before advancing M.
    template <int Owners, int Tiles, int Window>
    static __device__ __forceinline__ int window(int v, int first, AgTwoStageOrder order) {
        const int base = v / (Owners * Window) * Window;
        const int width = min(Window, Tiles - base);
        const int offset = v - base * Owners;
        return order[first + offset / width] * Tiles + base + offset % width;
    }

    template <int LM, int BM, int ChunkRows>
    static __device__ __forceinline__ int row(int tile, uint32_t ranks) {
        static_assert(LM % BM == 0 && ChunkRows % BM == 0);
        constexpr int T = LM / BM, U = ChunkRows / BM, G = AgTwoStageOrder::Group;
        const AgTwoStageOrder order{ranks};
        if (tile < T) return order[0] * LM + tile * BM;
        tile -= T;
        if (tile < G * T) return window<G, T, U>(tile, 1, order) * BM;
        return window<G - 1, T, U>(tile - G * T, G + 1, order) * BM;
    }

    template <class Kernel, int K>
    static __device__ void push(const AgGemmParams& p, const int64_t* peers, const int64_t* flag_peers,
                               int64_t phase, int worker, uint32_t epoch) {
        constexpr int G = AgTwoStageOrder::Group;
        const AgTwoStageOrder order{p.rank_order};
        const int capacity = int(p.state[4]);
        auto flag = [&](int dst, int owner) {
            return reinterpret_cast<int*>(flag_peers[dst]) + owner * capacity * 32 + worker;
        };
        auto send = [&](auto count, auto local, const uint16_t* src, int owner, auto peer) {
            Kernel::template fanout<decltype(count)::value, decltype(local)::value>(
                src, owner, peers, phase, worker, peer);
            Kernel::drain_writes();
            __syncthreads();
            if (threadIdx.x < count)
                Kernel::publish(flag(peer(threadIdx.x), owner), epoch);
            Kernel::drain_flags();
            __syncthreads();
        };

        // Publish all first hops, including self, before waiting on any peer.
        send(cute::Int<G + 1>{}, cute::true_type{}, static_cast<const uint16_t*>(p.input),
             p.rank, [&](int i) { return order[i]; });

        // The same worker owns the same packets on every rank. An empty
        // worker still publishes, since readers acquire every producer word.
        auto relay = [&](int first, auto count) {
            const int owner = order.relay_source(first);
            if (threadIdx.x == 0) {
                uint32_t observed;
                do {
                    asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(observed)
                                 : "l"(flag(p.rank, owner)) : "memory");
                    if (ag_epoch_before(observed, epoch))
                        asm volatile("ppu.nanosleep.u32 %0;" :: "r"(100));
                } while (ag_epoch_before(observed, epoch));
            }
            __syncthreads();
            auto src = reinterpret_cast<const uint16_t*>(peers[p.rank]) + phase + int64_t(owner) * Kernel::LM * K;
            send(count, cute::false_type{}, src, owner, [&](int i) { return order.relay_target(first + i); });
        };
        relay(0, cute::Int<G - 2>{});
        relay(G - 2, cute::Int<1>{});
    }
};

// The symmetric input packs the live rows. A tile crossing an owner boundary
// needs every touched chunk. Keep the dense kernel's global M-tail predicates.
template <int M, int World, int BM, int BN, int ChunkRows, bool TwoStage, bool WaitOnFetch = false>
struct Bf16AgScheduler : DenseGemmScheduler<BM, BN> {
    using Base = DenseGemmScheduler<BM, BN>;
    using TileRows = Bf16AgTileRows<M, World, BM, ChunkRows>;
    static constexpr int LM = M / World;
    int rank;
    uint32_t order;
    const int* flags;
    int capacity;

    __device__ Bf16AgScheduler(const DenseGemmTileSchedulerParams& params, const AgGemmParams& p)
        : Base(params), rank(p.rank), order(p.rank_order) {
        if constexpr (WaitOnFetch) {
            auto peers = reinterpret_cast<const int64_t*>(p.state[1]);
            flags = reinterpret_cast<const int*>(peers[rank]);
            capacity = int(p.state[4]);
        }
    }

    static __device__ __forceinline__ void wait_tile(const int* flags, int capacity, int row, int rank) {
        if constexpr (LM % BM == 0 && ChunkRows % BM == 0) {
            if (row / LM != rank)
                ag_wait<100>(flags + (row / LM * capacity + row % LM / ChunkRows) * 32, 1);
        } else if constexpr (ChunkRows == BM) {
            // Intersect [row, row + BM) with each live shard. A shard can
            // contribute at most two adjacent chunks. Keep the polls unrolled.
            const int last = min(row + BM, M) - 1;
            #pragma unroll
            for (int i = 0; i <= (BM + LM - 1) / LM && i < World; ++i) {
                const int src = row / LM + i;
                if (src != rank && src <= last / LM) {
                    const int first_chunk = max(row - src * LM, 0) / BM;
                    const int last_chunk = min(last - src * LM, LM - 1) / BM;
                    const int* ready = flags + (src * capacity + first_chunk) * 32;
                    ag_wait<100>(ready, 1);
                    if (last_chunk != first_chunk) ag_wait<100>(ready + 32, 1);
                }
            }
        } else {
            TileRows::wait(flags, capacity, 1, row, rank);
        }
    }

    // Keep the largest common run of complete tiles inside each owner's
    // live shard. There may be fewer than floor(LM / BM) when the shard
    // starts between two grid rows. No padding is added to A or D.
    static constexpr int whole_tiles() {
        int count = LM / BM;
        for (int src = 0; src < World; ++src) {
            const int first = (src * LM + BM - 1) / BM;
            const int size = (src + 1) * LM / BM - first;
            if (size < count) count = size;
        }
        return count > 0 ? count : 0;
    }

    __device__ __forceinline__ void tile_at(uint32_t rows, int idx, uint32_t& mb, uint32_t& nb) {
        constexpr int T = whole_tiles();
        if constexpr (T == 0) {
            Base::get_swizzled_block_idx(rows, idx, mb, nb);
        } else {
            const int local_work = T * this->num_n_blocks;
            if constexpr (LM % BM != 0) {
                if (idx >= World * local_work) {
                    // Enumerate the complement in global row order, skipping
                    // each run already assigned above. The last M tail stays last.
                    Base::get_swizzled_block_idx(rows - World * T, idx - World * local_work, mb, nb);
                    #pragma unroll
                    for (int src = 0; src < World; ++src)
                        if (mb >= (src * LM + BM - 1) / BM) mb += T;
                    return;
                }
            }
            if (idx < local_work) {
                Base::get_swizzled_block_idx(T, idx, mb, nb);
                mb += rank * T;
            } else {
                Base::get_swizzled_block_idx((World - 1) * T, idx - local_work, mb, nb);
                mb += T;
                if constexpr (TwoStage)
                    mb = TwoStageAgSchedule::row<T * BM, BM, ChunkRows>(mb, order) / BM;
                else
                    mb = Bf16AgTileRows<T * BM * World, World, BM, ChunkRows>::swizzle_m(mb, rank);
            }
            if constexpr (LM % BM != 0)
                mb = ((mb / T) * LM + BM - 1) / BM + mb % T;
        }
    }

    __device__ __forceinline__ void get_swizzled_block_idx(
            uint32_t rows, int idx, uint32_t& mb, uint32_t& nb) {
        tile_at(rows, idx, mb, nb);
        // CuteFree may issue the prologue immediately after fetch. Buffered
        // waits in load_a instead, just before the next tile's first AIU load.
        if constexpr (WaitOnFetch) {
            if constexpr (LM % BM == 0 && ChunkRows == BM) {
                constexpr int tiles = LM / BM;
                const uint32_t src = mb / tiles;
                if (threadIdx.x < 32 && src != rank)
                    ag_wait<100>(flags + (src * capacity + mb % tiles) * 32, 1);
            } else if (threadIdx.x < 32) {
                wait_tile(flags, capacity, mb * BM, rank);
            }
        }
    }

    __device__ __forceinline__ bool fetch_next_work(uint32_t& mb, uint32_t& nb) {
        const int idx = this->current_iter++ * gridDim.x + blockIdx.x;
        if (idx >= this->num_blocks) return false;
        get_swizzled_block_idx(this->num_aligned_m_blocks, idx, mb, nb);
        return true;
    }
};

template <int M, int N, int K, int BM, int BN, int BK, int WM, int WN, int WK, int Stages,
          int World, int ChunkRows, bool TwoStage, bool Interleave, bool Overlap, int BCache, bool NonPersistent, bool BMajorN>
struct DenseBf16AgGemm {
    using Element = cutlass::bfloat16_t;
    using Tag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
    using Kernel = BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages, true, Overlap,
                                         N % BN == 0, true, Tag, Element, BCache, NonPersistent,
                                         false, false, false, BMajorN, Interleave ? World : 1>;
    using Scheduler = Bf16AgScheduler<M, World, BM, BN, ChunkRows, TwoStage, true>;
    static constexpr int MaxThreadsPerBlock = Kernel::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = Kernel::MinBlocksPerMultiprocessor;

    __device__ void operator()(const AgGemmParams& p, char* smem) {
        auto peers = reinterpret_cast<const int64_t*>(p.state[0]);
        typename Kernel::Params params{reinterpret_cast<const Element*>(peers[p.rank]),
                                       static_cast<const Element*>(p.weight), static_cast<Element*>(p.output),
                                       M, N, K, K, BMajorN ? N : K, N, {M, N, K, nullptr}};
        Scheduler scheduler(params.scheduler, p);
        Kernel::run(params, smem, nullptr, scheduler);
    }
};

template <int M, int N_, int K_, int Stages, int World, int ChunkRows, bool TwoStage, bool Interleave = false>
struct BufferedBf16AgGemm {
    static constexpr int N = N_, K = K_;
    using Element = cutlass::bfloat16_t;
    static constexpr int LM = M / World;
    static constexpr int BM = BufferedBf16Kernel<N, K, Stages>::Base::G2SAtomA::kCubeH;
    static constexpr int BN = BufferedBf16Kernel<N, K, Stages>::Base::G2SAtomB::kCubeH;

    using Scheduler = Bf16AgScheduler<M, World, BM, BN, ChunkRows, TwoStage>;

    struct Input {
        const Element *local, *gathered, *ptr_B;
        const int* flags;
        int rank, capacity;
        static constexpr int N = N_, K = K_, ldb = K_;

        template <class G2S, bool Prefix>
        __device__ __forceinline__ void load_a(Element* dst, int row, int k) const {
            // The first AIU load may be in the preceding tile's K loop.
            const bool own = LM % BM == 0 && row / LM == rank;
            if constexpr (Prefix) {
                if (k == 0) Scheduler::wait_tile(flags, capacity, row, rank);
            }
            // The local slice is already in gathered for cross-owner tiles.
            G2S::load(dst, own ? local : gathered, own ? LM : M, K, own ? row % LM : row, k);
        }
    };

    template <int WarpM, bool DoubleBuffered>
    using Store = BufferedBf16Store<WarpM, DoubleBuffered, Interleave ? World : 1,
                                    Interleave && LM % WarpM == 0>;
    using Kernel = BufferedBf16Kernel<N, K, Stages, Store, Input>;
    static constexpr int MaxThreadsPerBlock = Kernel::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = Kernel::MinBlocksPerMultiprocessor;

    __device__ void operator()(const AgGemmParams& p, char* smem) {
        auto peers = reinterpret_cast<const int64_t*>(p.state[0]);
        auto flag_peers = reinterpret_cast<const int64_t*>(p.state[1]);
        auto gathered = reinterpret_cast<const Element*>(peers[p.rank]);
        auto weight = static_cast<const Element*>(p.weight);
        typename Kernel::Params params{gathered, weight, static_cast<Element*>(p.output),
                                       M, N, K, K, K, N, {M, N, K, nullptr}};
        Scheduler scheduler(params.scheduler, p);
        Input input{static_cast<const Element*>(p.input), gathered, weight,
                    reinterpret_cast<const int*>(flag_peers[p.rank]), p.rank, int(p.state[4])};
        Kernel::run(params, smem, nullptr, scheduler, input);
    }
};

template <int RankColumns, int BM, int BN, int BK, int Stages> struct RankMajorBf16Gemm {
    static_assert(RankColumns % BN == 0 && BN % 64 == 0);
    using Element = cutlass::bfloat16_t;
    using Tag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
    using Base = BF16GemmCuteFreeKernel<BM, BN, BK, BM / 4, BN / 4, BK, Stages,
                                      true, true, true, true, Tag, Element>;

    struct Epilogue : Base::Epilogue {
        template <typename Accumulator>
        static __device__ void store(int row, int col, int warp_row, int warp_col, int lane, Element* output,
                                     int, int m, int, const Accumulator& accum, const Element* c) {
            auto* shard = output + int64_t(col / RankColumns) * m * RankColumns;
            Base::Epilogue::store(row, col % RankColumns, warp_row, warp_col, lane,
                                  shard, RankColumns, m, RankColumns, accum, c);
        }
    };

    using Kernel = BF16GemmWithEpilogue<BM, BN, BK, BM / 4, BN / 4, BK, Stages,
                                        true, true, Tag, Epilogue>;
};

template<int M, int N, int K>
struct ResidentTinyBf16Math {
    using E = cutlass::bfloat16_t;
    static constexpr int Threads = 32 * kTinyBf16Warps;
    static constexpr int TileM = tiny_bf16_rows(M);
    static constexpr int Parts = tiny_bf16_parts(M), PartK = K / Parts;
    static constexpr int SharedK = tiny_bf16_shared_k(M, K);
    static constexpr int Plane = SharedK * TileM, Vals = TileM * TileM / 32;

    static __device__ void stage(uint16_t* dst, const uint16_t* src, int source_rows = TileM) {
        constexpr int RowPacks = PartK / 8;
        const bool aligned = (reinterpret_cast<uintptr_t>(src) & 15u) == 0;
        auto* vector_dst = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < TileM * RowPacks; i += Threads) {
            const auto* p = src + (Parts == 1 ? i * 8 : (i / RowPacks) * K + 8 * (i % RowPacks));
            const int dst = i + (SharedK - PartK) / 8 * (i / RowPacks);
            if (i / RowPacks >= source_rows) {
                vector_dst[dst] = make_uint4(0, 0, 0, 0);
            } else if (aligned) {
                vector_dst[dst] = __ldg(reinterpret_cast<const uint4*>(p));
            } else {
                vector_dst[dst] = make_uint4(p[0] | (uint32_t(p[1]) << 16), p[2] | (uint32_t(p[3]) << 16),
                                           p[4] | (uint32_t(p[5]) << 16), p[6] | (uint32_t(p[7]) << 16));
            }
        }
    }

    static __device__ void stage_weights(char* smem, const void* weight, int col, int part) {
        stage(reinterpret_cast<uint16_t*>(smem + 128), static_cast<const uint16_t*>(weight) + col * K + part * PartK);
    }

    static __device__ void run(char* smem, const E* gathered, E* out, int col, int warp, int lane,
                               int part, float* partials, unsigned* completed) {
        static_assert(0 < M && M <= 16 && K % 128 == 0 && N % TileM == 0);
        static_assert(tiny_bf16_counters_fit(M, N));
        auto* weights = reinterpret_cast<uint16_t*>(smem + 128);
        auto* activation = weights + Plane;
        stage(activation, reinterpret_cast<const uint16_t*>(gathered) + part * PartK, M);
        __syncthreads();

        const int row = lane / 4, word = lane % 4;
        const auto* a = reinterpret_cast<const uint32_t*>(activation + row * SharedK);
        const auto* b = reinterpret_cast<const uint32_t*>(weights + row * SharedK);
        constexpr int WarpSteps = (PartK / kTinyBf16K + kTinyBf16Warps - 1) / kTinyBf16Warps;
        const int begin = warp * WarpSteps * 8, end = min(PartK / 2, begin + WarpSteps * 8);
        float c[8] = {};
        for (int k = begin + word; k < end; k += 8) {
            const uint32_t a1 = TileM == 16 ? a[k + 4 * SharedK] : 0;
            const uint32_t a3 = TileM == 16 ? a[k + 4 + 4 * SharedK] : 0;
            const uint32_t b2 = TileM == 16 ? b[k + 4 * SharedK] : 0;
            const uint32_t b3 = TileM == 16 ? b[k + 4 + 4 * SharedK] : 0;
            cute::PPU0015_16x16x16_F32BF16BF16F32_TN::fma(
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a[k], a1, a[k + 4], a3, b[k], b[k + 4], b2, b3,
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
        }
        auto* reduced = reinterpret_cast<float*>(activation + Plane);
        if constexpr (TileM == 8) {
            reinterpret_cast<float2*>(reduced)[warp * 32 + lane] = make_float2(c[0], c[1]);
        } else {
#pragma unroll
            for (int v = 0; v < Vals; ++v) {
                const int r = row + 8 * ((v / 2) % 2), n = 2 * word + v % 2 + 8 * (v / 4);
                reduced[warp * TileM * TileM + r * TileM + n] = c[v];
            }
        }
        __syncthreads();
        if constexpr (Parts == 1) {
            if (warp == 0 && row < M) {
                float x = 0, y = 0;
#pragma unroll
                for (int w = 0; w < kTinyBf16Warps; ++w) {
                    const auto values = reinterpret_cast<const float2*>(reduced)[w * 32 + lane];
                    x += values.x;
                    y += values.y;
                }
                out[row * N + col + 2 * word] = E(x);
                out[row * N + col + 2 * word + 1] = E(y);
            }
        } else {
            const int tid = threadIdx.x, item = (tid / TileM) * N + col + tid % TileM;
            if (tid < M * TileM) {
                float sum = 0;
#pragma unroll
                for (int w = 0; w < kTinyBf16Warps; ++w)
                    sum += reduced[w * TileM * TileM + tid];
                partials[part * M * N + item] = sum;
                __threadfence();
            }
            __syncthreads();
            auto* last = reinterpret_cast<bool*>(smem);
            if (threadIdx.x == 0)
                *last = (atomicAdd(completed + col / TileM, 1u) % Parts) == Parts - 1;
            __syncthreads();
            if (*last && tid < M * TileM) {
                const auto* values = static_cast<const volatile float*>(partials);
                out[item] = E(values[item] + values[M * N + item]);
            }
        }
    }
};

template <bool BMajorN, int M, int N, int K, int World, int BM, int BN, int WM, int WN, int Stages, int CopyCtas, int WeightStages,
          int CuBudget, int BlockK = 64, bool VectorStore = false, int PersistentGrid = 0,
          int WK = resident_bf16_warp_k((BM / WM) * (BN / WN), BlockK, WM, WN), bool TwoStage = false>
struct ResidentSerialAgGemm {
    using Params = AgGemmParams;
    using E = cutlass::bfloat16_t;
    static constexpr int LM = M / World;
    static constexpr bool Tiny = BlockK == kTinyBf16K;
    static constexpr int ColumnTiles = (N + BN - 1) / BN;
    static constexpr int Parts = Tiny ? tiny_bf16_parts(M) : 1;
    static constexpr int RowTiles = (M + BM - 1) / BM;
    static constexpr int Grid = PersistentGrid > 0 ? PersistentGrid : RowTiles * ColumnTiles * Parts;
    static_assert(PersistentGrid == 0 || !Tiny);
    using TinyMath = ResidentTinyBf16Math<M, N, K>;
    using Tag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
    using Native = AllGatherMath<BF16GemmCuteFreeKernel<BM, Tiny ? 16 : BN, Tiny ? 64 : BlockK, WM, WN,
        Tiny ? 64 : WK, Stages, true, true, N % (Tiny ? 16 : BN) == 0, true, Tag, E, (M <= BM ? 3 : 1),
        false, false, false, false, BMajorN>>;
    using Mainloop = mainloop::Bf16GemmCommMainloop<E, typename Native::G2SAtomA, typename Native::G2SAtomB,
        typename Native::S2RAtomA, typename Native::S2RAtomB, typename Native::MmaAtom,
        BM, Tiny ? 16 : BN, Tiny ? 64 : BlockK, WM, WN, Tiny ? 64 : WK, Stages, true, true,
        mainloop::Bf16GemmCommBlockSync, false, WeightStages>;
    static constexpr int Threads = Tiny ? 32 * kTinyBf16Warps : Native::MaxThreadsPerBlock;
    // One resident wave aggregates producer completion. A persistent grid
    // publishes directly so its math waves do not contend on that counter.
    // Tiny split-K reserves the counter line for output completions.
    static constexpr bool IndividualFlags = Tiny || PersistentGrid > 0 || TwoStage;
    static constexpr bool CooperativeReady = !Tiny && (Native::kWarpsK > 1 || RowTiles == 1);

    static_assert(Grid + (Tiny ? CopyCtas : 0) <= 2 * CuBudget &&
                  CopyCtas > 0 && CopyCtas <= Grid && LM * K * 2 % 512 == 0);
    static_assert(!Tiny || ((0 < M && M <= 16) && RowTiles == 1 && BN == tiny_bf16_rows(M) && WeightStages == 0));

    static __device__ __forceinline__ void drain_flags() {
        // Payloads are fenced before publishing these release stores.
        __ppu_wait_remote_vstcnt(0);
        __ppu_wait_vstcnt(0);
    }

    static __device__ __forceinline__ void drain_writes() {
        drain_flags();
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }

    static __device__ __forceinline__ void publish(int *flag, uint32_t epoch) {
        asm volatile("ppu.st.release.sys.u32 [%0],%1;" :: "l"(flag), "r"(epoch) : "memory");
    }

    static __device__ void wait_flags(const int *flags, int flag_stride, int skip, uint32_t epoch) {
        const int lane = threadIdx.x % 32;
        unsigned pending;
        do {
            uint32_t value = epoch;
            if (lane < World && lane != skip)
                asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value)
                             : "l"(flags + lane * flag_stride) : "memory");
            pending = __ballot_sync(0xffffffffu, int32_t(value - epoch) < 0);
            if (pending)
                asm volatile("ppu.nanosleep.u32 %0;" :: "r"(100));
        } while (pending);
    }

    static __device__ void wait_rows(const int* flags, int capacity, uint32_t epoch, int row) {
        const int lane = threadIdx.x % 32;
        const int first = row / LM;
        const int count = (min(M, row + BM) - 1) / LM - first + 1;
        const int jobs = count * (IndividualFlags ? CopyCtas : 1);
        for (int begin = CooperativeReady ? (threadIdx.x / 32) * 32 : 0;
             begin < jobs; begin += CooperativeReady ? Threads : 32) {
            const int job = begin + lane;
            unsigned pending;
            do {
                uint32_t value = epoch;
                if (job < jobs) {
                    const int source = first + (IndividualFlags ? job / CopyCtas : job);
                    const int producer = IndividualFlags ? job % CopyCtas : 0;
                    asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value)
                                 : "l"(flags + source * capacity * 32 + producer) : "memory");
                }
                pending = __ballot_sync(0xffffffffu, int32_t(value - epoch) < 0);
                if (pending)
                    asm volatile("ppu.nanosleep.u32 %0;" :: "r"(100));
            } while (pending);
        }
    }

    template <int Destinations, bool IncludeSelf, typename Peer>
    static __device__ void fanout(const uint16_t* source, int owner, const int64_t *peers,
                                  int64_t phase, int worker, Peer peer_at) {
        const int lane = threadIdx.x % 32;
        constexpr int Packs = LM * K * sizeof(E) / 512, WarpsPerCta = Threads / 32;
        const int first_pack = worker * WarpsPerCta + threadIdx.x / 32;
        for (int pack = first_pack; pack < Packs; pack += CopyCtas * WarpsPerCta) {
            if ((reinterpret_cast<uintptr_t>(source) & 511u) == 0) {
                const uint4 data = __ppu_global_load_bulk_volatile_b32x4(source + pack * 256);
#pragma unroll
                for (int step = 0; step < Destinations; ++step) {
                    const int peer = peer_at(step);
                    auto target = reinterpret_cast<uint32_t *>(peers[peer]) +
                        (phase + int64_t(owner) * LM * K) / 2 + pack * 128;
                    if (IncludeSelf && step == 0)
                        __ppu_global_store_bulk_volatile_b32x4(target, data);
                    else
                        __ppu_remote_store_bulk_volatile_b32x4(target, data);
                }
            } else {
                // A contiguous activation may start at a nonzero storage offset.
#pragma unroll
                for (int word = 0; word < 4; ++word) {
                    const int offset = pack * 128 + word * 32;
                    const uint32_t bits = uint32_t(source[2 * (offset + lane)]) |
                        (uint32_t(source[2 * (offset + lane) + 1]) << 16);
#pragma unroll
                    for (int step = 0; step < Destinations; ++step) {
                        const int peer = peer_at(step);
                        auto target = reinterpret_cast<uint32_t *>(peers[peer]) +
                            (phase + int64_t(owner) * LM * K) / 2 + offset;
                        if (IncludeSelf && step == 0)
                            target[lane] = bits;
                        else
                            __ppu_remote_store_bulk_b32(target, bits);
                    }
                }
            }
        }
    }

    __device__ void operator()(const Params &p, char *smem, float* partials = nullptr) {
        const auto peers = reinterpret_cast<const int64_t *>(p.state[0]);
        const auto flag_peers = reinterpret_cast<const int64_t *>(p.state[1]);
        const auto flags = reinterpret_cast<int *>(flag_peers[p.rank]);
        const int capacity = int(p.state[4]), tid = threadIdx.x, lane = tid % 32;
        const int count_offset = World * capacity * 32, done_offset = count_offset + kTinyBf16Counters;
        const int worker = int(blockIdx.x) - (Tiny ? Grid : Grid - CopyCtas);
        auto ticket = reinterpret_cast<uint64_t *>(p.state[2]) + blockIdx.x;
        auto shared_ticket = reinterpret_cast<volatile uint64_t *>(smem);
        if (tid == 0) {
            const uint64_t next = *ticket + 1;
            *ticket = next;
            *shared_ticket = next;
        }
        __syncthreads();
        const uint64_t iteration = *shared_ticket;
        const uint32_t epoch = uint32_t(iteration);
        const int64_t phase = int64_t((iteration - 1) & 1u) * M * K;

        const auto gathered = reinterpret_cast<const E *>(peers[p.rank]) + phase;
        const typename Mainloop::Params ml{gathered, static_cast<const E *>(p.weight), M, N, K, K, BMajorN ? N : K};
        const int index = int(blockIdx.x);
        const auto tile_row_at = [&](int tile) {
            if constexpr (TwoStage && LM % BM == 0)
                return TwoStageAgSchedule::row<LM, BM, BM>(tile / ColumnTiles, p.rank_order);
            else
                return RowTiles == 1 ? 0 : (tile / ColumnTiles) * BM;
        };
        const int row = tile_row_at(index);
        const int col = (RowTiles == 1 && Parts == 1 ? index : index % ColumnTiles) * BN;
        const int part = Parts == 1 ? 0 : int(blockIdx.x) / ColumnTiles;
        const int warp = __shfl_sync(0xffffffffu, tid / 32, 0);
        if constexpr (Tiny) {
            if (worker < 0)
                TinyMath::stage_weights(smem, p.weight, col, part);
        } else {
            Mainloop::issue_weight_prologue(smem, warp, ml, col);
        }

        // The preceding call to this plan has finished on the caller stream.
        if (blockIdx.x == 0 && iteration > 1 && tid < 32) {
            if (lane < World && lane != p.rank)
                publish(reinterpret_cast<int *>(flag_peers[lane]) + done_offset + p.rank * 32, epoch - 1);
            __syncwarp();
            drain_flags();
        }
        // Copy CTAs join after reader-grant acquisition below. Other CTAs
        // join after readiness, before any shared operand is consumed.
        if (worker >= 0) {
            if (iteration > 2 && tid < 32)
                wait_flags(flags + done_offset, 32, p.rank, epoch - 2);
            __syncthreads();
            if constexpr (TwoStage) {
                TwoStageAgSchedule::push<ResidentSerialAgGemm, K>(p, peers, flag_peers, phase, worker, epoch);
            } else {
                fanout<World, true>(static_cast<const uint16_t*>(p.input), p.rank, peers, phase, worker,
                                    [&](int step) { return (p.rank + step) % World; });
                drain_writes();
                __syncthreads();
                if (tid < 32) {
                    if constexpr (IndividualFlags) {
                        // Each producer releases its own word after all its writes
                        // drain. Consumers acquire every word for the current epoch.
                        if (lane < World)
                            publish(reinterpret_cast<int *>(flag_peers[lane]) + p.rank * capacity * 32 + worker, epoch);
                        __syncwarp();
                        drain_flags();
                    } else {
                        int last = 0;
                        if (lane == 0) {
                            auto count = reinterpret_cast<unsigned long long *>(flags + count_offset);
                            last = atomicAdd(count, 1ULL) + 1ULL == iteration * CopyCtas;
                        }
                        last = __shfl_sync(0xffffffffu, last, 0);
                        if (last) {
                            if (lane < World)
                                publish(reinterpret_cast<int *>(flag_peers[lane]) + p.rank * capacity * 32, epoch);
                            __syncwarp();
                            drain_flags();
                        }
                    }
                }
            }
            if constexpr (Tiny)
                return;
        }

        if constexpr (PersistentGrid == 0) {
            if (CooperativeReady || tid < 32)
                wait_rows(flags, capacity, epoch, row);
            __syncthreads();
        }

        if constexpr (Tiny) {
            // Individual producer flags leave the aggregate counter line
            // available for this plan's split-K tile completions.
            auto* completed = reinterpret_cast<unsigned*>(flags + count_offset);
            TinyMath::run(smem, gathered, static_cast<E*>(p.output), col, warp, lane, part, partials, completed);
        } else {
            auto run_tile = [&](int tile_row, int tile_col) {
                const int warp_mn = warp % Native::kWarpsMN, warp_k = warp / Native::kWarpsMN;
                const int warp_row = warp_mn / Native::kWarpsN, warp_col = warp_mn % Native::kWarpsN;
                float acc[Native::kMmasPerWarpM][Native::kMmasPerWarpN][8] = {};
                Mainloop::issue_prologue_stage0(smem, warp, ml, tile_row, tile_col);
                Mainloop::run(ml, smem, warp, warp_row, warp_col, warp_k, tile_row, tile_col, acc);
                // Output stores consume registers. A persistent next tile
                // joins every reader before reusing shared memory below.
                Native::WarpKReduce::template run<false>(
                    acc, reinterpret_cast<float *>(smem), warp_mn, warp_k, lane);
                if constexpr (VectorStore) {
                    if (warp_k == 0)
                        Native::Epilogue::template store_vector<M % BM != 0, N % BN != 0>(
                            tile_row + warp_row * WM, tile_col + warp_col * WN, lane,
                            static_cast<E*>(p.output), N, acc, M, N);
                } else if (warp_k == 0) {
                    if ((reinterpret_cast<uintptr_t>(p.output) & 3u) == 0) {
                        Native::Epilogue::store(tile_row, tile_col, warp_row, warp_col, lane, static_cast<E*>(p.output), N, M, N, acc);
                    } else {
                        using ScalarEpilogue = epilogue::Epilogue<E, typename Native::Epilogue::CLayout,
                                                                  WM, WN, N % BN == 0, false>;
                        ScalarEpilogue::store(tile_row, tile_col, warp_row, warp_col, lane, static_cast<E*>(p.output), N, M, N, acc);
                    }
                }
            };
            if constexpr (PersistentGrid == 0) {
                run_tile(row, col);
            } else {
                for (int tile = index; tile < RowTiles * ColumnTiles; tile += Grid) {
                    const int next_row = tile_row_at(tile);
                    const int next_col = (tile % ColumnTiles) * BN;
                    if (tile != index) {
                        // Join all consumers before the next prologue reuses
                        // the shared stages, including arbitrary K tails.
                        __syncthreads();
                        Mainloop::issue_weight_prologue(smem, warp, ml, next_col);
                    }
                    if (CooperativeReady || tid < 32)
                        wait_rows(flags, capacity, epoch, next_row);
                    __syncthreads();
                    run_tile(next_row, next_col);
                }
            }
        }
    }
};

#endif
} // namespace deep_gemm::gemm_comm
