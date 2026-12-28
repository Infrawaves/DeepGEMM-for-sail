#pragma once

// Included from the tail of the kernel header (e.g. fp4_gemm_cutlass3.cuh).
// Requires: m16n16 MMA atom, bf16 output, fp32 accumulator. Type-agnostic (FP4/INT8/BF16/FP8).

namespace cutlass::epilogue::collective {

using namespace cute;

// Store D in natural column order using the B/SFB permutation from common_preprocess.hpp.
// N selects the offline layout. The tile shape determines which stores can be paired.
template <class BaseEpilogue_>
struct CollectiveEpilogueNoTsmBSwizzled {
  using Base = BaseEpilogue_;
  using Params = typename Base::Params;
  using Arguments = typename Base::Arguments;
  using SharedStorage = typename Base::SharedStorage;
  using TensorStorage = typename Base::TensorStorage;
  using DispatchPolicy = typename Base::DispatchPolicy;
  using EpilogueSchedule = typename Base::EpilogueSchedule;
  using ThreadEpilogueOp = typename Base::ThreadEpilogueOp;
  using ElementOutput = typename Base::ElementOutput;
  using FragmentAccumulator = typename Base::FragmentAccumulator;
  using ElementAccumulator = typename Base::ElementAccumulator;
  using ElementCompute = typename Base::ElementCompute;
  using ElementScalar = typename Base::ElementScalar;
  using ElementC = typename Base::ElementC;
  using StrideC = typename Base::StrideC;
  using ElementD = typename Base::ElementD;
  using StrideD = typename Base::StrideD;
  using GmemTiledCopyC = typename Base::GmemTiledCopyC;
  using GmemTiledCopyD = typename Base::GmemTiledCopyD;

  static constexpr bool kIsAlignedN = Base::kIsAlignedN;
  static constexpr size_t SharedStorageSize = 0;

  CUTLASS_HOST_DEVICE
  CollectiveEpilogueNoTsmBSwizzled(Params const& params, SharedStorage const& = SharedStorage())
      : params_(params), epilogue_op_(params.thread) {}

  template<
    class ProblemShapeMNKL,
    class BlockShapeMNK,
    class BlockCoordMNKL,
    class FrgEngine, class FrgLayout,
    class TiledMma,
    class ResidueMNK
  >
  CUTLASS_DEVICE void
  operator()(
      ProblemShapeMNKL problem_shape_mnkl,
      BlockShapeMNK blk_shape_MNK,
      BlockCoordMNKL blk_coord_mnkl,
      cute::Tensor<FrgEngine, FrgLayout> const& accumulators,
      TiledMma tiled_mma,
      ResidueMNK residue_mnk,
      int thread_idx,
      [[maybe_unused]] char* smem_buf)
  {
    using X = Underscore;

    static_assert(cute::rank(ProblemShapeMNKL{}) == 4, "ProblemShapeMNKL must be rank 4");
    static_assert(is_static<BlockShapeMNK>::value, "ThreadBlock tile shape must be static");
    static_assert(cute::rank(BlockShapeMNK{}) == 3, "BlockShapeMNK must be rank 3");
    static_assert(cute::rank(BlockCoordMNKL{}) == 4, "BlockCoordMNKL must be rank 4");

    auto M = get<0>(problem_shape_mnkl);
    auto N = get<1>(problem_shape_mnkl);
    auto L = get<3>(problem_shape_mnkl);

    auto stride_d = detail::get_epilogue_stride<DispatchPolicy>(params_.dD);
    Tensor mD_mnl = make_tensor(make_gmem_ptr(params_.ptr_D), make_shape(M, N, L), stride_d);
    Tensor gD_mnl = local_tile(mD_mnl, blk_shape_MNK, make_coord(_, _, _), Step<_1, _1, X>{});

    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord_mnkl;
    Tensor gD = gD_mnl(_, _, m_coord, n_coord, l_coord);

    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto cD = make_identity_tensor(make_shape(unwrap(shape<0>(gD)), unwrap(shape<1>(gD))));
    Tensor tCcD = thr_mma.partition_C(cD);
    static_assert(size<2>(shape<0>(decltype(tCcD){})) == 2,
                  "B-swizzle epilogue requires 16-col MMA atoms (MMA_N=2, i.e. m16n16)");

    constexpr int BlockN = size<1>(BlockShapeMNK{});
    constexpr int kAtomsN = decltype(size<2>(tCcD))::value;
    // Two N warps span 2 * 16 columns per atom iteration. With full 64-column
    // groups, consecutive iterations of a warp own atoms 0/2 or 1/3.
    constexpr bool kPairAtoms = BlockN % 64 == 0 && BlockN == 32 * kAtomsN && kIsAlignedN;
    const int lane_in_quad = thread_idx % 4;
    const int valid_m = get<0>(residue_mnk);
    const int valid_n = get<1>(residue_mnk);

    CUTLASS_PRAGMA_UNROLL
    for (int warp_m = 0; warp_m < size<1>(tCcD); ++warp_m) {
      CUTLASS_PRAGMA_UNROLL
      for (int mma_m = 0; mma_m < size<1>(shape<0>(tCcD)); ++mma_m) {
        const int row = get<0>(tCcD(make_coord(Int<0>{}, mma_m, Int<0>{}), warp_m, Int<0>{}));
        if (row >= valid_m) continue;
        // Each half of the atom contributes two BF16 values to the lane's b64 word.
        auto convert_atom = [&](int warp_n) __attribute__((always_inline)) {
          FragmentAccumulator f0 = *reinterpret_cast<const FragmentAccumulator*>(
              accumulators(make_coord(_, mma_m, Int<0>{}), warp_m, warp_n).data());
          FragmentAccumulator f1 = *reinterpret_cast<const FragmentAccumulator*>(
              accumulators(make_coord(_, mma_m, Int<1>{}), warp_m, warp_n).data());
          alignas(8) typename Base::VectorType converted[2] = {epilogue_op_(f0), epilogue_op_(f1)};
          return *reinterpret_cast<const uint2*>(converted);
        };

        if constexpr (kPairAtoms) {
          const int kc0 = get<1>(tCcD(make_coord(Int<0>{}, mma_m, Int<0>{}), warp_m, Int<0>{}));
          // Bit 4 selects the warp's 32-column half. Each lane of the quad writes eight columns.
          auto* dst = &gD(row, (kc0 & 16) * 2 + 8 * lane_in_quad);
          CUTLASS_PRAGMA_UNROLL
          for (int warp_n = 0; warp_n < kAtomsN; warp_n += 2) {
            const uint2 lo = convert_atom(warp_n);
            const uint2 hi = convert_atom(warp_n + 1);
            // Advancing warp_n by two moves to the next 64-column group.
            auto* ptr = dst + warp_n * 32;
            // The API guarantees only 8-byte alignment for a sliced output.
            if (reinterpret_cast<uintptr_t>(params_.ptr_D) % 16 == 0) {
              *reinterpret_cast<int4*>(ptr) = make_int4(lo.x, lo.y, hi.x, hi.y);
            } else {
              reinterpret_cast<uint2*>(ptr)[0] = lo;
              reinterpret_cast<uint2*>(ptr)[1] = hi;
            }
          }
        } else {
          // Narrow tiles can split a 64-column group across CTAs. Use the global atom
          // even for b64 stores, since B and SFB were packed before tile selection.
          const int global_row = m_coord * size<0>(BlockShapeMNK{}) + row;
          CUTLASS_PRAGMA_UNROLL
          for (int warp_n = 0; warp_n < kAtomsN; ++warp_n) {
            const int kc = get<1>(tCcD(make_coord(Int<0>{}, mma_m, Int<0>{}), warp_m, warp_n));
            if constexpr (!kIsAlignedN) {
              if (kc >= valid_n) continue;
            }
            const int atom = n_coord * BlockN + (kc & ~15);
            // Within a group, bit 4 selects the 32-column half and bit 5 selects
            // the low or high four columns of the lane's eight. The 16-column
            // layout instead assigns four consecutive columns to each lane.
            const int col = N % 64 == 0
                ? (atom & ~63) + 2 * (atom & 16) + (atom & 32) / 8 + 8 * lane_in_quad
                : atom + 4 * lane_in_quad;
            *reinterpret_cast<uint2*>(&mD_mnl(global_row, col, l_coord)) = convert_atom(warp_n);
          }
        }
      }
    }
  }

private:
  Params params_;
  ThreadEpilogueOp epilogue_op_;
};

} // namespace cutlass::epilogue::collective
