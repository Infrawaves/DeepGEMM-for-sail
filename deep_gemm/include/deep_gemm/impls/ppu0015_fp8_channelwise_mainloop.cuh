#pragma once

#include <deep_gemm/impls/ppu0015_int8_densegemm_cutlass3.cuh>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

namespace cutlass::gemm {
using namespace cute;

// Accumulate short FP8 segments and fold each into FP32. Count whole
// tiles when the segment boundary coincides with a tile boundary.
template <bool Enable = true, bool Tile = true, bool Group = false> struct Fp8Promotion {
    static constexpr bool Enabled = Enable, ByTile = Tile, InGroups = Group;
    static constexpr int Interval = 512;
};

struct Fp8ChannelwisePolicy {
    static constexpr int M = 0, K = 0, ScaleRowStride = 0;
    static constexpr bool StaticTiles = false, SplitPrologue = false;
    static __device__ __forceinline__ void sync() { __syncthreads(); }
    template <class Ready>
    static __device__ __forceinline__ void wait(const Ready&, int, int) {}
};

template <int Stages_, typename Schedule_ = KernelAiuMultistage, bool DenseS2Opt_ = false,
          class Promotion = Fp8Promotion<>, class Policy = Fp8ChannelwisePolicy>
struct Fp8ChannelwiseMainloop : MainloopPPUAiuA8W8<Stages_, Schedule_, DenseS2Opt_> {
    constexpr static int Stages = Stages_;
    using ArchTag = arch::PPU0015;
    using Schedule = Schedule_;
    using ClusterShape = Shape<_1, _1, _1>;
    static constexpr bool DenseS2Opt = DenseS2Opt_;
};

// A tile spanning CP shards cannot use a single row stride. Map each
// packed BF16 pair to (local row, rank) with the native output conversion.
template <int CPSize, class Base, bool ScalarStore = false> struct Fp8InterleavedEpilogue : Base {
    const typename Base::Params& params;

    CUTLASS_DEVICE Fp8InterleavedEpilogue(const typename Base::Params& params,
                                         const typename Base::SharedStorage& storage) : Base(params, storage), params(params) {}

    template <class Problem, class Tile, class Coord, class Acc, class Mma, class Residue>
    CUTLASS_DEVICE void operator()(const Problem& problem, const Tile& blk_shape, const Coord& block,
                                   const Acc& accumulators, const Mma& tiled_mma, const Residue&,
                                   int thread_idx, char*) {
        using namespace cute;
        const int M = get<0>(problem), N = get<1>(problem);
        const int rows = M / CPSize;
        const auto m_block_idx = get<0>(block), n_block_idx = get<1>(block);
        auto coords = tiled_mma.get_thread_slice(thread_idx).partition_C(
            make_identity_tensor(take<0, 2>(blk_shape)));
        using Fragment = typename Base::FragmentAccumulator;
        typename Base::ThreadEpilogueOp convert(params.thread);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(accumulators); i += Base::kOutputAlignment) {
            const int r = m_block_idx * size<0>(blk_shape) + get<0>(coords(i));
            const int c = n_block_idx * size<1>(blk_shape) + get<1>(coords(i));
            if (r < M && c < N) {
                const int row = (r % rows) * CPSize + r / rows;
                auto pair = convert(*reinterpret_cast<const Fragment*>(&accumulators(i)));
                auto dst = params.ptr_D + int64_t(row) * N + c;
                if constexpr (ScalarStore) {
                    dst[0] = pair[0];
                    dst[1] = pair[1];
                } else {
                    *reinterpret_cast<decltype(pair)*>(dst) = pair;
                }
            }
        }
    }
};

template <int CPSize, class Base, bool ScalarStore>
inline constexpr int kernel::kOutputCPSize<Fp8InterleavedEpilogue<CPSize, Base, ScalarStore>> = CPSize;

} // namespace cutlass::gemm

namespace cutlass::gemm::collective {
using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class Promotion, class Policy, typename Arch_, int Stages, class KernelSchedule, bool DenseS2Opt,
          class TileShape_, class ElementA_, class StrideA_, class ElementB_, class StrideB_, class TiledMma_,
          class GmemTiledCopyA_, class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_, class GmemTiledCopyB_,
          class SmemLayoutAtomB_, class SmemCopyAtomB_, class TransformB_>
struct CollectiveMma<Arch_, Fp8ChannelwiseMainloop<Stages, KernelSchedule, DenseS2Opt, Promotion, Policy>, TileShape_,
                     ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_,
                     SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_>
    : public CollectiveMma<Arch_, MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt>, TileShape_, ElementA_,
                           StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_,
                           TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
    using Base =
        CollectiveMma<Arch_, MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt>, TileShape_, ElementA_, StrideA_,
                      ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
                      GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_>;

    //
    // Type Aliases
    //
    using DispatchPolicy = Fp8ChannelwiseMainloop<Stages, KernelSchedule, DenseS2Opt, Promotion, Policy>;
    using TileShape = TileShape_;
    using ElementA = ElementA_;
    using StrideA = StrideA_;
    using ElementB = ElementB_;
    using StrideB = StrideB_;
    using TiledMma = TiledMma_;
    using ElementAccumulator = typename TiledMma::ValTypeC;
    using GmemTiledCopyA = GmemTiledCopyA_;
    using GmemTiledCopyB = GmemTiledCopyB_;
    using SmemLayoutAtomA = SmemLayoutAtomA_;
    using SmemLayoutAtomB = SmemLayoutAtomB_;
    using SmemCopyAtomA = SmemCopyAtomA_;
    using SmemCopyAtomB = SmemCopyAtomB_;
    using TransformA = TransformA_;
    using TransformB = TransformB_;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using ElementScale = float;

    static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
    static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");
    static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");

    static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
    static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");
    static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");

    using SmemLayoutA = decltype(tile_to_shape(
        SmemLayoutAtomA{}, make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
    using SmemLayoutB = decltype(tile_to_shape(
        SmemLayoutAtomB{}, make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

    // tile256x256 && !NT trans, use sigle warp to issue AIU LOAD
    static constexpr int WARP_NUM = cute::size(TiledMma{}) / 32;
    static constexpr bool SplitAIU = (size<0>(TileShape{}) != 256 || size<1>(TileShape{}) != 256 ||
                                      (is_same_v<StrideA, cutlass::detail::TagToStrideA_t<layout::ColumnMajor>> &&
                                       is_same_v<StrideB, cutlass::detail::TagToStrideB_t<layout::RowMajor>>)) &&
                                     WARP_NUM >= 2;

    constexpr static uint32_t CTA_M = shape<0>(TileShape{});
    constexpr static uint32_t CTA_N = shape<1>(TileShape{});
    constexpr static uint32_t CTA_K = shape<2>(TileShape{});

    // AIU N-consolidation: merge K-direction AIU loads into one instruction
    static constexpr int AIU_CUBE_W = 128;                // 128 int8 elements = 128 bytes per AIU slab
    static constexpr int AIU_CUBE_N = CTA_K / AIU_CUBE_W; // Number of K-slabs to consolidate

    // b32x4 is not avaliable for nopad interface, as the scale is not 16 byte alinged
    // maybe b32x4 has better perf for the other interface
    using ScaleCopyAtomWidth = cute::uint32_t;
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
    constexpr static uint32_t ScaleGranularity = sizeof(ScaleCopyAtomWidth) / sizeof(float);
    static constexpr int ScaleMsPerThread =
        cute::ceil_div(size<0>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});
    static constexpr int ScaleNsPerThread =
        cute::ceil_div(size<1>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});

    static constexpr int MmaTileM = TiledMma().template tile_size_mnk<0>();
    static constexpr int MmaTileN = TiledMma().template tile_size_mnk<1>();

    // ScaleA
    using GmemTiledCopyScaleA = decltype(make_tiled_copy(
        Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
        Layout<Shape<Int<CTA_M / ScaleMsPerThread>, _1>>{}, Layout<Shape<Int<ScaleMsPerThread>, _1>>{}));

    // ScaleB
    using GmemTiledCopyScaleB = decltype(make_tiled_copy(
        Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
        Layout<Shape<Int<CTA_N / ScaleNsPerThread>, _1>>{}, Layout<Shape<Int<ScaleNsPerThread>, _1>>{}));

    using SmemLayoutAtomScale = Layout<Shape<Int<ScaleGranularity>, _1>>;
    using SmemLayoutScaleA = decltype(tile_to_shape(
        SmemLayoutAtomScale{}, make_shape(Int<CTA_M>{}, Int<1>{}, Int<1>{}))); // assert CTA_SCALE_K = 1, gs >= cta_k
    using SmemLayoutScaleB = decltype(tile_to_shape(
        SmemLayoutAtomScale{}, make_shape(Int<CTA_N>{}, Int<1>{}, Int<1>{}))); // assert CTA_SCALE_K = 1, gs >= cta_k

    using StrideScale = cute::Stride<_1, int64_t, int64_t>;

    static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

    using typename Base::SharedStorage;

    using typename Base::Arguments;

    // Device side kernel params
    using Params = Arguments;

    // Copy descriptors are initialized on device rather than passed through Params.
    // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
    // The inherited constructor initializes these descriptors. Reuse its
    // storage as well; shadowing it would leave the derived copies uninitialized.
    using Base::gmem_tiled_copy_A;
    using Base::gmem_tiled_copy_B;
    using Base::gmem_tiled_copy_scaleA;
    using Base::gmem_tiled_copy_scaleB;
    //
    // Methods
    //

    using Base::CollectiveMma;

    template <class ProblemShape_MNKL, class BlockCoord_MNKL>
    CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const &problem_shape_MNKL, BlockCoord_MNKL const &blk_coord_mnkl,
                                  Params const &params, int M, int offset_m, int64_t offset_b, ElementA const *ptr_A,
                                  ElementB const *ptr_B) {
        auto [_M, N, K, L] = problem_shape_MNKL;
        auto [m_coord, n_coord, _, l_coord] = blk_coord_mnkl;
        // load init A
        Tensor mA_mkl = make_tensor(make_gmem_ptr(ptr_A), make_shape(M, K, L), params.dA);         // (m,k,l)
        Tensor mA_mk = make_mix_tensor_like(mA_mkl(_, _, l_coord));                                // (m,k)
        Tensor gA = local_tile(mA_mk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<_1, X, _1>{}); // (BLK_M,BLK_K,k)

        // load init B
        Tensor mB_nkl = make_tensor(make_gmem_ptr(ptr_B), make_shape(N, K, L), params.dB);         //(n,k,l)
        Tensor mB_nk = make_mix_tensor_like(mB_nkl(_, _, l_coord));                                // (n,k)
        Tensor gB = local_tile(mB_nk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<X, _1, _1>{}); // (BLK_N,BLK_K,k)

        // // load init scale A/B
        Tensor mSFA_mk = [&] {
            if constexpr (Policy::ScaleRowStride) {
                constexpr int ScaleRowStride = Policy::ScaleRowStride;
                return make_tensor(make_gmem_ptr(params.ptr_scale_A + offset_m * ScaleRowStride), make_shape(M, 1),
                                   make_stride(Int<ScaleRowStride>{}, _1{}));
            } else {
                return make_tensor(make_gmem_ptr(params.ptr_scale_A + offset_m), make_shape(M, 1));
            }
        }();
        auto sfa_shape = make_shape(Int<CTA_M>{}, Int<1>{});
        Tensor gSFA = local_tile(mSFA_mk, sfa_shape, make_coord(m_coord, _)); // (BLK_N, 1, scale_k)
        Tensor iSFA_mk = make_identity_tensor(sfa_shape);
        Tensor cSFA = local_tile(iSFA_mk, sfa_shape, make_coord(m_coord, _));

        Tensor mSFB_nk =
            make_tensor(make_gmem_ptr(params.ptr_scale_B + offset_b / K), make_shape(N, 1)); // (n,scale_k,l)
        auto sfb_shape = make_shape(Int<CTA_N>{}, Int<1>{});
        Tensor gSFB = local_tile(mSFB_nk, sfb_shape, make_coord(n_coord, _)); // (BLK_N, 1, scale_k)
        Tensor iSFB_nk = make_identity_tensor(sfb_shape);
        Tensor cSFB = local_tile(iSFB_nk, sfb_shape, make_coord(n_coord, _));

        return cute::make_tuple(gA, gB, cute::make_tuple(gSFA, cSFA), cute::make_tuple(gSFB, cSFB));
    }

    using Base::to_underlying_arguments;

    using Base::get_workspace_size;

    using Base::initialize_workspace;

    // Return the number of next-tile A groups issued by warp 0. With four
    // stages and A ready on the second probe, the commit order is:
    //
    //    current tile drain             next tile prologue
    //    scales | B0 | B1+A0 | B2+A1    A2 | A3+B3
    //
    // The indices are K steps. A0 and B0 use the same ring slot even
    // when issued in different groups. The old scale slot holds A3+B3.
    template <class... Ts, class FrgTensorD, class FrgTensorC, class KTileIterator, class ResidueMNK,
              class Readiness = cute::tuple<>, class NextInputs = decltype(nullptr), class Store = decltype(nullptr)>
    CUTLASS_DEVICE int operator()(FrgTensorD &accum, cute::tuple<Ts...> const &load_inputs,
                                  FrgTensorC const &src_accum, KTileIterator k_tile_iter, int k_tile_count,
                                  ResidueMNK residue_mnk, int thread_idx, char *smem_buf, Readiness const &ready = {},
                                  int row0 = 0, NextInputs const &next_inputs = nullptr, int phase = 0,
                                  bool first = true, int prefetched_a = 0, int next_row = -1, Store store = nullptr) {
        using namespace cute;
        constexpr bool PrefetchNext = !cute::is_same_v<NextInputs, decltype(nullptr)>;
        constexpr bool VectorStore = !cute::is_same_v<Store, decltype(nullptr)>;
        int next_a_count = 0;

        static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
        static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
        static_assert(rank(SmemLayoutA{}) == 3, "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
        static_assert(rank(SmemLayoutB{}) == 3, "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

        int warp_idx = canonical_warp_idx_sync();

        Tensor gA = get<0>(load_inputs);
        Tensor gB = get<1>(load_inputs);

        // Construct shared memory tiles
        SharedStorage &storage = *reinterpret_cast<SharedStorage *>(smem_buf);
        Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
        Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

        CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                   // BLK_M
        CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                   // BLK_K
        CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                   // BLK_N
        CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                   // BLK_K
        CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                   // BLK_K
        CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA)); // PIPE
        CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB)); // PIPE

        // Partition the copying of A and B tiles across the threads
        auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
        auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

        Tensor tAgA = gmem_thr_copy_A.partition_S(gA); // (ACPY,ACPY_M,ACPY_K,k)
        Tensor tAsA = gmem_thr_copy_A.partition_D(sA); // (ACPY,ACPY_M,ACPY_K,PIPE)
        Tensor tBgB = gmem_thr_copy_B.partition_S(gB); // (BCPY,BCPY_N,BCPY_K,k)
        Tensor tBsB = gmem_thr_copy_B.partition_D(sB); // (BCPY,BCPY_N,BCPY_K,PIPE)

        Tensor gSFA = get<2, 0>(load_inputs);
        Tensor gSFB = get<3, 0>(load_inputs);
        Tensor cSFA = get<2, 1>(load_inputs);
        Tensor cSFB = get<3, 1>(load_inputs);

        constexpr int FixedKTiles = Policy::StaticTiles ? Policy::K / CTA_K : 0;
        constexpr bool FullKTiles =
            Policy::StaticTiles && !DenseS2Opt && Policy::K % CTA_K == 0;
        constexpr bool UnrollShortK = FullKTiles && Policy::K == 512 && FixedKTiles >= 2 && FixedKTiles <= 8 &&
                                      CTA_M >= 128 && CTA_N >= 128 && CTA_N <= 384;
        constexpr bool FixedRefill =
            FullKTiles && Policy::M >= 32 * CTA_M && Policy::K > 2048 && Policy::K <= 4096 && FixedKTiles > DispatchPolicy::Stages;
        if constexpr (FixedRefill || UnrollShortK)
            k_tile_count = FixedKTiles;
        int last_stage = (phase + k_tile_count) % DispatchPolicy::Stages;
        ElementScale *scale_a_smem_ptr = reinterpret_cast<ElementScale *>(tAsA(_, _, _, last_stage).data().get());
        ElementScale *scale_b_smem_ptr = reinterpret_cast<ElementScale *>(tBsB(_, _, _, last_stage).data().get());
        Tensor sSA = make_tensor(make_smem_ptr(scale_a_smem_ptr), SmemLayoutScaleA{});
        Tensor sSB = make_tensor(make_smem_ptr(scale_b_smem_ptr), SmemLayoutScaleB{});

        auto gmem_thr_copy_scaleA = gmem_tiled_copy_scaleA.get_slice(thread_idx);
        auto gmem_thr_copy_scaleB = gmem_tiled_copy_scaleB.get_slice(thread_idx);

        Tensor tSgSA = gmem_thr_copy_scaleA.partition_S(gSFA);
        Tensor tSsSA = gmem_thr_copy_scaleA.partition_D(sSA);
        Tensor tSFAcSFA = gmem_thr_copy_scaleA.partition_S(cSFA);

        Tensor tSgSB = gmem_thr_copy_scaleB.partition_S(gSFB);
        Tensor tSsSB = gmem_thr_copy_scaleB.partition_D(sSB);
        Tensor tSFBcSFB = gmem_thr_copy_scaleB.partition_S(cSFB);

        Tensor tSpSA = make_tensor<bool>(shape(tSsSA));
        Tensor tSpSB = make_tensor<bool>(shape(tSsSB));
        for (int i = 0; i < size(tSpSA); ++i) {
            tSpSA(i) = get<0>(tSFAcSFA(i)) < get<0>(residue_mnk);
        }
        for (int i = 0; i < size(tSpSB); ++i) {
            tSpSB(i) = get<0>(tSFBcSFB(i)) < get<1>(residue_mnk);
        }
        bool scaleCopySendDone = false;

        // B can prefetch while A waits. The first CTA barrier orders subsequent scale reads.
        if constexpr (PrefetchNext) {
            if (warp_idx == 0 && !prefetched_a)
                ready.wait_producer(row0, CTA_M);
        } else {
            Policy::wait(ready, row0, warp_idx);
        }
        constexpr bool SplitInitialAIU = SplitAIU || (Policy::SplitPrologue && WARP_NUM >= 2);
        CUTLASS_PRAGMA_UNROLL
        for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages; ++k_pipe) {
            const int dest = (phase + k_pipe) % DispatchPolicy::Stages;
            if (!PrefetchNext || first || k_pipe == DispatchPolicy::Stages - 1) {
                if (k_tile_count > 0) {
                    copy_aiu<SplitInitialAIU>(gmem_tiled_copy_A, tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, dest),
                                              gmem_tiled_copy_B, tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, dest),
                                              warp_idx);
                }
                cp_async_fence();
            } else if (warp_idx == 0 && k_pipe >= prefetched_a) {
                // B already has S-1 groups. Complete A in K order so wait_group<S-1>
                // retires A[0] even when its first successful probe was late.
                copy(gmem_tiled_copy_A, tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, dest));
                cp_async_fence();
            }
            --k_tile_count;
            ++k_tile_iter;
        }

        //
        // MMA Atom partitioning
        //

        // Tile MMA compute thread partitions and allocate accumulators
        TiledMma tiled_mma;
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0)); // (MMA,MMA_M,MMA_K)
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0)); // (MMA,MMA_N,MMA_K)

        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));     // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum)); // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));     // MMA_N
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum)); // MMA_N
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));      // MMA_K

        //
        // Copy Atom retiling
        //

        auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
        Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA)); // (CPY,CPY_M,CPY_K,PIPE)
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);              // (CPY,CPY_M,CPY_K)
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));      // CPY_M
        CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));      // CPY_K

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
        Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB)); // (CPY,CPY_N,CPY_K,PIPE)
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);              // (CPY,CPY_N,CPY_K)
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));      // CPY_N
        CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));      // CPY_K

        Tensor mma_acc = make_fragment_like<ElementAccumulator>(accum);
        clear(mma_acc);

        // Keep long FP8 dot products in short MMA segments, then combine their
        // partial sums with FP32 vector additions before applying row scales.
        constexpr bool kPromoteFp8 = Promotion::Enabled && cute::is_same_v<ElementA, cutlass::float_e4m3_t>;
        constexpr int kPromotionAtoms = Promotion::Interval / size<2>(typename TiledMma::AtomShape_MNK{});
        constexpr int kAtomsPerTile = CUTE_STATIC_V(size<2>(tCrA));
        constexpr bool kPromoteByTile = Promotion::ByTile && kPromoteFp8 && kPromotionAtoms % kAtomsPerTile == 0;
        constexpr bool kPromoteInGroups = Promotion::InGroups && kPromoteByTile;
        Tensor promoted_acc = make_fragment_like<ElementAccumulator>(accum);
        if constexpr (kPromoteFp8) {
            clear(promoted_acc);
        }
        int promotion_steps = 0;
        const auto promote = [&] {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(mma_acc); ++i) {
                promoted_acc(i) += mma_acc(i);
                mma_acc(i) = ElementAccumulator(0);
            }
            promotion_steps = 0;
        };

        // scale A/B
        using SmemCopyLayoutScaleB =
            decltype(tile_to_shape(Layout<Shape<_1, Int<ScaleNsPerThread>>>{},
                                   make_shape(Int<1>{}, Int<CTA_N>{}, Int<DispatchPolicy::Stages>{})));
        Tensor sSB_copy = make_tensor(sSB.data(), SmemCopyLayoutScaleB{});
        Tensor tCrSA = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSA(_, _, Int<0>{})));
        Tensor tCrSB = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSB_copy(_, _, Int<0>{})));

        using SmemCopyAtomScale =
            Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<cutlass::sizeof_bits<ElementScale>::value>,
                      ElementScale>;
        auto smem_tiled_copy_ScaleA = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
        // When WarpOnK > 1, K>0 warps must read the same scale factor positions as K=0 warps
        // because scale factors only have MN dimensions (no K dimension).
        // The tiled_copy_C thread layout includes WarpOnK, causing K>0 threads to map to
        // out-of-range SMEM positions. Remap thread_idx to strip the K-warp contribution.
        constexpr int kThreadsPerMN_scale =
            CUTE_STATIC_V(size(TiledMma{})) / CUTE_STATIC_V(size<3>(typename TiledMma::ThrLayoutVMNK{}));
        int thread_idx_for_scale = thread_idx % kThreadsPerMN_scale;
        auto smem_thr_copy_ScaleA = smem_tiled_copy_ScaleA.get_thread_slice(thread_idx_for_scale);
        Tensor tCsSA = smem_thr_copy_ScaleA.partition_S(sSA);
        Tensor tCrSA_copy_view = smem_thr_copy_ScaleA.retile_D(tCrSA);

        auto smem_tiled_copy_ScaleB = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
        auto smem_thr_copy_ScaleB = smem_tiled_copy_ScaleB.get_thread_slice(thread_idx_for_scale);
        Tensor tCsSB = smem_thr_copy_ScaleB.partition_S(sSB_copy);
        Tensor tCrSB_copy_view = smem_thr_copy_ScaleB.retile_D(tCrSB);

        //
        // PIPELINED MAIN LOOP
        //

        // Current pipe index in smem to read from
        int smem_pipe_read = phase;
        // Current pipe index in smem to write to
        int smem_pipe_write = phase;

        Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read);
        Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);
        Tensor tCsSA_p = tCsSA(_, _, _, 0);
        Tensor tCsSB_p = tCsSB(_, _, _, 0);

        // Size of the register pipeline
        auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
        auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

        // PREFETCH register pipeline
        if (K_BLOCK_MAX > 1) {
            // Wait until our first prefetched tile is loaded in
            cp_async_wait<DispatchPolicy::Stages - 1>();
            Policy::sync();

            // Prefetch the first rmem from the first k-tile
            copy(smem_tiled_copy_A, tCsA_p(_, _, Int<0>{}), tCrA_copy_view(_, _, Int<0>{}));
            copy(smem_tiled_copy_B, tCsB_p(_, _, Int<0>{}), tCrB_copy_view(_, _, Int<0>{}));
        }

        enum class PipelineCopy { Native, Operands, Scales, Empty };
        auto process_kblock_iterations = [&](int k_block, auto action) {
            constexpr PipelineCopy Copy = decltype(action)::value;
            if (k_block == K_BLOCK_MAX - 1) {
                if constexpr (DenseS2Opt && DispatchPolicy::Stages == 2) {
                    cp_async_wait<1>();
                    Policy::sync();
                }
                // Slice the smem_pipe_read smem
                tCsA_p = tCsA(_, _, _, smem_pipe_read);
                tCsB_p = tCsB(_, _, _, smem_pipe_read);
            }

            // Load A, B shmem->regs for k_block+1
            auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX; // static
            copy(smem_tiled_copy_A, tCsA_p(_, _, k_block_next), tCrA_copy_view(_, _, k_block_next));
            copy(smem_tiled_copy_B, tCsB_p(_, _, k_block_next), tCrB_copy_view(_, _, k_block_next));

            CUTLASS_PRAGMA_UNROLL
            for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
                auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
                // Transform before compute
                cute::transform(tCrA(_, _, atom_idx), TransformA{});
                cute::transform(tCrB(_, _, atom_idx), TransformB{});
                // gemm for one tiled_mma atom on K
                cute::gemm(tiled_mma, mma_acc, tCrA(_, _, atom_idx), tCrB(_, _, atom_idx), mma_acc);
                if constexpr (kPromoteFp8 && !kPromoteByTile) {
                    if (++promotion_steps == kPromotionAtoms)
                        promote();
                }
            }

            if constexpr (kPromoteByTile && !kPromoteInGroups) {
                // A tile boundary coincides with each 512-element promotion boundary.
                if (k_block == K_BLOCK_MAX - 1 && ++promotion_steps == kPromotionAtoms / kAtomsPerTile)
                    promote();
            }

            // Copy gmem to smem after computing gemm on each k-pipe
            if (k_block == K_BLOCK_MAX - 2) {

                // Commit the smem for smem_pipe_read
                if constexpr (DenseS2Opt) {
                    if constexpr (DispatchPolicy::Stages > 2) {
                        cp_async_wait<DispatchPolicy::Stages - 2>();
                        Policy::sync();
                    } else {
                        Policy::sync();
                    }
                } else {
                    cp_async_wait<DispatchPolicy::Stages - 2>();
                    Policy::sync();
                }

                const bool load_operands =
                    Copy == PipelineCopy::Native ? k_tile_count > 0 : Copy == PipelineCopy::Operands;
                const bool load_scales =
                    Copy == PipelineCopy::Native ? !scaleCopySendDone : Copy == PipelineCopy::Scales;
                if (load_operands) {
                    copy_aiu<SplitAIU>(gmem_tiled_copy_A, tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, smem_pipe_write),
                                       gmem_tiled_copy_B, tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, smem_pipe_write),
                                       warp_idx);
                } else if (load_scales) {
                    copy_if(gmem_tiled_copy_scaleA, tSpSA, tSgSA(_, _, _, 0), tSsSA(_, _, _, 0));
                    copy_if(gmem_tiled_copy_scaleB, tSpSB, tSgSB(_, _, _, 0), tSsSB(_, _, _, 0));
                    scaleCopySendDone = true;
                } else if constexpr (PrefetchNext) {
                    if (next_row >= 0) {
                        const int next_k = -1 - k_tile_count;
                        if (warp_idx == int(SplitInitialAIU)) {
                            auto next_b = gmem_thr_copy_B.partition_S(get<1>(next_inputs));
                            copy(gmem_tiled_copy_B, next_b(_, _, _, next_k), tBsB(_, _, _, smem_pipe_write));
                        }
                        // Reprobe through the last K step without stalling this tile.
                        // A can trail B, but never skip an earlier A group or the scale slot.
                        if (warp_idx == 0 && (next_a_count || ready.try_wait_producer(next_row, CTA_M))) {
                            const int dest = (last_stage + 1 + next_a_count) % DispatchPolicy::Stages;
                            auto next_a = gmem_thr_copy_A.partition_S(get<0>(next_inputs));
                            copy(gmem_tiled_copy_A, next_a(_, _, _, next_a_count), tAsA(_, _, _, dest));
                            ++next_a_count;
                        }
                    }
                }
                cp_async_fence();

                --k_tile_count;
                ++k_tile_iter;
                // Advance the pipe -- Doing it here accounts for K_BLOCK_MAX = 1 (no rmem pipe)
                ++smem_pipe_read;
                smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;
                smem_pipe_write = smem_pipe_read;
            }
        };

        const auto process_tile = [&](auto action) {
            for_each(make_int_sequence<K_BLOCK_MAX>{},
                     [&](auto k_block) { process_kblock_iterations(k_block, action); });
        };
        constexpr auto NativeCopy = std::integral_constant<PipelineCopy, PipelineCopy::Native>{};

        if constexpr (FixedRefill) {
            static_assert(!kPromoteFp8);
            // Issue the remaining operand loads, then use the single unused slot
            // for scales while retiring the prefetched operand tiles.
            constexpr auto Operands = std::integral_constant<PipelineCopy, PipelineCopy::Operands>{};
            constexpr auto Scales = std::integral_constant<PipelineCopy, PipelineCopy::Scales>{};
            constexpr auto Empty = std::integral_constant<PipelineCopy, PipelineCopy::Empty>{};
            CUTLASS_PRAGMA_NO_UNROLL
            for (int tile = 0; tile < FixedKTiles - DispatchPolicy::Stages; ++tile)
                process_tile(Operands);
            process_tile(Scales);
            for_each(make_int_sequence<DispatchPolicy::Stages - 1>{}, [&](auto) { process_tile(Empty); });
        } else if constexpr (kPromoteInGroups) {
            // Keep the same promotion interval and drain schedule. Express each
            // complete segment as a static sequence to avoid a per-tile counter.
            constexpr int TilesPerGroup = kPromotionAtoms / kAtomsPerTile;
            // For a statically complete dot, the epilogue can combine the last
            // segment directly with the preceding FP32 sum.
            constexpr bool KeepLastSegment = Policy::K != 0 && Policy::K % (CTA_K * TilesPerGroup) == 0;
            const int groups = (k_tile_count + DispatchPolicy::Stages) / TilesPerGroup;
            const auto process_segment = [&] {
                CUTLASS_PRAGMA_UNROLL
                for (int tile = 0; tile < TilesPerGroup; ++tile)
                    process_tile(NativeCopy);
            };
            CUTLASS_PRAGMA_NO_UNROLL
            for (int group = 0; group < groups - int(KeepLastSegment); ++group) {
                process_segment();
                promote();
            }
            if constexpr (KeepLastSegment)
                process_segment();
        } else if constexpr (UnrollShortK) {
            static_assert(!kPromoteFp8);
            for_each(make_int_sequence<FixedKTiles>{}, [&](auto) { process_tile(NativeCopy); });
        } else {
            process_tile(NativeCopy);
        }

        if constexpr (!FixedRefill && !UnrollShortK) {
            CUTLASS_PRAGMA_NO_UNROLL
            while (k_tile_count > -DispatchPolicy::Stages)
                process_tile(NativeCopy);
        }

        // The last refill's wait_group<S-2> and CTA barrier retire the scale
        // group before issuing next[S-2]. Drain everything only at the grid tail.
        if (!PrefetchNext || next_row < 0) {
            cp_async_wait<0>();
            Policy::sync();
        }

        copy(smem_tiled_copy_ScaleA, tCsSA_p(_, _, Int<0>{}), tCrSA_copy_view(_, _, Int<0>{}));
        copy(smem_tiled_copy_ScaleB, tCsSB_p(_, Int<0>{}, _), tCrSB_copy_view(_, Int<0>{}, _));

        if constexpr (kPromoteFp8) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(mma_acc); ++i) {
                mma_acc(i) += promoted_acc(i);
            }
        }

        auto dequant = [&](auto i, int m, int n) {
            return mma_acc(i, m, n) * tCrSA(i, m, Int<0>{}) * tCrSB(i, Int<0>{}, n);
        };
        if constexpr (VectorStore) {
            store(dequant);
            Policy::sync();
            return next_a_count;
        }

        // dequantize
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < cute::size<2>(accum); ++n) {
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < cute::size<1>(accum); ++m) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < cute::size<0>(accum); ++i) {
                    accum(i, m, n) = dequant(i, m, n);
                }
            }
        }

        Policy::sync();
        return next_a_count;
    }
};
/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace cutlass::gemm::collective

#pragma clang diagnostic pop
