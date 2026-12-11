"""MXFP4 fc2+combine correctness on PPU. The legacy comparison uses SGLang's ep_gather."""

import pytest
import torch

import deep_gemm as dg

from quantization import decode_weight
from test_moe_align_invalid_routes import check as check_base_maps


def check_metadata(ids, groups, metadata):
    config, counts, _, tokens, _, inverse, _, slots, counters, offsets = metadata
    block_m = config[1]
    check_base_maps(ids, metadata[:7], groups, block_m)
    assert slots.shape == tokens.shape
    assert offsets.shape == (groups,) and offsets.dtype == torch.int32
    offsets = offsets.cpu()
    flat_ids = ids.cpu().flatten()
    flat_slots = slots.cpu().flatten()
    inverse = inverse.cpu()
    padded_start = compact_start = 0
    for expert, count in enumerate(counts.tolist()):
        assert offsets[expert].item() == padded_start
        routes = torch.where(flat_ids == expert)[0]
        rows = padded_start + inverse[routes].long() - compact_start
        assert torch.equal(flat_slots[rows], (routes % ids.shape[1]).int())
        extent = (count + block_m - 1) // block_m * block_m
        assert (flat_slots[padded_start + count : padded_start + extent] == -1).all()
        padded_start += extent
        compact_start += count
    assert (flat_slots[padded_start:] == -1).all()
    assert counters.dtype == torch.int32 and counters.shape == (2,)
    assert (counters == 0).all()


def test_moe_align_with_topk_signature():
    # pybind exposes names, argument types, defaults and the keyword-only
    # boundary in its generated signature. The return annotation differs.
    def parameters(fn):
        signature = fn.__doc__.splitlines()[0]
        assert signature.startswith(fn.__name__ + "(") and ") -> " in signature
        return signature.split("(", 1)[1].split(") -> ", 1)[0]

    assert parameters(dg.moe_align_block_size_with_topk) == parameters(
        dg.moe_align_block_size
    )


@pytest.mark.parametrize(
    "lhs_type,lhs_k,rhs_type,rhs_dims,fields,options",
    [
        pytest.param(torch.uint8, 512, torch.uint8, (256, 512), 7, {}, id="mxfp4"),
        pytest.param(
            torch.uint8,
            512,
            torch.uint8,
            (256, 512),
            7,
            {"enable_act_and_quant_fusing": True},
            id="mxfp4-act-quant",
        ),
        pytest.param(
            torch.bfloat16, 1024, torch.bfloat16, (256, 1024), 7, {}, id="bf16"
        ),
        pytest.param(torch.bfloat16, 1024, torch.int32, (64, 512), 9, {}, id="w4a16"),
        pytest.param(
            torch.int8,
            1024,
            torch.int8,
            (256, 1024),
            7,
            {"perchannel_quant": True},
            id="int8-perchannel",
        ),
        pytest.param(
            torch.float8_e4m3fn, 1024, torch.int32, (32, 1024), 8, {}, id="nvfp4"
        ),
        pytest.param(
            torch.float8_e4m3fn,
            1024,
            torch.int32,
            (32, 1024),
            8,
            {"lhs_scale_group_size": 16, "rhs_scale_block_size": 128},
            id="nvfp4-scale16",
        ),
        pytest.param(
            torch.float8_e4m3fn,
            1024,
            torch.int32,
            (32, 1024),
            8,
            {"lhs_scale_group_size": 128, "rhs_scale_block_size": 128},
            id="nvfp4-scale128",
        ),
    ],
)
def test_moe_align_api_parity(lhs_type, lhs_k, rhs_type, rhs_dims, fields, options):
    # This shape makes the NVFP4 selector consult both scale granularities.
    m, groups, topk = 257, 8, 4
    lhs = torch.empty((m, lhs_k), dtype=lhs_type, device="cuda")
    rhs = torch.empty((groups, *rhs_dims), dtype=rhs_type, device="cuda")
    ids = (
        torch.arange(m * topk, dtype=torch.int32, device="cuda") % (groups - 1)
    ).view(m, topk)
    ids[:, 1] = ids[:, 0]
    ids[0] = -1
    ids[1, 0] = groups

    def compare(old, new):
        assert len(old) == 7 and len(new) == 10
        assert old[0] == new[0] and len(old[0]) == fields
        for orig, candidate in zip(old[1:], new[1:7]):
            assert (orig.shape, orig.dtype, orig.device) == (
                candidate.shape,
                candidate.dtype,
                candidate.device,
            )
        # Each inverse indexes its own compact layout. Validate both against
        # the original (token, slot) routes before comparing deterministic fields.
        check_base_maps(ids, old, groups, old[0][1])
        check_metadata(ids, groups, new)
        for idx in (1, 4, 6):  # counts, number of active blocks, compact expert IDs
            assert torch.equal(old[idx], new[idx])
        used = old[4].item()
        assert torch.equal(
            old[2][:used], new[2][:used]
        )  # unused block records are uninitialized

    old = dg.moe_align_block_size(lhs, rhs, ids, **options)
    compare(old, dg.moe_align_block_size_with_topk(lhs, rhs, ids, **options))

    # First six parameters are positional. Only the two scale granularities
    # are keyword-only; keep the dtype-specific override tuple intact.
    override = (1, *old[0][1:])
    positionals = (
        lhs,
        rhs,
        ids,
        options.get("perchannel_quant", False),
        override,
        options.get("enable_act_and_quant_fusing", False),
    )
    scales = {
        k: options[k]
        for k in ("lhs_scale_group_size", "rhs_scale_block_size")
        if k in options
    }
    selected = dg.moe_align_block_size(*positionals, **scales)
    assert selected[0] == override
    compare(selected, dg.moe_align_block_size_with_topk(*positionals, **scales))


@pytest.mark.parametrize(
    "lhs_type,k,rhs_shape,options,message",
    [
        (
            torch.float8_e4m3fn,
            1024,
            (8, 32, 1024),
            {"lhs_scale_group_size": 24},
            "Activation scale group",
        ),
        (
            torch.float8_e4m3fn,
            1024,
            (8, 32, 1024),
            {"rhs_scale_block_size": 64},
            "rhs_scale_block_size",
        ),
        (
            torch.bfloat16,
            1024,
            (8, 64, 512),
            {"lhs_scale_group_size": 128},
            "require NVFP4 prepared weights",
        ),
        (
            torch.float8_e4m3fn,
            1008,
            (8, 32, 1024),
            {},
            "requires prepared int32 weights",
        ),
        (
            torch.float8_e4m3fn,
            1024,
            (8, 31, 1024),
            {},
            "requires prepared int32 weights",
        ),
        (
            torch.float8_e4m3fn,
            1024,
            (8, 32, 1000),
            {},
            "requires prepared int32 weights",
        ),
        (
            torch.float8_e4m3fn,
            1024,
            (8, 32, 1024),
            {"config": (1, 16, 128, 128, 16, 64, 2)},
            "requires an eight-entry",
        ),
    ],
)
def test_moe_align_validation_parity(lhs_type, k, rhs_shape, options, message):
    lhs = torch.empty((17, k), dtype=lhs_type, device="cuda")
    rhs = torch.empty(rhs_shape, dtype=torch.int32, device="cuda")
    ids = torch.zeros((17, 4), dtype=torch.int32, device="cuda")
    for align in (dg.moe_align_block_size, dg.moe_align_block_size_with_topk):
        with pytest.raises(RuntimeError, match=message):
            align(lhs, rhs, ids, **options)


@pytest.mark.parametrize("tokens", [17, 1024, 1025])
def test_moe_align_with_topk(tokens):
    # The latter two cases are on opposite sides of the 16,384-route launch boundary.
    groups, topk = 32, 16
    generator = torch.Generator().manual_seed(310)
    ids = torch.randint(
        -1, groups + 1, (tokens, topk), dtype=torch.int32, generator=generator
    )
    ids[:, 1] = ids[:, 0]  # Same expert and token, but a distinct topk slot.
    ids[0] = -1
    ids = ids.cuda()
    lhs = torch.empty((tokens, 128), dtype=torch.uint8, device="cuda")
    rhs = torch.empty((groups, 256, 128), dtype=torch.uint8, device="cuda")
    check_metadata(ids, groups, dg.moe_align_block_size_with_topk(lhs, rhs, ids))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metadata = dg.moe_align_block_size_with_topk(lhs, rhs, ids)
    for route_id in (-1, groups - 1):
        ids.fill_(route_id)
        for tensor in metadata[7:]:
            tensor.fill_(123)
        graph.replay()
        check_metadata(ids, groups, metadata)


def make_case(tokens, topk, hidden, groups=4, k=256):
    generator = torch.Generator().manual_seed(311)
    rows = tokens * topk

    def packed(shape):
        return torch.randint(
            256, (*shape, k // 2), generator=generator, dtype=torch.uint8
        )

    def scales(shape):
        return torch.randint(
            124, 128, (*shape, k // 32), generator=generator, dtype=torch.uint8
        )

    a, sa = packed((rows,)), scales((rows,))
    b, sb = packed((groups, hidden)), scales((groups, hidden))
    ad, bd = decode_weight(a, sa), decode_weight(b, sb)
    _, a_scale = dg.preprocess_weights_and_scales(
        dg.PreprocessMode.MXFP4, False, weight_scale=sa.cuda()
    )
    lhs = a.cuda(), a_scale
    rhs = dg.preprocess_weights_and_scales(
        dg.PreprocessMode.MXFP4, False, b.cuda(), sb.cuda()
    )

    ids = torch.randint(groups, (tokens, topk), dtype=torch.int32, generator=generator)
    # Include a hot expert spanning several M tiles and sparse experts with short tails.
    ids[: tokens // 3, :] = 0
    ids[:, 1] = ids[:, 0]
    ids[-1, -1] = groups - 1
    ids[0] = -1
    ids[1, 0] = groups  # Rejected by alignment just like -1.
    weights = torch.rand((tokens, topk), generator=generator)
    weights /= weights.sum(dim=1, keepdim=True)
    return lhs, rhs, ad, bd, ids.cuda(), weights.cuda()


def reference(ad, bd, ids, weights, metadata):
    # CPU reference decodes the original E2M1/E8M0 bytes in natural order.
    inverse = metadata[5].cpu().reshape_as(ids).long()
    contributions = torch.zeros((*ids.shape, bd.shape[1]))
    for expert, matrix in enumerate(bd):
        mask = ids == expert
        contributions[mask] = ad[inverse[mask]] @ matrix.T
    weighted = weights.unsqueeze(-1)
    reference_sum = (contributions * weighted).sum(dim=1)
    # The old epilogue rounds every fc2 row to BF16. Its rounding error can
    # dominate the final sum when expert contributions cancel.
    intermediate_error = (
        (contributions - contributions.bfloat16().float()).abs() * weighted
    ).sum(dim=1)
    return reference_sum, intermediate_error


def fc1_operands_for_alignment(rhs, tokens):
    # The metadata selector uses the real fc1 operand shapes, not fc2's shapes.
    # Only their device, dtype and shape are consumed by this op.
    groups, hidden, packed_k = rhs[0].shape
    byte = rhs[0].new_empty((1,))
    return byte.expand(tokens, hidden // 2), byte.expand(
        groups, 4 * packed_k, hidden // 2
    )


def launch_atomic(
    lhs, rhs, metadata, weights, accumulator, output, factor, configs=None
):
    _, counts, _, tokens, _, _, _, slots, counters, offsets = metadata
    dg.m_grouped_fp4_gemm_nt_fc2_combine(
        lhs,
        rhs,
        counts,
        offsets,
        tokens,
        slots,
        weights,
        accumulator,
        output,
        counters,
        factor,
        configs=configs,
    )


@pytest.mark.parametrize(
    "tokens,topk,hidden,groups,k,tile,expected_schedule",
    [
        # Use the production heuristic for the small and K3 output shapes.
        pytest.param(19, 4, 256, 4, 256, None, None, id="small-auto"),
        pytest.param(35, 16, 3584, 4, 256, None, None, id="k3-auto"),
        # Force the actual NoPad paths on identical operands/metadata for both launches.
        # Tuples below are BM, BN, BK (packed bytes), WM, WN, stages.
        pytest.param(
            69, 4, 512, 4, 256, (16, 64, 128, 16, 32, 3), (8, False), id="scan-expand8"
        ),
        pytest.param(
            69,
            4,
            256,
            128,
            320,
            (64, 64, 128, 32, 32, 2),
            (4, False),
            id="blockinfo-expand4-k-tail",
        ),
        # The final N tile owns 32 of its 128 columns.
        pytest.param(
            19, 4, 160, 4, 256, (64, 128, 128, 32, 64, 2), (1, False), id="scan-n-tail"
        ),
        # One requested CU and enough tiles for the production overlap predicate.
        # 384 columns prevent expansion. Packed K=352 spans three 128-byte tiles.
        pytest.param(
            67,
            4,
            384,
            4,
            704,
            (128, 128, 128, 32, 64, 2),
            (1, True),
            id="scan-overlap-multiple-k",
        ),
    ],
)
def test_fc2_atomic_vs_ep_gather(
    tokens, topk, hidden, groups, k, tile, expected_schedule
):
    from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather

    lhs, rhs, ad, bd, ids, weights = make_case(tokens, topk, hidden, groups, k)
    # fc1's 7-field config determines only its padded route map. In the
    # explicit cases fc2 must use its own (different) M tile and warp shape.
    fc1_config = (dg.get_num_sms(), 32, 128, 128, 16, 64, 2) if tile else None
    fc1_lhs, fc1_rhs = fc1_operands_for_alignment(rhs, tokens)
    metadata = dg.moe_align_block_size_with_topk(
        fc1_lhs, fc1_rhs, ids, config=fc1_config
    )
    configs = (1, *tile, (0, 0, 0)) if tile else None
    selected, expand, overlap = dg.get_m_grouped_fp4_nopad_config(
        ids.numel(), hidden, k // 2, groups, configs=configs
    )
    if tile:
        assert tuple(selected[:7]) == configs[:7]
        assert selected[-1][0] > 0
        assert selected[1] != metadata[0][1]
        assert (expand, overlap) == expected_schedule
    check_metadata(ids, bd.shape[0], metadata)
    _, counts, _, _, _, inverse, experts = metadata[:7]
    ref, intermediate_error = reference(ad, bd, ids.cpu(), weights.cpu(), metadata)
    factor = 1.75
    old_rows = torch.empty((ids.numel(), hidden), dtype=torch.bfloat16, device="cuda")
    legacy = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="cuda")
    dg.m_grouped_fp4_gemm_nt_nopad(
        lhs, rhs, None, old_rows, experts, counts, configs=configs
    )
    # ep_gather screens signed-negative IDs, so give it the canonical sentinel.
    ep_gather(
        old_rows,
        ids.masked_fill(ids >= bd.shape[0], -1),
        weights,
        inverse.view_as(ids),
        legacy,
        factor,
    )
    legacy = legacy.cpu().float()
    accumulator = torch.empty_like(legacy, dtype=torch.float32, device="cuda")
    out = torch.empty_like(legacy, dtype=torch.bfloat16, device="cuda")
    previous = None
    for run in range(2):
        accumulator.fill_(float("nan"))
        out.fill_(float("nan"))
        launch_atomic(
            lhs, rhs, metadata, weights, accumulator, out, factor, configs=configs
        )
        actual, combined = accumulator.cpu(), out.cpu().float()
        torch.testing.assert_close(actual, ref, rtol=2e-6, atol=1e-4)
        torch.testing.assert_close(
            combined, (ref * factor).bfloat16().float(), rtol=0.008, atol=2e-4
        )
        assert torch.count_nonzero(combined[0]) == 0
        # Half an ULP at each BF16 endpoint plus the measured intermediate
        # rounding effect bounds the new-to-legacy difference element by element.
        bf16_roundoff = (combined.abs() + legacy.abs()) * (
            torch.finfo(torch.bfloat16).eps / 2
        )
        allowed = factor * intermediate_error + bf16_roundoff + 2e-4
        delta = (combined - legacy).abs()
        assert (delta <= allowed).all(), (delta - allowed).max().item()
        print(
            f"{hidden=} {topk=} {run=} {selected=} {expand=} {overlap=} "
            f"max_abs_vs_legacy={delta.max().item():.8g} "
            f"max_accum_error={(actual - ref).abs().max().item():.8g}"
        )
        if previous is not None:
            torch.testing.assert_close(actual, previous, rtol=2e-6, atol=1e-4)
        previous = actual


@pytest.mark.parametrize("groups", [4, 128])
def test_graph_replay_all_invalid_routes(groups):
    tokens, topk, hidden = 19, 4, 256
    lhs, rhs, ad, bd, ids, weights = make_case(tokens, topk, hidden, groups)
    accumulator = torch.empty((tokens, hidden), device="cuda")
    out = torch.empty_like(accumulator, dtype=torch.bfloat16)
    factor = 1.75

    fc1_lhs, fc1_rhs = fc1_operands_for_alignment(rhs, tokens)

    def forward():
        routing = dg.moe_align_block_size_with_topk(fc1_lhs, fc1_rhs, ids)
        launch_atomic(lhs, rhs, routing, weights, accumulator, out, factor)
        return routing

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metadata = forward()
    for route_id in (-1, 2, -1):
        ids.fill_(route_id)
        accumulator.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()
        ref, _ = reference(ad, bd, ids.cpu(), weights.cpu(), metadata)
        torch.testing.assert_close(accumulator.cpu(), ref, rtol=2e-6, atol=1e-4)
        torch.testing.assert_close(
            out.cpu().float(), (ref * factor).bfloat16().float(), rtol=0.008, atol=2e-4
        )
