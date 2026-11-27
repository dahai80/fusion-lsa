import logging

import pytest

torch = pytest.importorskip("torch")

from fusion_lsa.kda_validation import (
    extract_patched_kda,
    make_inputs,
    patched_src_path,
)

logger = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def ns():
    # Same contract as test_kda_multi_seq: run the exact deployed serving
    # source extracted by AST, skip when the artifact is absent.
    if not patched_src_path().is_file():
        pytest.skip("deployed kimi_k3_patched.py artifact not available")
    return extract_patched_kda()


def _expanded_init(inp, cu):
    n_seq = len(cu) - 1
    if n_seq > 1:
        return inp["init"].repeat(n_seq, 1, 1, 1)
    return inp["init"]


def test_chunk_v2_matches_sequential_single_seq(ns):
    torch.manual_seed(0)
    h = 8
    cu = [0, 2048]
    inp = make_inputs(cu[-1], seed=7, h=h)
    o_s, s_s = ns["_torch_seq_kda"](
        inp["q"], inp["k"], inp["v"], inp["g"], inp["beta"],
        inp["init"], cu, inp["a_log"], inp["dt_bias"], inp["lower_bound"],
    )
    o_2, s_2 = ns["_torch_chunk_kda_v2"](
        inp["q"], inp["k"], inp["v"], inp["g"], inp["beta"],
        inp["init"], cu, inp["a_log"], inp["dt_bias"], inp["lower_bound"],
    )
    out_d = (o_2.float() - o_s.float()).abs().max().item()
    st_d = (s_2.float() - s_s.float()).abs().max().item()
    logger.info("chunk v2 single-seq: out %.2e state %.2e", out_d, st_d)
    assert out_d < 1e-5
    assert st_d < 1e-5


def test_chunk_v2_matches_sequential_multi_seq_and_len1(ns):
    torch.manual_seed(0)
    h = 8
    for cu in ([0, 1024, 1025, 2048], [0, 1, 2, 1026]):
        inp = make_inputs(cu[-1], seed=7, h=h)
        init = _expanded_init(inp, cu)
        o_s, s_s = ns["_torch_seq_kda"](
            inp["q"], inp["k"], inp["v"], inp["g"], inp["beta"],
            init, cu, inp["a_log"], inp["dt_bias"], inp["lower_bound"],
        )
        o_2, s_2 = ns["_torch_chunk_kda_v2"](
            inp["q"], inp["k"], inp["v"], inp["g"], inp["beta"],
            init, cu, inp["a_log"], inp["dt_bias"], inp["lower_bound"],
        )
        out_d = (o_2.float() - o_s.float()).abs().max().item()
        st_d = (s_2.float() - s_s.float()).abs().max().item()
        logger.info("chunk v2 cu=%s: out %.2e state %.2e", cu, out_d, st_d)
        assert out_d < 1e-5
        assert st_d < 1e-5


def test_chunk_v2_empty_sequence_passthrough(ns):
    # Zero-length seq must leave its initial state untouched and contribute
    # no output tokens (regression: transpose-only final corrupted state).
    torch.manual_seed(0)
    h = 4
    cu = [0, 1, 1, 129]
    inp = make_inputs(cu[-1], seed=7, h=h)
    init = _expanded_init(inp, cu)
    _, s_2 = ns["_torch_chunk_kda_v2"](
        inp["q"], inp["k"], inp["v"], inp["g"], inp["beta"],
        init, cu, inp["a_log"], inp["dt_bias"], inp["lower_bound"],
    )
    assert (s_2[1] - init[1]).abs().max().item() == 0.0
    assert (s_2[1] - init[1].transpose(-1, -2).transpose(-1, -2)).abs().max().item() == 0.0


def test_spec_v2_matches_sequential(ns):
    h, kk, vv, n_slots = 8, 128, 128, 64
    for segs in ([4, 4, 4, 4], [1, 2, 3, 4], [0, 3, 1], [4, 1, 4, 2, 3]):
        torch.manual_seed(11)
        total = sum(segs)
        qsl = [0]
        for sg in segs:
            qsl.append(qsl[-1] + sg)
        q = (torch.randn(1, total, h, kk) * 0.5).bfloat16()
        k = (torch.randn(1, total, h, kk) * 0.5).bfloat16()
        v = (torch.randn(1, total, h, vv) * 0.5).bfloat16()
        g = (torch.randn(1, total, h, kk) * 0.1).bfloat16()
        beta = (torch.rand(1, total, h) * 1.4 + 0.3).bfloat16()
        a_log = (torch.randn(h) * 0.1).float()
        slots = torch.randperm(n_slots)[:total].tolist()
        rs1 = (torch.randn(n_slots, h, vv, kk) * 0.05).float()
        rs2 = rs1.clone()
        o1 = ns["_torch_spec_kda"](
            q, k, v, g, beta, rs1, qsl, slots, a_log, None, None,
        )
        o2 = ns["_torch_spec_kda_v2"](
            q, k, v, g, beta, rs2, qsl, slots, a_log, None, None,
        )
        out_d = (o2.float() - o1.float()).abs().max().item()
        st_d = (rs2 - rs1).abs().max().item()
        logger.info("spec v2 segs=%s: out %.2e states %.2e", segs, out_d, st_d)
        assert out_d < 1e-5
        # Slot writes are exact copies of fp32 states: bit-exact required.
        assert st_d == 0.0
