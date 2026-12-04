import ast

import torch

torch.npu.set_device(0)
import fla_npu

from fla_npu.ops.ascendc import chunk_kda_fwd as flan_chunk

from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

H, D = 32, 128
SCALE = D ** -0.5
CHUNK = 64
gen = torch.Generator(device="cpu").manual_seed(41)
a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()

src = open("/vllm-workspace/vllm-ascend/vllm_ascend/models/kimi_k3.py").read()
tree = ast.parse(src)
ns = {"torch": torch}
for node in tree.body:
    if getattr(node, "name", "") in ("_kda_post_gate", "_torch_chunk_kda_v2"):
        exec(ast.get_source_segment(src, node), ns)
oracle = ns["_torch_chunk_kda_v2"]


def mk(t):
    g2 = torch.Generator(device="cpu").manual_seed(41)
    q = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=g2).bfloat16().npu()
    return q, k, v, g, bl


def run_flan(q, k, v, g, bl, init, cu, vfirst_init):
    beta = torch.sigmoid(bl.float()).contiguous()
    idx = []
    for s in range(cu.numel() - 1):
        n = -(-(cu[s + 1] - cu[s]).item() // CHUNK)
        for c in range(n):
            idx.extend([s, c])
    inp = init.transpose(-1, -2).contiguous() if vfirst_init else init.contiguous()
    o, s, *_ = flan_chunk(
        l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()),
        v.contiguous(), g.contiguous(), beta, SCALE, CHUNK,
        layout="BSND", initial_state=inp, output_final_state=True,
        cu_seqlens=cu.tolist(), chunk_indices=idx, use_gate_in_kernel=True,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.reshape(-1).contiguous(), state_v_first=True)
    torch.npu.synchronize()
    return o, s


t = 192
q, k, v, g, bl = mk(t)
cu = torch.tensor([0, t], dtype=torch.int64).npu()
st_rand = torch.randn(1, H, D, D, generator=gen).float().npu() * 0.1
o_ref, s_ref = oracle(q, k, v, g, torch.sigmoid(bl.float()).bfloat16(),
                      st_rand, cu, a_log.view(1, 1, H, 1), dt_bias, None)

for vfirst in [True, False]:
    o_n, s_n = run_flan(q, k, v, g, bl, st_rand, cu, vfirst)
    do = (o_n.float() - o_ref.float()).abs().max().item()
    ds = (s_n.float() - s_ref.float()).abs().max().item()
    print(f"init vfirst={vfirst}: out {do:.4e} state {ds:.4e}")

st_big = torch.randn(1, H, D, D, generator=gen).float().npu()
o_ref2, s_ref2 = oracle(q, k, v, g, torch.sigmoid(bl.float()).bfloat16(),
                        st_big, cu, a_log.view(1, 1, H, 1), dt_bias, None)
o_n2, s_n2 = run_flan(q, k, v, g, bl, st_big, cu, False)
print(f"init K-first scale1: out "
      f"{(o_n2.float() - o_ref2.float()).abs().max().item():.4e} state "
      f"{(s_n2.float() - s_ref2.float()).abs().max().item():.4e}")
