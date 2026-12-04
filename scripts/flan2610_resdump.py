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

t = 192
q = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
k = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
v = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
g = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
bl = torch.randn(1, t, H, generator=gen).bfloat16().npu()
cu = torch.tensor([0, t], dtype=torch.int64).npu()
init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()

o_ref, s_ref = oracle(q, k, v, g, torch.sigmoid(bl.float()).bfloat16(),
                      init0, cu, a_log.view(1, 1, H, 1), dt_bias, None)

beta = torch.sigmoid(bl.float()).contiguous()
ci = [0, 0, 0, 1, 0, 2]
res = flan_chunk(
    l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()),
    v.contiguous(), g.contiguous(), beta, SCALE, CHUNK,
    layout="BSND", initial_state=init0.contiguous(), output_final_state=True,
    cu_seqlens=cu.tolist(), chunk_indices=ci, use_gate_in_kernel=True,
    A_log=a_log.reshape(-1).contiguous(),
    dt_bias=dt_bias.reshape(-1).contiguous(), state_v_first=True)
torch.npu.synchronize()
print("n returns:", len(res))
for i, r in enumerate(res):
    if torch.is_tensor(r):
        err = "-"
        if tuple(r.shape) == (1, H, D, D):
            err = f"{(r.float() - s_ref.float()).abs().max().item():.4e}"
        elif tuple(r.shape) == tuple(o_ref.shape):
            err = f"{(r.float() - o_ref.float()).abs().max().item():.4e}"
        print(i, tuple(r.shape), r.dtype, "err:", err)
    else:
        print(i, type(r))
