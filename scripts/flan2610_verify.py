import time

import torch
import torch.nn.functional as F

torch.npu.set_device(0)
import fla_npu

print("fla_npu from:", fla_npu.__file__)
from flash_kda_npu import fwd as fk_fwd
from fla_npu.ops.ascendc import chunk_kda_fwd as flan_chunk
from fla_npu.ops.ascendc import recurrent_kda as flan_rec

from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

H, D = 32, 128
SCALE = D ** -0.5
CHUNK = 64
gen = torch.Generator(device="cpu").manual_seed(41)
a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()
dt_bias_flat = dt_bias.reshape(-1).contiguous()
a_log_flat = a_log.reshape(-1).contiguous()
init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()


def mkinputs(t, seed):
    g2 = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=g2).bfloat16().npu()
    return q, k, v, g, bl


def pairs_ci(cu):
    idx = []
    for s in range(cu.numel() - 1):
        n = -(-(cu[s + 1] - cu[s]).item() // CHUNK)
        for c in range(n):
            idx.extend([s, c])
    return idx


def run_flan(q, k, v, g, bl, init, cu):
    beta = torch.sigmoid(bl.float()).contiguous()
    o, s, *_ = flan_chunk(
        l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()),
        v.contiguous(), g.contiguous(), beta, SCALE, CHUNK,
        layout="BSND", initial_state=init.transpose(-1, -2).contiguous(),
        output_final_state=True, cu_seqlens=cu.tolist(),
        chunk_indices=pairs_ci(cu), use_gate_in_kernel=True,
        A_log=a_log_flat, dt_bias=dt_bias_flat, state_v_first=True)
    torch.npu.synchronize()
    return o, s


def oracle(q, k, v, g, bl, init, cu):
    import ast
    src = open("/vllm-workspace/vllm-ascend/vllm_ascend/models/kimi_k3.py").read()
    tree = ast.parse(src)
    ns = {"torch": torch}
    for node in tree.body:
        if getattr(node, "name", "") in ("_kda_post_gate", "_torch_chunk_kda_v2"):
            exec(ast.get_source_segment(src, node), ns)
    beta = torch.sigmoid(bl.float()).bfloat16()
    return ns["_torch_chunk_kda_v2"](
        q, k, v, g, beta, init, cu,
        a_log.view(1, 1, H, 1), dt_bias, None)


t = 192
q, k, v, g, bl = mkinputs(t, 41)
cu = torch.tensor([0, t], dtype=torch.int64).npu()
o_ref, s_ref = oracle(q, k, v, g, bl, init0, cu)
o_n, s_n = run_flan(q, k, v, g, bl, init0, cu)
print("state K-first cmp:", (s_n.float() - s_ref.float()).abs().max().item())
print("state V-first cmp:",
      (s_n.float().transpose(-1, -2) - s_ref.float()).abs().max().item())
print("out cmp:", (o_n.float() - o_ref.float()).abs().max().item())

st_rand = torch.randn(1, H, D, D, generator=gen).float().npu() * 0.1
o_ref2, s_ref2 = oracle(q, k, v, g, bl, st_rand, cu)
o_n2, s_n2 = run_flan(q, k, v, g, bl, st_rand, cu)
print("randinit out cmp:",
      (o_n2.float() - o_ref2.float()).abs().max().item())
print("randinit state K-first:",
      (s_n2.float() - s_ref2.float()).abs().max().item())

qd = q[:, :1].contiguous()
kd = k[:, :1].contiguous()
vd = v[:, :1].contiguous()
gd = g[:, :1].contiguous()
bd = torch.sigmoid(bl[:, :1].float()).contiguous()
st = st_rand.clone().transpose(-1, -2).contiguous()
try:
    o_d = flan_rec(l2norm_fwd(qd), kd, vd, gd, bd, st,
                   cu_seqlens=torch.tensor([0, 1], dtype=torch.int64).npu(),
                   ssm_state_indices=torch.tensor([0], dtype=torch.int64).npu(),
                   A_log=a_log_flat, dt_bias=dt_bias_flat, layout="BSND",
                   scale=SCALE, use_qk_l2norm_in_kernel=True,
                   use_gate_in_kernel=True, state_v_first=True,
                   inplace_final_state=True)
    torch.npu.synchronize()
    print("rec decode Tensor cu: OK", tuple(o_d[0].shape)
          if isinstance(o_d, tuple) else tuple(o_d.shape))
except Exception as e:
    print("rec decode Tensor cu: FAIL",
          str(e).splitlines()[0][:130])


def timed(fn, warmup, reps):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


print("==== interleaved perf A/B ====")
init_fk = init0.clone()
for t in [512, 2048, 8192, 16384, 32768]:
    q, k, v, g, bl = mkinputs(t, 100 + t)
    cu = torch.tensor([0, t], dtype=torch.int64).npu()
    o_f = torch.empty_like(q)
    s_f = torch.empty(1, H, D, D, dtype=torch.float32).npu()
    qn = F.normalize(q.float(), p=2, dim=-1).bfloat16().contiguous()
    kn = F.normalize(k.float(), p=2, dim=-1).bfloat16().contiguous()

    def fk():
        fk_fwd(qn, kn, v.contiguous(), g.contiguous(), bl.contiguous(),
               SCALE, o_f, a_log, dt_bias, lower_bound=-5.0, gate_mode=1,
               initial_state=init_fk, final_state=s_f, cu_seqlens=cu)

    def fl():
        run_flan(q, k, v, g, bl, init0, cu)

    reps = 20 if t <= 2048 else 10
    tf1 = timed(fk, 5, reps)
    tl1 = timed(fl, 5, reps)
    tf2 = timed(fk, 2, reps)
    tl2 = timed(fl, 2, reps)
    print(f"T={t:6d}: fk {min(tf1,tf2):7.3f}ms | flan {min(tl1,tl2):7.3f}ms "
          f"| ratio {min(tl1,tl2)/min(tf1,tf2):.2f}x "
          f"({t / min(tf1,tf2) * 1000:8.0f} vs {t / min(tl1,tl2) * 1000:8.0f} tok/s)")
