import os
import time

import torch
import torch.nn.functional as F

torch.npu.set_device(0)
import flash_kda_npu
from flash_kda_npu import fwd as fk_fwd

from fla_npu.ops.ascendc import chunk_kda_fwd as flan_chunk
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

H, D = 32, 128
KDA_CHUNK = 64
SCALE = D ** -0.5
CASES = [
    (1, 32768),
    (2, 16384),
    (4, 8192),
    (8, 4096),
    (16, 2048),
    (4, 2048),
    (1, 2048),
]

gen = torch.Generator(device="cpu").manual_seed(41)
a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()
init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()

print("flashkda vs flan2610 multi-seq prefill, wall clock ms", flush=True)
print(f"{'case':>12s} {'fk_ms':>8s} {'flan_ms':>8s} {'fk tok/s':>10s} {'flan tok/s':>10s}",
      flush=True)
for nseq, seqlen in CASES:
    t = nseq * seqlen
    g2 = torch.Generator(device="cpu").manual_seed(100 + t)
    q = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=g2).bfloat16().npu()
    o = torch.empty_like(q)
    s = torch.empty(nseq, H, D, D, dtype=torch.float32).npu()
    qn = F.normalize(q.float(), p=2, dim=-1).bfloat16().contiguous()
    kn = F.normalize(k.float(), p=2, dim=-1).bfloat16().contiguous()
    init_n = init0.repeat(nseq, 1, 1, 1).contiguous()

    cu = torch.arange(0, t + 1, seqlen, dtype=torch.int64).npu()

    def fk():
        fk_fwd(qn, kn, v.contiguous(), g.contiguous(), bl, SCALE, o,
               a_log, dt_bias, lower_bound=-5.0, gate_mode=1,
               initial_state=init_n, final_state=s, cu_seqlens=cu)

    blf = bl.float()
    bb = torch.sigmoid(blf).contiguous()
    ci = []
    for sidx in range(nseq):
        for c in range(seqlen // KDA_CHUNK):
            ci.extend([sidx, c])

    def flan():
        flan_chunk(
            l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()),
            v.contiguous(), g.contiguous(), bb, SCALE, KDA_CHUNK,
            layout="BSND", initial_state=init_n.contiguous(),
            output_final_state=True,
            cu_seqlens=list(range(0, t + 1, seqlen)), chunk_indices=ci,
            use_gate_in_kernel=True, A_log=a_log.reshape(-1).contiguous(),
            dt_bias=dt_bias.reshape(-1).contiguous(), state_v_first=True)

    for name, fn in (("fk", fk), ("flan", flan)):
        try:
            fn()
            torch.npu.synchronize()
        except Exception as e:
            print(f"arm {name} warmup failed: {e}", flush=True)
            continue

    def timed(fn, reps=5):
        fn()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.npu.synchronize()
        return (time.perf_counter() - t0) / reps * 1000.0

    try:
        tfk = timed(fk)
    except Exception as e:
        print(f"{nseq:>4d}x{seqlen:<7d} fk FAILED: {str(e)[-120:]}", flush=True)
        tfk = None
    try:
        tfl = timed(flan)
    except Exception as e:
        print(f"{nseq:>4d}x{seqlen:<7d} flan FAILED: {str(e)[-120:]}", flush=True)
        tfl = None
    fps = f"{t / tfk * 1000 / 1e6:10.2f}" if tfk else "       n/a"
    fls = f"{t / tfl * 1000 / 1e6:10.2f}" if tfl else "       n/a"
    print(f"{nseq:>4d}x{seqlen:<7d} "
          f"{tfk if tfk else 0:8.3f} {tfl if tfl else 0:8.3f} {fps} {fls}",
          flush=True)
