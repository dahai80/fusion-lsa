import time

import torch
import torch.nn.functional as F

torch.npu.set_device(0)
import flash_kda_npu
from flash_kda_npu import fwd as fk_fwd

H, D = 32, 128
SCALE = D ** -0.5
CASES = [(1, 2048), (4, 2048), (4, 8192), (1, 32768)]

gen = torch.Generator(device="cpu").manual_seed(41)
a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()

print(f"{'case':>10s} {'sync_ms':>8s} {'host_ms':>8s} {'parity':>8s}", flush=True)
for nseq, seqlen in CASES:
    t = nseq * seqlen
    g2 = torch.Generator(device="cpu").manual_seed(100 + t)
    q = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=g2).bfloat16().npu()
    cu = torch.arange(0, t + 1, seqlen, dtype=torch.int64).npu()
    cu_host = list(range(0, t + 1, seqlen))
    init = torch.zeros(nseq, H, D, D, dtype=torch.float32).npu()
    qn = F.normalize(q.float(), p=2, dim=-1).bfloat16().contiguous()
    kn = F.normalize(k.float(), p=2, dim=-1).bfloat16().contiguous()
    o1 = torch.empty_like(q)
    o2 = torch.empty_like(q)
    s1 = torch.empty(nseq, H, D, D, dtype=torch.float32).npu()
    s2 = torch.empty_like(s1)

    def run(out, st, host):
        fk_fwd(qn, kn, v.contiguous(), g.contiguous(), bl, SCALE, out,
               a_log, dt_bias, lower_bound=-5.0, gate_mode=1,
               initial_state=init, final_state=st, cu_seqlens=cu,
               cu_seqlens_host=host)

    run(o1, s1, None)
    run(o2, s2, cu_host)
    torch.npu.synchronize()
    par = (torch.equal(o1, o2), torch.equal(s1, s2))

    def timed(host, reps=10):
        fn = lambda: run(o1, s1, host)
        fn()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.npu.synchronize()
        return (time.perf_counter() - t0) / reps * 1000.0

    ts = timed(None)
    th = timed(cu_host)
    print(f"{nseq:>4d}x{seqlen:<5d} {ts:8.3f} {th:8.3f} "
          f"{str(par[0] and par[1]):>8s}", flush=True)
