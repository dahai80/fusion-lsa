import os
import time

import torch
import torch.nn.functional as F

torch.npu.set_device(0)
import flash_kda_npu

from flash_kda_npu import fwd as fk_fwd

H, D = 32, 128
SCALE = D ** -0.5
gen = torch.Generator(device="cpu").manual_seed(41)
a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()
init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()

print("caps env: KDA_PERSIST_LOOP_BLOCKS=%s KDA_PERSIST_HEAD_MAP=%s"
      % (os.environ.get("KDA_PERSIST_LOOP_BLOCKS", "-"),
         os.environ.get("KDA_PERSIST_HEAD_MAP", "-")))


def timed(fn, warmup, reps):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


for t in [512, 2048, 8192, 32768]:
    g2 = torch.Generator(device="cpu").manual_seed(100 + t)
    q = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=g2).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=g2).bfloat16().npu()
    cu = torch.tensor([0, t], dtype=torch.int64).npu()
    o = torch.empty_like(q)
    s = torch.empty(1, H, D, D, dtype=torch.float32).npu()

    qn = F.normalize(q.float(), p=2, dim=-1).bfloat16().contiguous()
    kn = F.normalize(k.float(), p=2, dim=-1).bfloat16().contiguous()
    blf = bl.float().contiguous()

    def call():
        fk_fwd(qn, kn, v.contiguous(), g.contiguous(), bl, SCALE, o,
               a_log, dt_bias, lower_bound=-5.0, gate_mode=1,
               initial_state=init0, final_state=s, cu_seqlens=cu)

    tw = timed(call, 5, 10)
    prof = flash_kda_npu.ascendc.get_last_profile()
    print(f"T={t:6d} wrapper={tw:7.3f}ms | pre_gram={prof.get('pre_gram_ms', 0):7.3f} "
          f"solve={prof.get('solve_ms', 0):7.3f} k2={prof.get('k2_ms', 0):7.3f} "
          f"total={prof.get('total_ms', 0):7.3f} | blocks={prof.get('persistent_blocks')} "
          f"pre_unroll={prof.get('pre_unroll')} variant={prof.get('variant')}")

    def kernel_only():
        flash_kda_npu.ascendc.kda_fwd_ascendc(
            qn, kn, v.contiguous(), g.contiguous(), blf, scale=SCALE,
            initial_state=init0, output_final_state=True, A_log=a_log,
            bias=dt_bias, lower_bound=-5.0, gate_mode=1, out=o,
            final_state=s, sequence_offsets=(0, t))

    tk = timed(kernel_only, 5, 10)
    print(f"         kernel_only={tk:7.3f}ms ({t / tk * 1000:9.0f} tok/s)")
