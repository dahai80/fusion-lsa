import time

import torch
import torch.nn.functional as F

torch.npu.set_device(0)
from flash_kda_npu import fwd as fk_fwd

H, D = 32, 128
SCALE = D ** -0.5
gen = torch.Generator(device="cpu").manual_seed(11)
a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()
init = torch.zeros(1, H, D, D, dtype=torch.float32).npu()


def run(t):
    q = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    k = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    v = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    g = torch.randn(1, t, H, D, generator=gen).bfloat16().npu()
    bl = torch.randn(1, t, H, generator=gen).bfloat16().npu()
    cu = torch.tensor([0, t], dtype=torch.int64).npu()
    o = torch.empty_like(q)
    s = torch.empty(1, H, D, D, dtype=torch.float32).npu()

    def call():
        fk_fwd(F.normalize(q.float(), p=2, dim=-1).bfloat16().contiguous(),
               F.normalize(k.float(), p=2, dim=-1).bfloat16().contiguous(),
               v.contiguous(), g.contiguous(), bl.contiguous(),
               SCALE, o, a_log, dt_bias, lower_bound=-5.0, gate_mode=1,
               initial_state=init, final_state=s, cu_seqlens=cu)

    for _ in range(3):
        call()
    torch.npu.synchronize()
    reps = 10 if t <= 8192 else 5
    t0 = time.perf_counter()
    for _ in range(reps):
        call()
    torch.npu.synchronize()
    ms = (time.perf_counter() - t0) / reps * 1000.0
    print(f"T={t:6d}: {ms:8.3f} ms  {t / ms * 1000:9.0f} tok/s")
    return ms


for t in [512, 2048, 8192, 16384, 32768]:
    run(t)
