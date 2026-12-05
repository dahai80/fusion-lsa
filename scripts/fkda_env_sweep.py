import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

torch.npu.set_device(0)
import flash_kda_npu
from flash_kda_npu import fwd as fk_fwd

H, D = 32, 128
SCALE = D ** -0.5
CHUNK = 64
CONFIGS = [
    ("base", {}),
    ("solve_l1", {"KDA_950_SOLVE_L1": "1"}),
    ("wide_nch1", {"KDA_SOLVE_WIDE_NCHUNK": "1"}),
    ("wide_nch2", {"KDA_SOLVE_WIDE_NCHUNK": "2"}),
    ("wide_nch8", {"KDA_SOLVE_WIDE_NCHUNK": "8"}),
    ("wu_nch8", {"KDA_WU_NCHUNK": "8"}),
    ("pre_unroll32", {"KDA_PRE_UNROLL": "32"}),
    ("pre_unroll128", {"KDA_PRE_UNROLL": "128"}),
    ("pre_unroll256", {"KDA_PRE_UNROLL": "256"}),
    ("maxh2", {"KDA_PERSIST_LOOP_MAXH": "2"}),
    ("solve_l1+wu8", {"KDA_950_SOLVE_L1": "1", "KDA_WU_NCHUNK": "8"}),
    ("wide2+unroll128", {"KDA_SOLVE_WIDE_NCHUNK": "2", "KDA_PRE_UNROLL": "128"}),
]

gen = torch.Generator(device="cpu").manual_seed(41)
a_log = (torch.randn(H, generator=gen) * 0.2).float().npu()
dt_bias = (torch.randn(H, D, generator=gen) * 0.1).float().npu()
init0 = torch.zeros(1, H, D, D, dtype=torch.float32).npu()

T = int(os.environ.get("SWEEP_T", "32768"))
g2 = torch.Generator(device="cpu").manual_seed(100 + T)
q = torch.randn(1, T, H, D, generator=g2).bfloat16().npu()
k = torch.randn(1, T, H, D, generator=g2).bfloat16().npu()
v = torch.randn(1, T, H, D, generator=g2).bfloat16().npu()
g = torch.randn(1, T, H, D, generator=g2).bfloat16().npu()
bl = torch.randn(1, T, H, generator=g2).bfloat16().npu()
cu = torch.tensor([0, T], dtype=torch.int64).npu()
o = torch.empty_like(q)
s = torch.empty(1, H, D, D, dtype=torch.float32).npu()
qn = F.normalize(q.float(), p=2, dim=-1).bfloat16().contiguous()
kn = F.normalize(k.float(), p=2, dim=-1).bfloat16().contiguous()


def run_once():
    fk_fwd(qn, kn, v.contiguous(), g.contiguous(), bl, SCALE, o,
           a_log, dt_bias, lower_bound=-5.0, gate_mode=1,
           initial_state=init0, final_state=s, cu_seqlens=cu)


print(f"T={T} H={H} D={D}", flush=True)
for name, env in CONFIGS:
    full = dict(os.environ)
    full.update(env)
    # Each config may compile a new RTC variant; run in a fresh process so
    # lru_cache planning and compiled kernels never leak across configs.
    code = (
        "import os,time,torch,torch.nn.functional as F;"
        "torch.npu.set_device(0);import flash_kda_npu;"
        "from flash_kda_npu import fwd as fk_fwd;"
        f"H,D,SCALE,T={H},{D},{SCALE!r},{T};"
        "gen=torch.Generator(device='cpu').manual_seed(41);"
        "a_log=(torch.randn(H,generator=gen)*0.2).float().npu();"
        "dt_bias=(torch.randn(H,D,generator=gen)*0.1).float().npu();"
        "init0=torch.zeros(1,H,D,D,dtype=torch.float32).npu();"
        "g2=torch.Generator(device='cpu').manual_seed(100+T);"
        "q=torch.randn(1,T,H,D,generator=g2).bfloat16().npu();"
        "k=torch.randn(1,T,H,D,generator=g2).bfloat16().npu();"
        "v=torch.randn(1,T,H,D,generator=g2).bfloat16().npu();"
        "g=torch.randn(1,T,H,D,generator=g2).bfloat16().npu();"
        "bl=torch.randn(1,T,H,generator=g2).bfloat16().npu();"
        "cu=torch.tensor([0,T],dtype=torch.int64).npu();"
        "o=torch.empty_like(q);s=torch.empty(1,H,D,D,dtype=torch.float32).npu();"
        "qn=F.normalize(q.float(),p=2,dim=-1).bfloat16().contiguous();"
        "kn=F.normalize(k.float(),p=2,dim=-1).bfloat16().contiguous();"
        "f=lambda:fk_fwd(qn,kn,v.contiguous(),g.contiguous(),bl,SCALE,o,"
        "a_log,dt_bias,lower_bound=-5.0,gate_mode=1,"
        "initial_state=init0,final_state=s,cu_seqlens=cu);"
        "f();torch.npu.synchronize();"
        "p=flash_kda_npu.ascendc.get_last_profile();"
        "t0=time.perf_counter();"
        "f();f();f();f();f();"
        "torch.npu.synchronize();"
        "tw=(time.perf_counter()-t0)/5*1000;"
        "print(f'RESULT {tw:.3f} {p.get(\"pre_gram_ms\",0):.3f} "
        "{p.get(\"solve_ms\",0):.3f} {p.get(\"k2_ms\",0):.3f}')"
    )
    r = subprocess.run([sys.executable, "-c", code], env=full,
                       capture_output=True, text=True, timeout=900)
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT")), None)
    if line:
        _, tw, pre, sv, k2 = line.split()
        print(f"{name:18s} wall={tw:>7s} pre={pre:>7s} solve={sv:>7s} k2={k2:>7s}",
              flush=True)
    else:
        print(f"{name:18s} FAILED: {r.stderr.strip()[-400:] or 'no output'}",
              flush=True)
