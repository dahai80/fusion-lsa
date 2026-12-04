import torch

torch.npu.set_device(0)

import fla_npu

print("fla_npu from:", fla_npu.__file__)

from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda

T, H, D = 64, 32, 128
gen = torch.Generator(device="cpu").manual_seed(7)
q = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
k = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
v = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
g = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
beta = torch.rand(1, T, H, generator=gen).float().npu()

try:
    res = chunk_kda_fwd(q, k, v, g, beta, D ** -0.5, 64, layout="BSND",
                        output_final_state=True)
    torch.npu.synchronize()
    print("chunk K=128: OK returns=%d first_shape=%s" %
          (len(res), tuple(res[0].shape)))
except Exception as e:
    print("chunk K=128: FAIL", str(e).splitlines()[0][:130])

st = torch.zeros(1, H, D, D).float().npu().transpose(-1, -2).contiguous()
q1 = q[:, :1].contiguous()
try:
    o1 = recurrent_kda(q1, k[:, :1].contiguous(), v[:, :1].contiguous(),
                       g[:, :1].contiguous(), beta[:, :1].contiguous(), st,
                       layout="BSND", scale=D ** -0.5,
                       use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                       A_log=torch.zeros(H).float().npu(),
                       dt_bias=torch.zeros(H, D).float().npu(),
                       state_v_first=True, inplace_final_state=True)
    torch.npu.synchronize()
    print("recurrent T=1: OK")
except Exception as e:
    print("recurrent T=1: FAIL", str(e).splitlines()[0][:130])
