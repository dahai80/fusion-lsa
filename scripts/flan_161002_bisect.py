import torch

torch.npu.set_device(0)
import fla_npu.ops.ascendc as ac
from fla_npu.ops.ascendc._stable import _op, load as _load
from fla_npu.ops.ascendc._stable import _host_ints, _current_stream_ptr
from fla_npu.ops.ascendc._stable import _char_code

_load()

op = _op("npu_chunk_kda_fwd")
print("schema:", op._schemas)

T, H, D = 64, 32, 128
gen = torch.Generator(device="cpu").manual_seed(7)
q = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
k = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
v = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
g = torch.randn(1, T, H, D, generator=gen).bfloat16().npu()
beta = torch.rand(1, T, H, generator=gen).float().npu()
a_log = torch.zeros(H).float().npu()
dt_bias = torch.zeros(H, D).float().npu()
scale = D ** -0.5


def try_call(tag, **over):
    args = dict(
        q=q, k=k, v=v, g=g, beta=beta, A_log=a_log, dt_bias=dt_bias,
        initial_state=None, cu=[0, T], ci=[0],
        layout="BSND", scale=scale, chunk=64,
        safe_gate=False, lb=-5.0, gate_in=True, vfirst=True,
        eps=1e-6, l2_in=False, beta_in=False, neg=False, exp2=True,
        ofs=False, disrec=False, interm=False,
        qh=None, kh=None, qr=None, kr=None, be=None,
    )
    args.update(over)
    try:
        r = op(args["q"], args["k"], args["v"], args["g"], args["beta"],
               args["A_log"], args["dt_bias"], args["initial_state"],
               _host_ints(args["cu"]), _host_ints(args["ci"]),
               _char_code("npu_chunk_kda_fwd", "layout", args["layout"]),
               args["scale"],
               args["chunk"], args["safe_gate"], args["lb"],
               args["gate_in"], args["vfirst"], args["eps"], args["l2_in"],
               args["beta_in"], args["neg"], args["exp2"], args["ofs"],
               args["disrec"], args["interm"], args["qh"], args["kh"],
               args["qr"], args["kr"], args["be"],
               _current_stream_ptr())
        torch.npu.synchronize()
        print(f"{tag}: OK out={tuple(r[0].shape)}")
        return True
    except Exception as e:
        print(f"{tag}: FAIL {str(e).splitlines()[0][:130]}")
        return False


try_call("base-minimal")
try_call("no-gate-in", gate_in=False)
try_call("vfirst-false", vfirst=False)
try_call("cu-tensor", cu=torch.tensor([0, T], dtype=torch.int64).npu())
try_call("ci-none", ci=[])
try_call("with-init-vfirst",
         initial_state=torch.zeros(1, H, D, D).float().npu())
try_call("with-init-kfirst",
         initial_state=torch.zeros(1, H, D, D).float().npu().transpose(-1, -2).contiguous())
try_call("ofs-true", ofs=True)
try_call("l2-in-true", l2_in=True)
try_call("beta-in-true", beta_in=True)
