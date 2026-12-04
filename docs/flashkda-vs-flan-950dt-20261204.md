# FlashKDA vs flash-linear-attention-npu (FLAN) on Ascend 950DT — head-to-head validation (2026-12-04)

Environment: host-level serving stack, CANN 9.2.1, `fla_npu` 26.9.1 (a5 build,
`flash-linear-attention-npu-a5`), FlashKDA fork `dahai80/FlashKDA`
`npu-softplus-gate` @ `2f8254a` (softplus gate_mode `38197cc` + per-token
log-decay clamp `2f8254a`), Ascend950DT_9582, single card, bf16, H=32,
K=V=128 (Kimi-Linear-48B geometry). Oracle: `_torch_chunk_kda_v2` fp32 torch
bypass extracted from `vllm_ascend/models/kimi_k3.py` (same reference used by
serving). Scripts: `scripts/flashkda_vs_flan_950dt.py`,
`scripts/flan_161002_bisect.py`, `scripts/fkda_prefill_perf_950dt.py`; node
log `/root/klogs/fkda_vs_flan.log`.

## 1. Correctness (softplus path, Kimi-real gate semantics)

| case | FlashKDA out | FlashKDA state | FLAN chunk |
|---|---|---|---|
| real layer-1 dump T=17 | 4.88e-04 | 4.75e-03 | cannot run (§2) |
| synth T=192 | 4.88e-04 | 3.41e-03 | cannot run |
| synth T=192 varlen 4 seqs + random init | 4.88e-04 | 4.61e-03 | cannot run |
| extreme gates (dt_bias x50) T=64 | 4.88e-04 | 6.71e-03, 0 NaN | cannot run |
| extreme gates, FLAN safe_gate semantics | 4.88e-04 | 6.71e-03, 0 NaN | cannot run |
| chunk-chained T=1149 | 4.88e-04 | 4.39e-03, no drift | cannot run |

FlashKDA is error-flat at ~5e-04 across every case including extreme gates —
the per-token clamp keeps worst-case inputs finite without touching normal
ones (§8.4 of the probe report). FLAN chunk could not be exercised on this
stack at all; the container measurements from the #1419 campaign
(flashserve/flash-linear-attention-npu) showed a 7.4e-2 output deviation for
`chunk_kda` against the same fp32 oracle (Finding 1, still open upstream).

## 2. FLAN chunk_kda on host CANN 9.2.1: unsupported at K=V=128

Every call to `fla_npu.ops.ascendc.chunk_kda_fwd` with K=V=128 fails at
`aclnnChunkKdaFwdGetWorkspaceSize` with error 161002, regardless of
configuration. A 10-configuration bisect (raw `torch.ops.fla_npu_stable.
npu_chunk_kda_fwd` with wrapper-equivalent conversions) covering: minimal
defaults, gate-in-kernel on/off, safe_gate, varlen cu_seqlens forms, initial
state in both layouts, output-final-state, l2norm-in-kernel,
beta-sigmoid-in-kernel — all fail 161002. The same call with **K=V=64
succeeds**, and `aclnnChunkKdaFwd*` symbols are present in
`cann-9.2.1/lib64/libopapi.so`. Conclusion: the op exists on this CANN but
its 128-dim configuration is not supported/implemented for this SoC —
precisely the configuration Kimi-Linear (K=V=128) needs.

The container escape hatch does not exist on this node: 950DT containers
cannot open the NPU (kernel policy, see probe report §P3). So on this
deployment FLAN chunk prefill is not runnable, and the last measured FLAN
chunk accuracy remains the container 7.4e-2 deviation.

`recurrent_kda` (decode path) does work on the host stack: T=1/8/17 all
launch and return finite states. Note the node carries FLAN 26.9.1, which
still contains the #1419 recurrent T>1 accuracy defect (8-tokens-per-segment
cap, fixed upstream in FLAN v26.11.0 — not yet in this env).

## 3. Performance

FlashKDA kernel-level prefill latency (single varlen sequence, warmup 3,
timed 10/5, sync-bounded):

| T | latency | tok/s |
|---|---|---|
| 512 | 0.641 ms | 0.80M |
| 2048 | 1.038 ms | 1.97M |
| 8192 | 3.079 ms | 2.66M |
| 16384 | 5.726 ms | 2.86M |
| 32768 | 14.489 ms | 2.26M |

FLAN chunk K=V=128: no measurement possible (§2). Decode T=1 with carried
state: FlashKDA 1.44 ms vs FLAN `recurrent_kda` 1.49 ms — parity; both are
launch-bound at this size, and FLAN recurrent remains the serving decode
path (only FlashKDA's prefill is wired as the serving default).

## 4. En-route findings about FLAN 26.9.1

- Wrapper bug: `if cu_seqlens and not chunk_indices` in
  `fla_npu/ops/ascendc/_stable.py:1319` performs truthiness on Tensors and
  raises `RuntimeError: Boolean value of Tensor with more than one value is
  ambiguous` when called with Tensor inputs. The vllm-ascend serving wrapper
  dodges it by passing host-side lists (`Sequence[int]`), documented at
  `kimi_k3.py:1359`.
- The chunk wrapper silently requires fp32 sigmoided beta from the caller
  (`beta = beta_logits.float().sigmoid()` at `kimi_k3.py:1004`) while the
  FlashKDA path sigmoids in-kernel from raw logits — an asymmetry that cost
  one debugging round here.

## 5. Verdict

For Kimi-Linear-48B (K=V=128) prefill on 950DT host-level serving,
FlashKDA is strictly stronger: it is the only one of the two that runs,
with ~5e-04 accuracy against the fp32 oracle (vs FLAN's 7.4e-2 container
deviation), 2-2.9M tok/s kernel throughput, and it is already the serving
default (`KIMI_KDA_FLASH=1`, RULER-identical to the torch baseline, 4h soak
clean). FLAN keeps two niches: `recurrent_kda` for decode (works on host
stack, parity latency), and the chunk path once (a) its K=V=128 config
lands on host CANN 9.2.1 or a container route opens, and (b) #1419 Finding 1
is fixed — at which point this comparison should be rerun. Filed upstream
2026-12-04: flashserve/flash-linear-attention-npu#1510 (the 161002 gap at
K=V=128, with the 10-config bisect and a question on 26.10/v26.11.0
support) and #1512 (the wrapper Tensor-truthiness bug).
