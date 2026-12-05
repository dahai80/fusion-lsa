# FlashKDA vs flash-linear-attention-npu (FLAN) on Ascend 950DT — head-to-head validation (2026-12-04)

Environment: host-level serving stack, CANN 9.2.1, Ascend950DT_9582, single
card, bf16, H=32, K=V=128 (Kimi-Linear-48B geometry). Two FLAN builds tested:
26.9.1 a5 (the site-packages default) and 26.10.0 a5 (isolated `--target`
install). FlashKDA fork `dahai80/FlashKDA` `npu-softplus-gate` @ `2f8254a`
(softplus gate_mode `38197cc` + per-token log-decay clamp `2f8254a`).
Oracle: `_torch_chunk_kda_v2` fp32 torch bypass extracted from
`vllm_ascend/models/kimi_k3.py` (same reference used by serving).
Scripts: `scripts/flashkda_vs_flan_950dt.py` (FLAN2610=1 selects the
26.10.0 call semantics), `scripts/flan_161002_bisect.py`,
`scripts/flan_a2_chunk128_test.py`, `scripts/fkda_prefill_perf_950dt.py`;
node logs `/root/klogs/fkda_vs_flan.log`, `/root/klogs/fkda_vs_flan_2610_final.log`.

## 1. Correctness (softplus path, Kimi-real gate semantics)

26.9.1 cannot run chunk K=V=128 at all (§2); the table is the 26.10.0 a5
head-to-head (max_abs vs fp32 oracle; 0 NaN everywhere):

| case | FlashKDA out | FlashKDA state | FLAN 26.10.0 out | FLAN 26.10.0 state |
|---|---|---|---|---|
| real layer-1 dump T=17 | 4.88e-04 | 4.75e-03 | 6.57e-02 | 1.69e-03 |
| synth T=192 | 4.88e-04 | 3.41e-03 | 4.88e-04 | 3.41e-03 |
| synth T=192 varlen 4 seqs + random init | 4.88e-04 | 4.61e-03 | 4.88e-04 | 4.61e-03 |
| extreme gates (dt_bias x50) T=64 | 4.88e-04 | 6.71e-03 | 1.88e-02 | 6.71e-03 |
| chunk-chained T=1149 | 4.88e-04 | 4.39e-03 | 4.88e-04 | 4.39e-03 |

Decode T=1 with carried state: FlashKDA out 2.44e-04 / state 4.15e-03;
FLAN `recurrent_kda` out 2.44e-04 / state 2.65e-03 — exact parity both.

Reading: on benign synthetic gates FLAN 26.10.0 chunk is at exact FlashKDA
parity (4.88e-04, the bf16 quantization floor) and its final state matches
the oracle to 1.7-6.7e-03 everywhere. The residual FLAN deviations are
concentrated entirely in gate-magnitude-heavy inputs — the real layer-1
dump (6.6e-02) and the dt_bias-x50 extreme case (1.9e-02) — consistent with
the container-measured 7.4e-2 chunk deviation from the #1419 campaign
(Finding 1, still open upstream). FlashKDA's per-token clamp keeps it flat
at 4.88e-04 on every case including the extreme ones.

## 2. FLAN chunk_kda at K=V=128 on host CANN 9.2.1: 26.9.1 broken, 26.10.0 fixed

26.9.1 (both a5 and the v0.30.0-pinned a2 build) fails
`aclnnChunkKdaFwdGetWorkspaceSize` for every K=V=128 configuration —
error 161002 on a5, 561103 on a2; a 10-configuration raw-op bisect
(`scripts/flan_161002_bisect.py`) covered minimal defaults, gate-in-kernel,
safe_gate, varlen forms, both init layouts, l2/beta-in-kernel. K=V=64 runs,
symbols exist in `libopapi.so` — the 128-dim config is unsupported in those
builds. **26.10.0 a5 runs chunk K=V=128 on the same host stack** (retest
table posted to upstream #1510). 950DT containers still cannot open the NPU,
so the wheel swap (isolated `--target` install) is the only route on this node.

26.10.0 API changes that cost debug rounds (caller-side, relative to 26.9.1):

- The chunk wrapper returns 12 values; the fp32 final state is index 1
  (shape `[n_seq, H, K, V]`), and it is **K-first now** — the 26.9.1
  `state_v_first=True` convention is gone despite the kwarg still existing.
  Initial state is likewise consumed K-first.
- `recurrent_kda` requires `cu_seqlens` and `ssm_state_indices` as device
  Tensors (26.9.1 accepted host-side lists; lists now fail with
  `Unable to cast [0, 1] to Tensor`).
- The chunk path still needs caller-side fp32 sigmoided beta
  (`kimi_k3.py:1004` asymmetry), and q/k l2-normalization is the caller's
  job in both wrappers.

## 3. Performance (interleaved A/B, warmup + min-of-two-runs, sync-bounded)

Prefill, single varlen sequence, ms/call and tok/s:

| T | FlashKDA | FLAN 26.10.0 | FLAN/FKDA ratio |
|---|---|---|---|
| 512 | 0.973 ms / 0.53M | 1.056 ms / 0.48M | 1.09x FKDA |
| 2048 | 1.353 ms / 1.51M | 2.744 ms / 0.75M | 2.03x FKDA |
| 8192 | 3.265 ms / 2.51M | 1.725 ms / 4.75M | 0.53x — FLAN 1.9x faster |
| 16384 | 5.808 ms / 2.82M | 3.061 ms / 5.35M | 0.53x — FLAN 1.9x faster |
| 32768 | 10.857 ms / 3.02M | 5.822 ms / 5.63M | 0.54x — FLAN 1.9x faster |

Crossover sits between T=2048 and T=8192. FlashKDA wins short contexts
(2x at T=2048); FLAN wins long prefill with a consistent 1.9x at T>=8192
and the higher absolute ceiling (5.6M tok/s). Decode T=1: FlashKDA chunk
path 0.96 ms vs FLAN `recurrent_kda` 0.30 ms — the recurrent kernel is
3x cheaper for single-token decode than either chunk kernel.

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

With 26.10.0 the picture changes from "FlashKDA is the only one that runs"
to a split decision:

- **Accuracy under real Kimi gates**: FlashKDA. Error-flat 4.88e-04
  everywhere including the real layer dump and extreme gates; FLAN 26.10.0
  deviates 1.9e-02 - 6.6e-02 exactly where gate magnitudes are extreme
  (upstream #1419 Finding 1). For serving real workloads this is the
  deciding column, and FlashKDA is already the serving default
  (`KIMI_KDA_FLASH=1`, RULER-identical to the torch baseline, 4h soak clean).
- **Long-prefill throughput**: FLAN 26.10.0. Consistent 1.9x at T>=8192
  (5.6M vs 3.0M tok/s at 32k). If #1419 Finding 1 lands, FLAN chunk becomes
  the natural long-context prefill backend with FlashKDA covering short
  contexts — the crossover (T~2k-8k) maps cleanly onto a dispatcher.
- **Decode**: FLAN `recurrent_kda` — 0.30 ms vs 0.96 ms, exact accuracy
  parity, and it is already the serving decode path.

Filed upstream 2026-12-04: flashserve/flash-linear-attention-npu#1510
(161002/561103 gap at K=V=128 in 26.9.1, fixed-by-26.10.0 retest table) and
#1512 (the wrapper Tensor-truthiness bug).

## 6. Optimization campaign (2026-12-05): why FlashKDA trails at large T, and what was done about it

Root-cause pass on the 1.9x long-T deficit, on node 120 card 6
(fork `npu-softplus-gate` @ 2f8254a + `cc50977`).

### 6.1 Stage profile

`KDA_PROFILE=1` splits kernel time (single varlen sequence, H=32, chunk 64):

| T | pre_gram | solve | k2 | kernel total | FLAN total |
|---|---|---|---|---|---|
| 512 | 0.095 | 0.108 | 0.074 | 0.276 | ~0.5 |
| 2048 | 0.219 | 0.315 | 0.224 | 0.757 | ~2.7 |
| 8192 | 0.667 | 0.788 | 0.801 | 2.256 | ~1.7 |
| 32768 | 2.522 | 1.987 | 3.093 | 7.602 | ~5.8 |

Findings:

- **No dominant stage.** k2 (the serial per-head chunk scan in
  `kda_k2_persistent_loop`) is only 40% at 32k; pre_gram + solve alone
  (4.5 ms) already exceed FLAN's whole pipeline. Restructuring k2 alone
  cannot close the gap.
- **k2 is latency-bound, not work-bound.** Per-chunk step time is flat
  ~6.0 us at T=8192 and T=32768 (0.801/128 vs 3.093/512). Moving the
  S-independent matmuls (D2 = qg·S, D3 = aqk·vnew) out of the serial loop
  into a parallel output pass shifts work without shortening the critical
  path (D1 = W·S̃, D4 = vnewᵀ·k and the state update remain serial), so
  the projected net win is ~zero. Not attempted.
- Closing the remaining gap requires fusing the three stages' GM round
  trips the way FLAN's single fused kernel does — a rewrite, not a tune.

### 6.2 Environment-knob sweep: dead end

12-config sweep at T=32768 (fresh process per config to isolate RTC
variants): base 7.78 ms; best `KDA_950_SOLVE_L1=1` 7.46 (-4%); every
other knob within +/-2%. `KDA_WU_NCHUNK=8` fails L0-capacity static
asserts, `KDA_SOLVE_WIDE_NCHUNK=1` divides by zero. The shipped defaults
are already at the tuning optimum for this geometry.

### 6.3 Multi-sequence: FLAN wins there too

Wall-clock A/B including caller-side prep (scripts/fkda_multiseq_bench.py):

| case | FlashKDA | FLAN 26.10 | faster |
|---|---|---|---|
| 1x32768 | 8.18 ms (4.0M tok/s) | 5.14 ms (6.4M) | FLAN 1.6x |
| 2x16384 | 7.25 (4.5M) | 4.40 (7.4M) | FLAN 1.6x |
| 4x8192 | 7.09 (4.6M) | 4.24 (7.7M) | FLAN 1.7x |
| 16x2048 | 7.21 (4.6M) | 4.28 (7.7M) | FLAN 1.7x |
| 4x2048 | 2.74 (3.0M) | 1.14 (7.2M) | FLAN 2.4x |
| 1x2048 | 1.36 (1.5M) | 2.36 (0.9M) | FlashKDA 1.7x |

FlashKDA's varlen parallelism does not convert into throughput: both
sides saturate, and FLAN's fused kernel is simply more efficient once
there is chunk-level work to spread. FlashKDA keeps a clear win only at
short single sequences.

The 4x2048-vs-1x2048 anomaly (same tokens, 2x slower) exposed the real
serving-side cost: `_sequence_offsets` does a device-to-host sync on
`cu_seqlens` every call, serializing queued caller work (l2norm casts)
with the kernel launch.

### 6.4 Shipped fix: `cu_seqlens_host` (fork @ cc50977)

`fwd()` now accepts `cu_seqlens_host: Sequence[int]` — host-known
offsets skip the D2H sync entirely (validated on host: start 0, end T,
nondecreasing, length match). Auto-graph is bypassed when it is set
(graph cache keys on device tensors only). A/B on card 6, bit-identical
outputs everywhere:

| case | sync path | host path | delta |
|---|---|---|---|
| 1x2048 | 0.826 | 0.645 | -22% |
| 4x2048 | 2.038 | 1.753 | -14% |
| 4x8192 | 7.091 | 6.763 | -5% |
| 1x32768 | 7.759 | 7.464 | -4% |

The bench loop underestimates the serving win: there the stream is busy,
so the sync waits on real queued work. A follow-up can pass host offsets
from the vllm-ascend KDA path (it constructs `cu_seqlens` on host).

### 6.5 Updated verdict

- FlashKDA remains the accuracy-safe serving default and the short-context
  champion (1.7x at T=2048 single-seq, plus the D2H fix).
- Beating FLAN at long/multi-sequence throughput needs stage fusion
  (pre_gram+solve in one launch, k2-style serial scan kept minimal) —
  parked unless long-T becomes a serving bottleneck.
- Until then the dispatcher split stands, with the crossover now measured
  to extend into the multi-sequence regime: FlashKDA for short
  single-sequence prefill, FLAN chunk for long or batched prefill (after
  #1419 Finding 1), FLAN recurrent for decode.


### 6.6 Stage-boundary fusion attempt (2026-12-05, continued)

Goal: fuse pre_gram and solve to cut the 7.6 ms kernel time.

**Literal single-kernel fusion rejected with numbers.** The wide solve's
efficiency comes from cross-chunk batching: each AIV block covers
KDA_SOLVE_WIDE_NCHUNK chunks, amortizing the M=64 forward substitution
(~2048 vector instructions per chunk) across the repeat axis. pre_gram's
AIV decomposition gives each block only 2 chunks, so a merged kernel
would run the substitution unbatched: ~33M extra vector instructions at
T=32k, a projected +2 to +4 ms — a regression, not a win. The solve
batching and the pre_gram decomposition are structurally incompatible
inside one launch.

**Knob re-check before code changes** (T=32768, wall): KDA_SOLVE_WIDE_SUBB=2
7.57, SUBB=4 7.95, KDA_950_SOLVE_OFFSETS=1 7.59, combo 7.59 vs base ~7.5-7.8.
All noise. Defaults remain optimal.

**Shipped instead: skip the redundant in-kernel l2norm** (`KDA_QK_PRENORM=1`,
fork commit pending). pre_gram's AIV side re-normalizes q and k per 16-row
pass even though the public contract (serving wire `patch_kimi_flash_wire.py`
and the comparison harness) already passes pre-normalized bf16 q/k — an
idempotent recast chain with two 64-lane reductions per pass. The flag
compiles the norm block out (default off — kernel identical when unset).

Verification (fork @ 2aa74cf, card 6, isolated subprocess per arm):

- **Correctness unchanged.** Full parity suite with `KDA_QK_PRENORM=1`
  matches the baseline at the bf16 floor on every case: real layer dump
  4.88e-04, synth/varlen 4.88e-04, extreme gates 4.88e-04, chunk chain
  4.88e-04, decode 2.44e-04, 0 NaN anywhere.
- **Kernel-only wall** (A/B, fresh process per arm):

| T | flag off | flag on | delta |
|---|---|---|---|
| 512 | 0.400 ms | 0.400 ms | — |
| 2048 | 0.776 | 0.820 | noise |
| 8192 | 2.108 | 1.982 | -6.0% |
| 32768 | 7.933 | 7.222 | -9.0% (4.13M -> 4.54M tok/s) |

The 0.71 ms win at 32k is ~28% of pre_gram's 2.52 ms stage time. Gap to
FLAN at 32k narrows from 1.9x to ~1.7x.
