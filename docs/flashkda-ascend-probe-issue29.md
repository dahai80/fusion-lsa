# FlashKDA AscendC backend — reproduction + 950DT adaptation assessment (issue #29)

Status of the four probe items from
[dahai80/fusion-lsa#29](https://github.com/dahai80/fusion-lsa#29): audit of
[MoonshotAI/FlashKDA](https://github.com/MoonshotAI/FlashKDA) PR #37 (AscendC NPU
backend), 950-class delta, training-side gap, and ecosystem fit. Assessment only —
no fork-and-fix; upstream contribution is a separate decision.

Provenance: FlashKDA `master@b8a96a6`, PR #37 head `28c7536` (44 files, +8190/−0,
single squashed commit, zero reviews as of 2026-12-02); fla-org/flash-linear-attention
`main` HEAD 2026-12-01; flashserve/flash-linear-attention-npu (fla_npu) main 2026-12-01.
All code claims cited by `path:line` against those revisions.

## TL;DR verdict

**GO on 950 adaptation, NO-GO on building a training path from FlashKDA.**

- PR #37 is **not A3-only** as assumed: it already ships a 950 path
  (`csrc/ascendc950/`) and reports measured 950DT numbers (3.64–6.19x vs FLA
  `chunk_kda`, measured 2026-11-16 on `Ascend950DT_9582`, CANN 9.2.0). The 950
  delta list is therefore mostly "already done" — see gap matrix.
- The "no NPU KDA backward exists anywhere" premise is **outdated**: fla_npu has a
  complete AscendC `chunk_kda_bwd` (~360 files, A2/A3 + A5 V2 interface), and
  upstream FLA ships Triton-Ascend KDA backward kernels. What is missing is only an
  autograd wire-up (a thin adapter, not a kernel project) plus two A5 restrictions.
- FlashKDA itself is forward-only and inference-gated on both CUDA and NPU — it can
  never be the training path.
- Main risk for the serving path: fla_npu #1419 Finding 1 (chunk_kda per-token
  output deviation) is still open and is disqualifying for both training-grade loss
  and our current bypass-retirement plan.

## 1. Code audit — PR #37 end to end

### 1.1 Repo shape and packaging reality

- Master is CUDA-only and **forward-only**: `csrc/smxx/fwd_kernel1.cuh`,
  `fwd_kernel2.cuh`, `fwd_launch.cu`; `csrc/fwd.h:4` is a single templated
  `launch_fwd<D, ...>`; BF16 is the only operand dtype (`csrc/fwd.h:11`).
- PR #37 is **fully additive**: all 44 changed files live under `flash_kda_npu/`;
  the root `setup.py`, `flash_kda/`, `csrc/` are untouched. The NPU backend
  installs as a separate wheel `flash-kda-npu`
  (`flash_kda_npu/setup.py:28-33`), not via the RFC's proposed conditional root
  build.
- Caveat: the PR body's build table ("CUDA enabled, NPU disabled → no NPU files";
  "both enabled → both backends") describes behavior the diff does not implement —
  verified, master `setup.py` has no NPU/ASCEND branch. The integration story in
  the PR text overstates the diff.
- The wheel also installs a `flash_kda` compat shim
  (`flash_kda_npu/compat/flash_kda/__init__.py:10-32`) that shadows the CUDA
  package's module name in the same environment and dispatches only to NPU.
- RFC #36 (2026-10-12) matches the delivered design on chunk=64, `lower_bound=-5`,
  BF16 ops with FP32 state, D=128. It diverges on build system (RFC: CMake +
  `TORCH_LIBRARY`/PrivateUse1; delivered: torch `CppExtension` + ACL RTC runtime
  compile) and fallback (RFC §4.3: fall back to Triton; delivered: explicit
  **no fallback** — "Input, import, compilation and launch failures propagate to
  the caller", `flash_kda_npu/kda_fwd.py:159-163`).

### 1.2 Architecture of the NPU backend

Forward pipeline: Pre-Gram (mixed AIC+AIV) → Solve/W/U (AIV wide-solve + AIC
assemble/Cube) → persistent K2 recurrence (mixed, device-side loop over chunks
with FP32 state resident in UB).

- Python scheduler `flash_kda_npu/ascendc.py` (920 lines): geometry fixes at
  import (`ascendc.py:22-58`), stream-overlapped solve slices
  (`ascendc.py:367-463`), persistent-grid planners (`ascendc.py:150-331`), RTC
  source assembly per arch (`ascendc.py:500-543`).
- Host launcher `flash_kda_npu/csrc/flash_kda.cpp` (212 lines): ACL RTC compile
  (`flash_kda.cpp:135-155`), ELF AICORE binary load (`flash_kda.cpp:159-166`),
  raw `aclrtLaunchKernelWithArgsArray` with an engine-type attr
  (`flash_kda.cpp:200-209`). No torch dispatch; one pybind entry.
- Device kernels in two sets: `csrc/ascendc/` (shared baseline; runs on A3 and on
  950 with `#ifdef KDA_ARCH_950` callouts) and `csrc/ascendc950/` (950-only
  overrides selected at RTC time: `common.h`, `pre_gram.h`, `solve.h`, `state.h`,
  `fwd_kernel1_pre_gram_cv.cpp`, `fwd_kernel1_solve_l1.cpp`, `fwd_kernel2_cv.cpp`).
- Arch selection: runtime soc string decides both compile target and kernel
  source set (`device_config.py:17-18`, `ascendc.py:504-543`,
  `flash_kda.cpp:59-65`).

### 1.3 Hardware-assumption inventory

**Compile target / toolchain.** `CurrentTargetOption()`: soc name starting
`Ascend950` → `--npu-arch=dav-3510`; anything else → `--npu-soc=<soc>` verbatim
(`flash_kda.cpp:59-65`). No hardcoded SKU beyond the `Ascend950` prefix and
`dav-3510`. CANN home from `ASCEND_HOME_PATH` (`flash_kda.cpp:91-112`); RTC APIs
(`aclrtcCompileProg`, `aclrtBinaryLoadFromData` with
`ACL_RT_BINARY_MAGIC_ELF_AICORE`) are recent CANN; tested floors CANN 9.1.0 (A3)
and 9.2.0 (950). `KDA_RTC_OPTS` escape hatch at `flash_kda.cpp:114-120`.

**Unified Buffer budget.** 192 KiB per-AIV UB assumed on A3 in four places
(`ascendc.py:24,46-50`; `fwd_kernel1_pre_gram.cpp:16-18`;
`fwd_kernel2_persistent.cpp:377`). 950 uses a larger budget with a compile-time
guard: `static_assert(STAGING_BYTES <= 256 * 1024, ...)` under `KDA_ARCH_950`
(`fwd_kernel1_solve_wide.cpp:39-41`); 950 L1 slots
`static_assert(2 * PerSlot <= 512 * 1024, ...)` (`ascendc950/pre_gram.h:194`).
Devices with < 192 KiB AIV UB would need `KDA_CHUNK` lowered (16/32/64 supported
via env var).

**Core topology / scheduling.** Task types declared in-kernel
(`KERNEL_TYPE_MIX_AIC_1_2`, `AIV_ONLY`, `AIC_ONLY`); in-kernel task type, not the
launch attr, drives the AIC/AIV split. Core counts queried at runtime with
conservative fallbacks (`_aic_core_count` → device property → env `KDA_AIC_CORES`
→ 20 on non-950; `_aiv_core_count` → `2 * AIC`). Grid sizing fully derived from
these counts — no A3-specific wave math baked in. Measured: A3 = 24 Cube/48
Vector; 950DT = 32 Cube/64 Vector. On 950, a mismatched geometry is a hard error:
`device_config.py:33-34` raises "unverified 950 core geometry" unless
`vector == 2 * cube`. Nothing addresses dies/HCCS — the device is treated as one
torch_npu device.

**Inter-engine sync.** Hardcoded cross-core flag IDs (pre-gram `FL_READY=8`,
`FL_DONE=9`; K2 `FL_C1..FL_R=0..3`), level-flags-not-counters documented
in-kernel. Host-side workaround: `torch.npu.synchronize()` after creating
mask/eye tensors because "torch_npu does not order every elementwise op against
the raw aclrtLaunchKernel calls" (`ascendc.py:90-94, 578-583`) — a
correctness-relevant runtime gap on any torch_npu version.

**Cube ISA / data-path variants (the real A3-vs-950 delta).** A3 path uses
`FixpipeParamsV220` for L0C write-back and 910B-class fractal layouts. 950 path
uses `FixpipeParamsArch3510` (`ascendc950/common.h:43,72`, `solve.h:87`) plus two
documented dav-3510 behavior differences: L0A orders the fractal grid by K then M
(fixed by an MTE1 load permutation, `common.h:8-15`) and L0C→L1 NZ dstStride is a
column-block pitch in elements (`solve.h:82-90` — "enabled only after its own
routing microtest", i.e. validated by microbenchmark, not API docs). Optional
950-only data paths: direct UB→L1 MTE3 route, L0C→UB direct to AIV. Feature
toggles (env, defaults measured for chunk 64 only): `KDA_950_SOLVE_VF=1`,
`KDA_950_DIRECT_CV=1`, `KDA_950_PREFIX_VF=1`, `KDA_950_ROW_VF=1`, plus six
off-by-default toggles (`ascendc.py:33-45`).

**Chunk-64 solve split.** `SOLVE_WIDE_SUBB = 2` for chunk ≥ 64 — the 64×64
triangle solved as two 32×32 diagonal blocks with Cube-side coupling
(`fwd_kernel1_solve_wide.cpp:18-19`); vector repeat-stride hardware limit of 255
respected (`:22-24`); 950 masked-store padding `VF_PADDING=256` because "Masked
stores only publish M lanes; aligned VF loads may read a full register"
(`:27-31`) — a 950 vector-unit behavior assumption.

**Dtype paths.** BF16-only operands end to end (`ascendc.py:593-603`); `g` BF16
or FP32; beta/A_log/dt_bias/initial-state FP32; D=128 hardcoded
(`ascendc.py:55`). **No fp8/MXFP4/fp16-Neumann anywhere** (repo-wide grep empty).
The RFC's fp16-Neumann discussion describes the *CUDA* strategy; the NPU path
keeps FP32 state resident in UB with BF16 Cube operands, and explicitly does not
claim CUDA/NPU bitwise equality. FP32-resident state is the main claimed accuracy
advantage over CUDA's bf16 state.

**Graph capture.** `flash_kda_npu/graphs.py` — torch_npu graph capture for fixed
shapes, opt-in via `KDA_AUTO_GRAPH=1`. Host-level only, no arch assumptions.

### 1.4 What the NPU path skips vs CUDA

| Feature | CUDA (master@b8a96a6) | NPU (PR #37) |
| --- | --- | --- |
| Backward | Absent (fwd-only kernels) | Absent ("Backward: Not implemented") |
| D ≠ 128 | Supported via template `D` | Hard-rejected (`kda_fwd.py:69-70`) |
| Non-BF16 q/k/v | bf16 only | bf16 only |
| Varlen | `cu_seqlens` | `cu_seqlens` + partial chunks + empty-seq state rules |
| State dtype | bf16 storage | FP32 resident; final BF16/FP32 |
| Chunk | 16 (RFC §3.1) | 16/32/64, default 64 |

Net: no feature regression vs CUDA except fixed D=128; the NPU backend is *more*
capable on varlen/partial chunks.

## 2. 950-class gap matrix (A3 vs 950DT)

Contrary to the working assumption that PR #37 is A3-only, it already ships and
reports a 950 path (`BENCHMARK_950.md`, `docs/20261114-950-performance-accuracy.md`,
measured 2026-11-16 on `Ascend950DT_9582`, CANN 9.2.0, torch_npu 2.10.0). The
issue-#29 delta list is therefore mostly "already done":

| # | Item | Status for 950DT | Rating |
| --- | --- | --- | --- |
| 1 | RTC target `--npu-arch=dav-3510` for any `Ascend950*` soc (`flash_kda.cpp:59-65`) | Done; `dav-3510` is the only 950 target name present | Already done (mechanical) |
| 2 | Fixpipe params `FixpipeParamsArch3510` replace `FixpipeParamsV220` (`common.h:43,72`, `solve.h:87`) | Done, gated by `KDA_ARCH_950` | Already done (moderate — ISA detail) |
| 3 | dav-3510 L0A K-major fractal ordering (`common.h:8-15`) | Done via MTE1 permutation | Already done (moderate) |
| 4 | dav-3510 L0C→L1 stride semantics (`solve.h:82-90`) | Done; validated by routing microtest, not API doc | Already done (moderate; fragile across CANN updates) |
| 5 | UB budget: A3 192 KiB sizing vs 950 ≤ 256 KiB static_assert (`solve_wide.cpp:39-41`) | Done; 950 defaults exploit the larger budget | Already done (mechanical) |
| 6 | Core geometry: dynamic query + strict `vector == 2 * cube` on 950 (`device_config.py:33-34`) | Works for 32/64; a future SKU with a different ratio is rejected at runtime | Mechanical to relax |
| 7 | CANN floor: tested CANN 9.2.0 / torch_npu 2.10.0 (`BENCHMARK_950.md:12-13`) | Matches our stack era (CANN 9.2.1). **Driver 25.1.rc3 compatibility not mentioned anywhere in the repo** — must be validated on the target stack | Unknown (mechanical test) |
| 8 | `Ascend950` soc-prefix matching (`device_config.py:18`) | `Ascend950DT_9582` matches; a future SKU not starting `Ascend950` silently takes the A3 path and fails at RTC compile | Mechanical (defensive) |
| 9 | Dtype: no fp8/MXFP4 usage on either backend (BF16-only everywhere) | Nothing to do; MXFP4 K/V quant would be new kernel work | Research-grade (out of scope) |
| 10 | Backward pass | Absent on both backends | Research-grade (out of scope) |

Practical read: the code is already 950-first (the 950 CV/VF variants are the
default fast path at chunk 64); the A3 shares the baseline kernels. The genuinely
hardware-coupled surface is small: `FixpipeParamsV220/Arch3510`, fractal load
ordering, UB/L1 sizing constants, and the 2:1 AIC:AIV assumption.

## 3. Reproduction status

**Blocked-with-reason: no 910C-class (A3) hardware reachable from this repo;
CUDA reproduction not attempted (native CUDA compilation untested upstream and
no SM90+ device available).** The reported numbers are author-run; methodology
was audited instead:

- A3 (2026-10-21): `Ascend910_9382`, CANN 9.1.0, torch_npu 2.9.0.post6, FLA 0.6.0
  pinned `15396e6`, Triton Ascend 3.2.2; B=1, T=8192, D=128, chunk 64; 5 warmups
  + 20 iters × 3 repeats, mean of 60 NPU Event samples. Result: 8.32–9.69x vs FLA
  `chunk_kda`, 4.92–5.29x vs FLA GDN — **same-device Triton-Ascend baseline, not
  CUDA**. `FLA_FLASH_KDA=0` guards against FLA dispatching back to FlashKDA.
- 950 (2026-11-16): `Ascend950DT_9582`, CANN 9.2.0, same protocol: 3.64–6.19x vs
  `chunk_kda`, 2.75–3.71x vs GDN (`BENCHMARK_950.md:35-47`).
- Honesty markers: compilation/warmup excluded but conversions, allocations,
  metadata processing and launches inside the public call remain timed
  (`BENCHMARK_950.md:50-53`); explicitly "not whole-model inference speedups";
  packed-input timings include a device→host sync
  (`kda_fwd.py:89` `cu_seqlens.detach().cpu().tolist()`), disclosed.
- Reproducibility: harness in-tree (`flash_kda_npu/benchmarks/`), full
  pinned-dependency install commands in both benchmark docs. Reproducible as-is
  on matching hardware + CANN + pinned FLA revision; nowhere else (no CPU/CUDA
  fallback).
- Accuracy methodology: independent CPU FP64 reference
  (`flash_kda_npu/tests/torch_ref.py`), 10-distribution gate sweep, global output
  RMS threshold 0.5% — **max observed 0.499272%, i.e. 0.0007pt of margin**, with
  two final-state warnings disclosed. Tests are hardware-gated; no NPU CI in the
  diff.

Methodology verdict: honest and reproducible on matching hardware, but the
headline ratios are vs Triton-Ascend, the accuracy gate has near-zero margin, and
the packed-input numbers are implementation-specific.

## 4. Training-side gap: KDA backward on Ascend

**Corrected premise.** A native NPU KDA backward exists in fla_npu
(`fla/ops/ascendc/kda/chunk_kda_bwd/`, ~360 files: `op_host/`, `op_kernel/`,
aclnn entries `aclnn_chunk_kda_bwd{,_v2}`), and upstream FLA ships Triton-Ascend
KDA backward kernels (`fla/ops/kda/backends/triton_ascend/chunk_bwd.py`).
What does **not** exist: any FlashKDA backward (both the CUDA CUTLASS backend and
PR #37 are forward-only, inference-gated — `flash_kda.py:72-73`), and an autograd
wire-up of fla_npu's backward into FLA's registry.

**Interface** (`chunk_kda_bwd/docs/api.md`): non-compatible V2, returns
`(dq, dk, dv, db, dg, dh0, dA, dbias)`; single `layout` param
(BSND/BNSD/TND/NTD, default BNSD); BF16-only; gate mode only
`use_gate_in_kernel=True` with FP32 `A_log`. Two modes:
`disable_recompute=True` consumes forward-saved `gk/w/qg/kg/v_new/h`, else
Recompute/FwdH restores them. Stages: Prepare → Dhu (reverse state scan) →
Finalize (merge dq/dk/dv/db, gate + param grads, fused L2Norm backward).

**Platform limits:** A2/A3 support fused beta-sigmoid backward; **A5 V2 reserves
the interface only** — `beta_eff=None`, `use_beta_sigmoid_in_kernel=False`,
`allow_neg_eigval=False` mandatory on A5 (sigmoid handled outside the op),
`safe_gate=True` required.

**Backward decomposition** (upstream `fla/ops/kda/chunk_bwd.py:535-727`), which
defines the minimal kernel set:

1. `chunk_kda_bwd_dAv`: `dAqk = do @ v_new^T`, `dv = Aqk @ do` — two batched
   GEMMs reusing forward `Aqk`/`v_new`.
2. `chunk_gated_delta_rule_bwd_dhu`: reverse chunk-state scan producing `dh`,
   `dh0`, `dv` correction — the sequential piece; already ported in fla_npu.
3. `chunk_kda_bwd_wy_dqkg_fused`: from `dh`, produce `dq,dk,dv,db,dg,dAkk` — the
   transposed triangular/WY solve; highest-risk new kernel if ported from scratch.
4. `chunk_kda_bwd_intra`: intra-chunk quadratic-term gradients, including the
   beta sigmoid derivative and strict-lower-triangular dA masking.
5. `chunk_gate_cumsum_bwd`: reverses the chunk-local cumsum into per-token `dg`,
   then chain-rules through the gate into `dA_log`, `dt_bias`.

fla_npu's AscendC backward maps exactly onto this: Prepare ≈ (1), Dhu ≈ (2),
Finalize ≈ (3)+(4)+(5).

**Feasibility verdict for chunked-recompute + activation-offload training on
Ascend:**

- LoRA-style and full-finetune have identical kernel requirements (trainable
  projections sit at q/k/v/gate/beta inputs); the only difference is whether
  `dA/dbias` are consumed or dropped. The op already returns them as optional
  FP32 outputs.
- Lowest-friction implementation is **not** a new kernel set but fla_npu's
  existing `chunk_kda_bwd` wrapped in a `torch.autograd.Function`; FLA's
  `ChunkKDAFunction` (`fla/ops/kda/chunk.py:24`) plus
  `chunk_bwd.py:535-563` is the template — the fla_npu V2 contract matches it
  one-to-one. This is a thin adapter, not a kernel project.
- Remaining work for a training path: (a) A5 backward requires `safe_gate=True`
  and excludes beta-sigmoid backward (do sigmoid fwd/bwd outside the op on A5, or
  use A2/A3); (b) use the V2 recompute mode to avoid round-tripping the
  head-major saved intermediates through the checkpoint; (c) **resolve fla_npu
  #1419 Finding 1 first** — an unresolved output-path deviation is disqualifying
  for training-grade loss accuracy even though final states match.
- Fallback if fla_npu backward is unusable on a given platform: upstream FLA's
  `TritonAscendBackend` KDA backward — a compile-based NPU path with no new
  AscendC work, at Triton-Ascend performance.

## 5. Ecosystem fit: where a 950 kernel lands with least friction

**FLA upstream** (canonical: fla-org/flash-linear-attention, MIT) exposes
`chunk_kda` / `fused_recurrent_kda` and has a mature backend abstraction
(`fla/backends.py`): `BaseBackend` with `backend_type`/`package_name`/`env_var`/
`priority`/per-call `verify()` (`fla/backends.py:32-99`), `BackendRegistry.dispatch`
with default-Triton fallback wrapped in `torch.compiler.disable`
(`:165-205`), per-entry-point registration `@register(chunk_kda)`
(`:218-222`). Built-ins: `TritonAscendBackend` (priority 0, available when
`IS_NPU`), `TileLangBackend`, `GluonBackend`, `FlashKDABackend` (already merged
upstream for the CUDA CUTLASS path: inference-only, bf16, K=V=128, no GVA,
`use_gate_in_kernel` + `use_qk_l2norm_in_kernel` + `use_beta_sigmoid_in_kernel`
all True, `state_v_first=True`, `safe_gate=True`, gated by `FLA_FLASH_KDA`,
`fla/ops/kda/backends/flash_kda.py:25-100`).

**fla_npu** (flashserve/flash-linear-attention-npu) is the AscendC port consumed
by vllm-ascend (PR #17664 replaced bundled KDA ops with `fla_npu.ops.ascendc`
imports). Its forward `ChunkKdaFwd` is a 4-stage pipeline (PR228), validated 16
cases vs CPU FP32 (cosine 0.99998–0.99999, abs ≤ 1.55e-5) and re-validated vs
FLA Triton on A2/A5 (max abs 4.77e-7 o / 6.4e-6 state), A5 latency ~7.2% below
the Triton path on the target case.

**vLLM-Ascend integration surface is one 112-line adapter**,
`vllm_ascend/ops/kda.py`: `run_recurrent_kda(...)` and `run_chunk_kda(...)`
with the fixed contract — BSND layout, chunk_size 64, `safe_gate`/
`lower_bound=-5.0`, `use_gate_in_kernel=True` with flattened FP32 `A_log` +
`dt_bias`, `state_v_first=True`, `cu_seqlens` + canonical `chunk_indices`,
return `(o, final_state)`. Callers: Kimi K3 (`vllm_ascend/ops/kimi_kda.py`)
and GLM5Next. Because `run_chunk_kda` is a single choke point, an alternate
backend slots in there without touching model code. FlashKDA PR #37's backend
already matches several conventions (safe-gate, gate-in-kernel, compat shim).

**SGLang adoption claim verified:** `python/sglang/srt/layers/attention/linear/
kernels/kda_flashkda.py` wraps the external `flash_kda` CUTLASS package in a
kernel-dispatcher family; correctness test
`test/registered/attention/test_kda_prefill_flashkda.py` validates against the
Triton safe-gate reference (`lower_bound=-5`, SM90+, K==V==128, HV==H), currently
disabled in public CI. RFC #36's "adopted by SGLang, 1.3–4.6x over Triton"
claim is consistent with the code.

**Least-friction landing zones:**

- Serving kernel for 950-class: **fla_npu** (already the vllm-ascend-consumed
  backend with a defined BSND/safe-gate/chunk-64 contract), or upstream FLA via
  `@register(chunk_kda)` if Triton-Ascend-adjacent. FlashKDA PR #37 targets the
  `flash_kda.fwd` interface with 950 kernels but is unmerged and forward-only.
- Training path: fla_npu `chunk_kda_bwd` + a thin autograd adapter (§4).

## 6. Risks

1. **Review vacuum**: 8190 lines of intricate, UB-budget-coupled AscendC landed
   as one squashed commit with zero review comments; the code itself flags
   fragility ("Buffer placement is layout-sensitive on this CANN runtime;
   changes ... need hardware validation", `fwd_kernel1_pre_gram.cpp:4-6`).
2. **CANN-version coupling**: undocumented behavioral assumptions (L0A ordering,
   L0C stride semantics, masked-store lane publication) validated by microtest on
   exactly two stacks (CANN 9.1.0/9.2.0). Any CANN upgrade can silently change
   them; no runtime probe guards these.
3. **Accuracy margin**: gate-sweep output RMS 0.499272% against a 0.5% threshold;
   the PR itself warns this "does not establish the same margin for every input".
4. **PR-body/packaging mismatch**: the "shared entry point / both-backends wheel"
   narrative is not in the diff; installing `flash-kda-npu` shadows the
   `flash_kda` module name via the compat shim.
5. **Single-maintainer / no CI**: hardware-gated tests, no NPU CI (RFC §8.1 left
   open; the PR does not resolve it).
6. **fla_npu #1419 Finding 1 open**: chunk_kda per-token output deviation up to
   ~100% relative on live serving captures — blocks both our bypass retirement
   and any training-grade use of the fla_npu forward.

Explicitly unverified: CANN header enum value of `ACL_RT_ENGINE_TYPE_AIC` (engine
attr `0` at `ascendc.py:349` assumed to be AIC); driver-version floor (25.1.rc3
or otherwise — not stated in the repo); whether `aclrtGetSocName()` on the tested
A3 literally returns `Ascend910B3`; torch_npu device-property semantics on
dual-die A3.

## 7. Recommendation

**GO on 950 adaptation — but via the existing 950 path, not a new port.** PR #37
already contains a measured 950DT path (3.64–6.19x vs FLA `chunk_kda` on
`Ascend950DT_9582`). The highest-value next steps:

1. **Reproduce on our 950DT stack** (CANN 9.2.1, driver 25.1.rc3): build the
   `flash-kda-npu` wheel, run the in-tree correctness gate + `bench_fwd.py` on a
   free card, and diff against `BENCHMARK_950.md`. Driver-version compatibility
   is the one genuinely unknown item (§2 row 7).
2. **If parity holds**, prototype `run_chunk_kda` dispatch to FlashKDA behind the
   existing adapter choke point and compare end-to-end TTFT against our fp32
   torch chunk bypass (v2, 33.8k tok/s standalone at T=8192) — the kernel claims
   3.6–6.2x over fla_npu's chunk path, which would be a >10x step vs our bypass.
   Keep the fla_npu path as fallback; PR #37 is unmerged with zero review.
3. **Stay engaged on fla_npu #1419** — Finding 1 gates both our chunk-bypass
   retirement and any training use of the forward.

**NO-GO on building a training path from FlashKDA** — it is forward-only by
design on both backends. The training gap is narrower than the issue assumed:
fla_npu has a complete AscendC KDA backward; the missing piece is a thin
autograd adapter (template exists one-to-one in upstream `ChunkKDAFunction`),
with two known A5 restrictions (no beta-sigmoid backward, `safe_gate` mandatory)
and the #1419 Finding 1 blocker. A chunked-recompute + activation-offload scheme
is compatible with the V2 recompute mode (checkpointed set is only
`q,k,v,beta,do` + `Aqk/Akk`), so the repo's long-sequence hybrid-training
approach carries over without new kernel work.

## Appendix: sources read

- MoonshotAI/FlashKDA `master@b8a96a6` (full tree), PR #37 diff (44 files, head
  `28c7536`), RFC #36, PR reviews/comments (none exist).
- fla-org/flash-linear-attention `main` 2026-12-01: `fla/backends.py`,
  `fla/ops/kda/*` (chunk, chunk_fwd, chunk_bwd, naive, backends/),
  `fla/ops/kda/backends/flash_kda.py`, `fla/ops/kda/backends/triton_ascend/*`.
- flashserve/flash-linear-attention-npu `main` 2026-12-01:
  `fla/ops/ascendc/kda/*` incl. `KDA_FORWARD_DESIGN.md`,
  `KDA_FORWARD_VALIDATION_REPORT.md`, `chunk_kda_bwd/docs/{api,design}.md`; issue
  #1419 incl. maintainer comments (2026-11-30: recurrent_kda root cause = FLAN
  26.9.1 8-tokens-per-segment cap, fixed in FLAN v26.11.0; Finding 1 unanswered).
- vllm-project/vllm-ascend: PR #17664, `vllm_ascend/ops/kda.py`,
  `vllm_ascend/ops/kimi_kda.py`, `vllm_ascend/ops/triton/kda/`, PR #20873.
- sglang: `kda_flashkda.py`, `kda_backend.py`,
  `test_kda_prefill_flashkda.py`, kernel-dispatcher family.

## 3. Reproduction status

## 4. Training-side gap: KDA backward on Ascend

## 5. Ecosystem fit: where a 950 kernel lands with least friction

## 6. Risks

## 7. Recommendation

## Appendix: sources read
