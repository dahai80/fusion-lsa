# FlashKDA 950DT reproduction (issue #29 follow-through, 2026-12-03)

Source: MoonshotAI/FlashKDA PR #37 (fork UsernameFull/FlashKDA @ 28c7536, branch npu).
Node: shared 950DT, one card, host-level stack (/data/lsa_serve).

## Stack deltas vs upstream pin (BENCHMARK_950.md)

| | upstream | this repro |
|---|---|---|
| CANN | 9.2.0 | 9.2.1 (stack) |
| triton | 3.2.2 pinned | 3.6.0 (stack) |
| FLA baseline | 15396e6 pinned | same, --no-deps |
| device | Ascend950DT_9582 | same |

## Results (mean ms, B=1, T=8192, D=128, fp32 state, 5 warmup / 20 iters x 3 reps)

| Case | FlashKDA | fla chunk_kda | speedup | chunk_gdn | vs gdn |
|---|---:|---:|---:|---:|---:|
| H=96 fixed | 5.047 | 29.748 | **5.89x** | 20.454 | 4.05x |
| H=96 varlen mixed | 6.594 | 31.963 | **4.85x** | 21.404 | 3.25x |
| H=96 varlen 1024x8 | 5.361 | 30.374 | **5.67x** | 21.634 | 4.03x |
| H=64 fixed | 3.436 | 24.849 | **7.23x** | 12.371 | 2.91x |
| H=64 varlen mixed | 4.804 | 22.535 | **4.69x** | 13.271 | 2.76x |
| H=64 varlen 1024x8 | 3.749 | 25.054 | **6.68x** | 13.283 | 3.54x |

Untimed finite-output / final-state checks passed for all 18 implementation/case
combinations (bench exits clean).

## Verdict

Upstream claim (3.64-6.19x vs chunk_kda on 950DT) **reproduced and exceeded**
(4.69-7.23x). FlashKDA absolute latencies match upstream to <1% (5.047 vs 5.040
H=96 fixed, 3.436 vs 3.433 H=64 fixed) - device-to-device consistent. Our
chunk_kda baseline is slower than upstream's (29.7 vs 23.6 ms), likely
triton 3.6.0 vs pinned 3.2.2, which inflates the ratio.

Compatibility: the FlashKDA side runs clean on the stack as-is; no triton
downgrade needed (FLA triton_ascend state-update tweak skipped without
breaking the comparison baseline - fla dispatches its own kernels).

## Follow-through (fork-first path)

1. Wire `flash_kda_npu` into vllm-ascend `ops/kda.py` / `kimi_k3.py` prefill
   chunk path behind the existing env gate, parity vs `_torch_chunk_kda_v2`
   oracle (<=1e-5 target), then A/B e2e and retire the torch prefill bypass.
2. Upstream PR review is not blocking: fork + local build is the working path.
