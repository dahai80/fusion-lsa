# KDA chunked-prefill state layout contract (issue #31)

Date: 2026-12-06. Status: FlashKDA + FLAN paths documented; tiered-KV decision recorded; cross matrix pending.

## Scope

One recurrent-state layout shared by every producer and consumer on the
Kimi-3 KDA serving path on 950DT, so a prefill run by either kernel can be
decoded by `recurrent_kda` without a transpose or a copy at the handoff.

## The contract

- **Container**: the serving state pool `recurrent_state` holds one slot per
  sequence, fp32, shape `[D, D]` per head (full tensor per batch `[n_seq, H, D, D]`).
- **Orientation**: the pool orientation is the FLAN `state_v_first=True`
  orientation. Both serving wrappers hardcode it
  (`vllm_ascend/ops/kda.py`: `run_recurrent_kda` line 49,
  `run_chunk_kda` line 101).
- **Equivalence classes** (all identical orientation, no conversion needed):
  - FLAN `chunk_kda_fwd` final state (`state_v_first=True`).
  - FlashKDA `fwd()` `final_state` — fp32 `[n_seq, H, D, D]`; the serving
    adapter `_flash_chunk_kda` assigns it into the pool slot directly
    (`kimi_k3_patched.py:1452`).
  - FlashKDA `fwd()` `initial_state` and `recurrent_kda` `initial_state`
    inputs — the same orientation is consumed unchanged (init/final share
    dtype and layout in the kernel; slots are read/written as flat
    `[heads, D, D]`).
- **The odd one out**: the naive fp32 sequential-recurrence reference
  (`_torch_seq_kda`) works in the transposed orientation — it opens with
  `s = initial_state[si].transpose(-1, -2)` and writes back with
  `.transpose(-1, -2)`. Any naive reference used for parity checks must
  apply this transpose on both sides.
- **Empirical pin** (probe log `dt120:/root/klogs/fkda_state_layout.log`,
  T=130, H=4, CV path): `max|flash_final - ref| = 3.1e-3` (bf16 noise
  floor) vs `max|flash_final - ref.transpose(-1,-2)| = 7.5e-1`. The FlashKDA
  final state equals the chunked fp32 reference in pool orientation, not in
  the transposed working orientation.

## Slot mapping

- Slot index = sequence index within the batch (`recurrent_state[seq_id]`).
- Prefill writes back only the sequences that actually ran
  (`recurrent_state[state_indices[valid]] = final_state[valid]`); decode
  gathers with `state_indices` and MTP rollback rewrites the slot from
  pre-acceptance state (see `glm5next/ops/kda.py` `recurrent_kda` wrapper).
- A recycled slot can hold NaN/Inf; prefill masks with zero-fill
  (`torch.where`), never multiplication (NaN * 0 survives).

## Decision for the tiered-KV MLA decode path

Reuse this layout contract. The tiered-KV decode path coexists with the
FlashKDA/FLAN dispatcher in the same engine and consumes the same KDA
recurrent state through `run_recurrent_kda`; defining a parallel layout
would fork the attention path for zero benefit. The compact-key index /
top-k structures of the tiered-KV path are separate caches and need no
alignment with this contract.

## Pending

- [ ] #1510 retest table extension: prefill-kernel x decode-kernel cross
      matrix with end-to-end logits parity (FK-prefill -> FK-decode,
      FK-prefill -> FLAN-decode, FLAN-prefill -> FK-decode,
      FLAN-prefill -> FLAN-decode). Blocked on idle-card window and on the
      FlashKDA fused-scan kernel returning to a passing state
      (fkda bisect campaign, 2026-12-06).
