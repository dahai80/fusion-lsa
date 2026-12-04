# 通知：Kimi-Linear-48B（FP8）950DT serving KDA prefill 路径切换为 FlashKDA kernel

日期：2026-12-04
状态：已切换并验证完成
适用：Ascend 950DT 上部署 Kimi-Linear-48B-A3B FP8 的 vllm-ascend host-level serving

## 一句话

KDA prefill 计算已从 torch 分块旁路切换到 FlashKDA NPU kernel（含 NaN 修复），首 token 延迟（TTFT）实测 **3.0–7.6x** 降低，长上下文质量与原路径**逐格一致**，已设为 serving 脚本默认；torch 旁路保留为一键回退。

## 背景

FlashKDA（MoonshotAI/FlashKDA PR #37 的 AscendC kernel）在 Kimi-Linear 真实权重上输出全 NaN（用户可见为重复『!』）。根因：Kimi 的 softplus gate 无界（逐 token 可达 −1e3 ln 量级），pre_gram kernel 将 intra-chunk 衰减分解为 `2^(z_i − z_j)` gram 因子积，指数超出 bf16 表示域导致因子上溢，`inf×0 = NaN` 污染输出。因此此前以 `KIMI_KDA_TORCH_PREFILL_CHUNK=1` torch 旁路服役（O(T²) python 分块循环，长 prompt TTFT 慢）。

## 修复

在 softplus gate 分支增加 **per-token log-decay 钳制 `Max(gfs, -5.0f)`**（fork commit `2f8254a`，叠于 softplus gate_mode 支持 `38197cc` 之上）：

- 数学语义：未钳制 token 对保持精确；触及钳制的 pair 权重 ≤ e^-5 ≈ 6.7e-3（低于 bf16 输出分辨率）；钳制链几何衰减不累积；band 内最坏因子指数 ≈115 log2 < 127.9（bf16 域内）。
- 实测（真实 serving 输入 dump 对照 fp32 oracle）：输出误差 4.883e-04，state 误差 4.8e-03；跨 chunk 链式 1149 token 无漂移。

## 验收数据

| 项目 | 结果 |
|---|---|
| kernel parity（真实 dump / 合成 T=64 / parity probe / 链式） | 全过，误差 4.9e-04 量级 |
| serving 输出 | 正常文本（原为 NaN/『!』） |
| 官方 RULER（seed 42，20 samples/任务） | 8K：niah 0.80 / vt 0.85 / fwe 0.783；32K：全部 0.85 —— **与 torch 旁路基线逐格一致** |
| soak（4h 混合负载 200–16K 词） | 1666 请求，0 失败，0 乱码 |
| TTFT（TP1，spec off） | 2K：1.84s→0.62s（3.0x）；8K：6.60s→1.06s（6.2x）；16K：13.15s→2.25s（5.8x）；32K：26.5s→3.50s（7.6x） |

## 对部署的影响与操作

- 新部署：serve 脚本已默认 `export KIMI_KDA_FLASH=1`，无需任何额外配置。
- 已在役实例：无需动；下次按新脚本重启后自然生效。
- **回退**：去掉（或不设）`KIMI_KDA_FLASH` 环境变量重启即回 torch 旁路，无数据迁移、无状态兼容问题。
- 注意：`KIMI_KDA_TORCH_SPEC`（spec-decode 旁路）不在本次范围，维持现状。
- 已知近似：e^-5 钳制是数值近似（质量验收未测出影响）；彻底去除需 pair-local kernel 重写（已在上游 issue 给出方向）。

## 上游同步

- fork 分支 `npu-softplus-gate`（commits `38197cc` + `2f8254a`）已推送，含 PR 描述与验证表；
- 上游 issue（MoonshotAI/FlashKDA#41，含无权重合成复现）已回帖修复方案与实测数据；
- 完整战役记录见《FlashKDA-950DT-prefill-kernel-修复切换战役总结-20261204.pptx》（同目录）。
