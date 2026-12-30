#!/bin/bash
# Host-level vllm serve: Kimi-Linear-48B FP8 + HSA tier + FlashKDA, ONE card.
# Usage: SPEC_MODE=on|off CARD=0 HSA_TIER_ENABLED=1 bash serve_kimi_hsa.sh
set -x
mkdir -p /root/klogs
LOG=/root/klogs/serve_hsa.log
exec >>"$LOG" 2>&1
echo "=== serve_kimi_hsa start $(date) card=${CARD:-0} spec=${SPEC_MODE:-on} hsa=${HSA_TIER_ENABLED:-0} ==="
source /data/lsa_serve/env.sh
export FLASH_KDA_NPU_SRC=${FLASH_KDA_NPU_SRC:-/root/wk}
export KIMI_KDA_FLASH=${KIMI_KDA_FLASH:-1}
if [ "$KIMI_KDA_FLASH" = "1" ] && [ ! -f "$FLASH_KDA_NPU_SRC/flash_kda_npu/kda_fwd.py" ]; then
    echo "FlashKDA source is missing at $FLASH_KDA_NPU_SRC" >&2
    exit 1
fi
export PYTHONPATH="$FLASH_KDA_NPU_SRC${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=${CARD:-0}
export SOC_VERSION=ascend950dt_9582
export VLLM_USE_V1=1
export KIMI_KDA_TORCH_PREFILL=1
export KIMI_KDA_TORCH_PREFILL_CHUNK=1
export KIMI_KDA_CONV_ROLL=${KIMI_KDA_CONV_ROLL:-1}
export KDA_QK_PRENORM=1
export HSA_TIER_ENABLED=${HSA_TIER_ENABLED:-1}
export HSA_TIER_WEIGHTS=${HSA_TIER_WEIGHTS:-/root/tier_weights/tier_weights_kimi_linear.pt}
export HSA_TIER_TOPK=${HSA_TIER_TOPK:-128}
export HSA_TIER_WINDOW=${HSA_TIER_WINDOW:-256}
export HSA_TIER_SINK=${HSA_TIER_SINK:-8}
export HSA_TIER_COSINE_KEYS=${HSA_TIER_COSINE_KEYS:-1}
export HSA_TIER_RAW_KEYS=${HSA_TIER_RAW_KEYS:-0}
export HSA_TIER_GOLD_ORACLE=${HSA_TIER_GOLD_ORACLE:-}
export HSA_TIER_EXACT_ORACLE=${HSA_TIER_EXACT_ORACLE:-}
export HSA_TIER_DEBUG_RAW=${HSA_TIER_DEBUG_RAW:-0}
export HSA_TIER_DEBUG_SELECTION=${HSA_TIER_DEBUG_SELECTION:-0}
export HSA_TIER_DEBUG_RAW_DIR=${HSA_TIER_DEBUG_RAW_DIR:-}
export HSA_TIER_CONFIG_FILE=${HSA_TIER_CONFIG_FILE:-/tmp/hsa_tier_config.json}
/data/lsa_serve/py312/bin/python3 - <<'PY' || exit 1
import json
import os
from pathlib import Path

names = (
    "HSA_TIER_ENABLED",
    "HSA_TIER_WEIGHTS",
    "HSA_TIER_TOPK",
    "HSA_TIER_WINDOW",
    "HSA_TIER_SINK",
    "HSA_TIER_COSINE_KEYS",
    "HSA_TIER_RAW_KEYS",
    "HSA_TIER_GOLD_ORACLE",
    "HSA_TIER_EXACT_ORACLE",
    "HSA_TIER_DISABLE_SPEC",
    "HSA_TIER_DEBUG_RAW",
    "HSA_TIER_DEBUG_RAW_DIR",
    "HSA_TIER_DEBUG_SELECTION",
)
config = {name: os.environ[name] for name in names if name in os.environ}
path = Path(os.environ["HSA_TIER_CONFIG_FILE"])
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(json.dumps(config), encoding="utf-8")
temporary.replace(path)
Path("/tmp/hsa_tier_enabled").write_text(os.environ["HSA_TIER_ENABLED"], encoding="utf-8")
print(f"HSA EngineCore config written to {path}: {config}")
PY
PY=/data/lsa_serve/py312/bin/python3
if [ "${SPEC_MODE:-on}" = "on" ]; then
    export KIMI_KDA_TORCH_SPEC=1
    SPEC_ARGS=(--speculative-config '{"method": "ngram", "prompt_lookup_min": 2, "prompt_lookup_max": 4, "num_speculative_tokens": 3}')
else
    unset KIMI_KDA_TORCH_SPEC
    SPEC_ARGS=()
fi
PY=/data/lsa_serve/py312/bin/python3
PYK3=/vllm-workspace/vllm-ascend/vllm_ascend/models/kimi_k3.py
PYMLA=/vllm-workspace/vllm-ascend/vllm_ascend/attention/mla_v1.py
cp /root/runtime-only/kimi_k3_patched.py "$PYK3" || exit 1
cp /root/runtime-only/mla_v1.py "$PYMLA" || exit 1
if [ "$HSA_TIER_ENABLED" = "1" ]; then
    $PY -m hsa.serving.apply_mla_tier_patch "$PYMLA" || exit 1
    $PY -m hsa.serving.apply_kimi_k3_tier_hook "$PYK3" || exit 1
fi
$PY -m py_compile "$PYK3" "$PYMLA" || exit 1
echo "patch installed OK (hsa=${HSA_TIER_ENABLED})"
API_ARGS=()
if [ -n "${API_KEY_FILE:-}" ] && [ -f "$API_KEY_FILE" ]; then
    API_KEY=$(cat "$API_KEY_FILE")
    API_ARGS=(--api-key "$API_KEY")
    echo "api-key auth enabled from $API_KEY_FILE"
fi
exec $PY -u -m vllm.entrypoints.openai.api_server --model /data/kimi-fp8 \
    --served-model-name kimi \
    --tensor-parallel-size 1 \
    --max-model-len 131072 \
    --enforce-eager \
    --gpu-memory-utilization ${GPU_MEM_UTIL:-0.85} \
    --max-num-seqs 8 \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --port ${PORT:-8100} \
    "${API_ARGS[@]}" \
    "${SPEC_ARGS[@]}" >> /root/klogs/serve.log 2>&1
