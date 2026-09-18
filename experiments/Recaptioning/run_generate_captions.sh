#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

MODEL_NAME=${VLLM_MODEL:-google/gemma-4-31B-it}
SAFE_MODEL_NAME=${MODEL_NAME//\//--}
OUT=${RECAPTION_OUT:-./recaption-data/}
INPUT=${CAPTION_INPUT:-"$OUT/source/downloaded_images.parquet"}
SMOKE_TEST=${SMOKE_TEST:-0}
# SMOKE_TEST=true
if [[ "${SMOKE_TEST,,}" == "1" || "${SMOKE_TEST,,}" == "true" || "${SMOKE_TEST,,}" == "yes" ]]; then
  DEFAULT_OUTPUT="$OUT/captions/smoke_test_${SAFE_MODEL_NAME}_generated-captions.jsonl"
else
  DEFAULT_OUTPUT="$OUT/captions/${SAFE_MODEL_NAME}_generated-captions.jsonl"
fi
OUTPUT=${CAPTION_OUTPUT:-"$DEFAULT_OUTPUT"}

CONCURRENCY=${CAPTION_CONCURRENCY:-64}
TIMEOUT=${CAPTION_TIMEOUT:-3000}
MAX_RETRIES=${CAPTION_MAX_RETRIES:-5}
MAX_TOKENS=${CAPTION_MAX_TOKENS:-32768}
TEMPERATURE=${CAPTION_TEMPERATURE:-1.0}
TOP_P=${CAPTION_TOP_P:-0.95}
TOP_K=${CAPTION_TOP_K:-64}
ENABLE_THINKING=${ENABLE_THINKING:-true}
SEED=${CAPTION_SEED:-42}
MAX_IMAGES=${CAPTION_MAX_IMAGES:-}
PYTHON=${PYTHON:-python}

ARGS=(
  "$SCRIPT_DIR/generate_captions.py"
  --out "$OUT"
  --input "$INPUT"
  --output "$OUTPUT"
  --model-name "$MODEL_NAME"
  --concurrency "$CONCURRENCY"
  --timeout "$TIMEOUT"
  --max-retries "$MAX_RETRIES"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --seed "$SEED"
)

if [[ -n "$MAX_IMAGES" ]]; then
  ARGS+=(--max-images "$MAX_IMAGES")
fi

if [[ "${SMOKE_TEST,,}" == "1" || "${SMOKE_TEST,,}" == "true" || "${SMOKE_TEST,,}" == "yes" ]]; then
  ARGS+=(--smoke-test)
fi

if [[ "${RERUN:-0}" == "1" || "${RERUN:-}" == "true" ]]; then
  ARGS+=(--rerun)
fi

if [[ "${RESUME:-0}" == "1" || "${RESUME:-}" == "true" || "${RESUME:-}" == "yes" ]]; then
  ARGS+=(--resume)
fi

if [[ "${ENABLE_THINKING,,}" == "1" || "${ENABLE_THINKING,,}" == "true" || "${ENABLE_THINKING,,}" == "yes" ]]; then
  ARGS+=(--enable-thinking)
fi



exec "$PYTHON" "${ARGS[@]}"