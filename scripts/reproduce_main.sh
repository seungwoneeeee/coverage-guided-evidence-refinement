#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${DATASET:?Set DATASET to hotpotqa or 2wiki}"
: "${TEST_PATH:?Set TEST_PATH to the benchmark split}"

PYTHON_BIN="${PYTHON_BIN:-python}"
API_BASE="${API_BASE:-http://127.0.0.1:8001}"
LLM_MODEL="${LLM_MODEL:-llama3_base}"
ES_HOST="${ES_HOST:-http://127.0.0.1:9200}"
ES_INDEX="${ES_INDEX:-wikipedia}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs}"
METHOD="${METHOD:-local}"
MAX_N="${MAX_N:-0}"

case "$DATASET" in
  hotpotqa|2wiki) ;;
  *)
    echo "DATASET must be hotpotqa or 2wiki" >&2
    exit 2
    ;;
esac

case "$METHOD" in
  qbm25)
    MODE=baseline_qbm25
    METHOD_ARGS=()
    ;;
  greedy)
    : "${PLAN_CACHE:?Set PLAN_CACHE to the frozen decomposer plans}"
    : "${RESOLVED_PLAN_CACHE:?Set RESOLVED_PLAN_CACHE to the resolved plans}"
    MODE=retrieval_aug
    METHOD_ARGS=(
      --plan_cache "$PLAN_CACHE"
      --resolved_plan_cache "$RESOLVED_PLAN_CACHE"
      --final_retrieve_policy same
      --aug_subq_set flagged
      --aug_subq_topk 10
      --aug_q_topk 10
      --aug_final_k 5
      --aug_alpha 0.1
      --aug_candidate_pool_source step_retrieval
      --aug_cov_mode greedy_cover
      --repair_mode none
      --repair_subq_topk 10
      --repair_max_subqs 2
      --repair_rewrite none
      --repair_gate none
      --repair_doc_budget 2
    )
    ;;
  local)
    : "${PLAN_CACHE:?Set PLAN_CACHE to the frozen decomposer plans}"
    : "${RESOLVED_PLAN_CACHE:?Set RESOLVED_PLAN_CACHE to the resolved plans}"
    MODE=retrieval_aug
    METHOD_ARGS=(
      --plan_cache "$PLAN_CACHE"
      --resolved_plan_cache "$RESOLVED_PLAN_CACHE"
      --final_retrieve_policy same
      --aug_subq_set flagged
      --aug_subq_topk 10
      --aug_q_topk 10
      --aug_final_k 5
      --aug_alpha 0.1
      --aug_candidate_pool_source step_retrieval
      --aug_cov_mode greedy_cover
      --repair_mode local
      --repair_subq_topk 10
      --repair_max_subqs 2
      --repair_rewrite answer_anchor
      --repair_gate none
      --repair_doc_budget 1
    )
    ;;
  *)
    echo "METHOD must be qbm25, greedy, or local" >&2
    exit 2
    ;;
esac

mkdir -p "$OUTPUT_DIR"

"$PYTHON_BIN" -u "$REPO_ROOT/src/evaluate_local_repair.py" \
  --mode "$MODE" \
  --dataset "$DATASET" \
  --test_path "$TEST_PATH" \
  --api_base "$API_BASE" \
  --llm_model "$LLM_MODEL" \
  --es_host "$ES_HOST" \
  --es_index "$ES_INDEX" \
  --policy model \
  --topk 20 \
  --max_docs 5 \
  --max_state_chars 1200 \
  --answer_max_tokens 32 \
  --max_n "$MAX_N" \
  "${METHOD_ARGS[@]}" \
  --out "$OUTPUT_DIR/${DATASET}_${METHOD}.json"
