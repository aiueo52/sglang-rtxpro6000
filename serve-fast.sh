#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
set -euo pipefail
if [ "${SGLANG_TACTIC_ROWS-0}" != 0 ]; then
  echo "[serve-fast] tactic rows are not available in this release (no policy is shipped)" >&2
  exit 2
fi
REPO="$(cd "$(dirname "$0")" && pwd)"
PRINT_ONLY=0
ARGS=()
for arg in "$@"; do
  if [ "$arg" = --print ]; then PRINT_ONLY=1; else ARGS+=("$arg"); fi
done
set -- "${ARGS[@]}"
if [ ! -d "$REPO/flashinfer-vt/flashinfer" ] || [ ! -d "$REPO/flashinfer-vtoea/flashinfer" ]; then
  echo "[serve-fast] FlashInfer trees missing; run: python3 $REPO/tools/assemble_flashinfer.py" >&2
  [ "$PRINT_ONLY" = 1 ] || exit 2
fi
PROFILE="${1:-wa}"; shift || true
ORIG_PROFILE="$PROFILE"
case "$PROFILE" in
  w4|w8|w16|wa|minigun|minigun32|ngram) ;;
  *) echo "usage: $0 {w4|w8|w16|wa|minigun|minigun32|ngram} [extra sglang args]" >&2; exit 2 ;;
esac
_CALLER_SHARED_GATEUP_FUSED="${SGLANG_SHARED_GATEUP_FUSED-}"
_CALLER_ROUTER_GEMV="${SGLANG_ROUTER_GEMV-}"
export FLASH_NEXT_PRINT_ONLY="$PRINT_ONLY"
: "${TARGET_MODEL:?Set TARGET_MODEL to the model directory for the selected edition}"
if [ "$PROFILE" = minigun ]; then
  PROFILE=wa
  export FLASH_NEXT_EDITION="${FLASH_NEXT_EDITION:-super}"
  export CONC="${CONC:-16}"
  export EXPERT_TIER_K="${EXPERT_TIER_K:-416}"
  export EXPERT_TIER_SOURCE="${EXPERT_TIER_SOURCE:-pinned}"
  export EXPERT_TIER_KEEP="${EXPERT_TIER_KEEP:-0}"
  export FLASH_NEXT_HICACHE_GB="${FLASH_NEXT_HICACHE_GB:-0}"
  export CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
  export MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-851968}"
  export SGLANG_EXPERT_TIER_PIN_RATIO="${SGLANG_EXPERT_TIER_PIN_RATIO:-0.05}"
  export SGLANG_EXPERT_TIER_COPY_DIRECT="${SGLANG_EXPERT_TIER_COPY_DIRECT:-1}"
  export SGLANG_EXPERT_TIER_COPY_THREADS="${SGLANG_EXPERT_TIER_COPY_THREADS:-4}"
  export SGLANG_EXPERT_TIER_GATHER_CHUNK="${SGLANG_EXPERT_TIER_GATHER_CHUNK:-16384}"
  export SGLANG_EXPERT_TIER_DYN_FAST="${SGLANG_EXPERT_TIER_DYN_FAST:-1}"
  export SGLANG_FP8_W8A16_GEMV_MAX_M="${SGLANG_FP8_W8A16_GEMV_MAX_M:-64}"
  export SGLANG_DENSE_NVFP4="${SGLANG_DENSE_NVFP4:-d4}"
  export SGLANG_DENSE_NVFP4_MSE="${SGLANG_DENSE_NVFP4_MSE:-0}"
  export SGLANG_DENSE_RHT="${SGLANG_DENSE_RHT:-0}"
  export SGLANG_LMHEAD_H22="${SGLANG_LMHEAD_H22-}"
  export SGLANG_GDN_QKVZ_NVFP4="${SGLANG_GDN_QKVZ_NVFP4:-0}"
elif [ "$PROFILE" = minigun32 ]; then
  PROFILE=wa
  export FLASH_NEXT_EDITION="${FLASH_NEXT_EDITION:-super}"
  export CONC="${CONC:-32}"
  export EXPERT_TIER_K="${EXPERT_TIER_K:-368}"
  export EXPERT_TIER_SOURCE="${EXPERT_TIER_SOURCE:-pinned}"
  export EXPERT_TIER_KEEP="${EXPERT_TIER_KEEP:-0}"
  export FLASH_NEXT_HICACHE_GB="${FLASH_NEXT_HICACHE_GB:-0}"
  export CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
  export MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1703936}"
  export SGLANG_EXPERT_TIER_PIN_CHUNK_MB="${SGLANG_EXPERT_TIER_PIN_CHUNK_MB:-256}"
  export SGLANG_EXPERT_TIER_PIN_RATIO="${SGLANG_EXPERT_TIER_PIN_RATIO:-0.05}"
  export SGLANG_EXPERT_TIER_COPY_DIRECT="${SGLANG_EXPERT_TIER_COPY_DIRECT:-1}"
  export SGLANG_EXPERT_TIER_COPY_THREADS="${SGLANG_EXPERT_TIER_COPY_THREADS:-4}"
  export SGLANG_EXPERT_TIER_GATHER_CHUNK="${SGLANG_EXPERT_TIER_GATHER_CHUNK:-16384}"
  export SGLANG_EXPERT_TIER_PRETOUCH="${SGLANG_EXPERT_TIER_PRETOUCH:-0}"
  export SGLANG_EXPERT_TIER_DYN_FAST="${SGLANG_EXPERT_TIER_DYN_FAST:-1}"
  export SGLANG_EXPERT_TIER_DYN_MAX_NUMEL="${SGLANG_EXPERT_TIER_DYN_MAX_NUMEL:-1024}"
  export SGLANG_FP8_W8A16_GEMV_MAX_M="${SGLANG_FP8_W8A16_GEMV_MAX_M:-64}"
  export SGLANG_NVFP4_GEMV_MAX_M="${SGLANG_NVFP4_GEMV_MAX_M:-64}"
  export SGLANG_GDN_QKVZ_NVFP4="${SGLANG_GDN_QKVZ_NVFP4:-0}"
  export SGLANG_QSA_PACKED_MXFP4="${SGLANG_QSA_PACKED_MXFP4:-1}"
  # High-concurrency v4 minigun32 stack (SM120 low-M MoE M<=64 + route-only Q14 L-OEA + HC M<=64 + GDN boundary cond).
  export SGLANG_HC_MIX2_MAX_ROWS="${SGLANG_HC_MIX2_MAX_ROWS:-64}"
  export SGLANG_GDN_BOUNDARY_COND="${SGLANG_GDN_BOUNDARY_COND:-1}"
  export SGLANG_SM120_LOWM_MOE="${SGLANG_SM120_LOWM_MOE:-1}"
  export SGLANG_SM120_LOWM_MOE_MAX_M="${SGLANG_SM120_LOWM_MOE_MAX_M:-64}"
  export SGLANG_SM120_LOWM_MOE_VARIANT="${SGLANG_SM120_LOWM_MOE_VARIANT:-0}"
  export SGLANG_EXPERT_TIER_MOE_OPT="${SGLANG_EXPERT_TIER_MOE_OPT:-1}"
  export SGLANG_EXPERT_TIER_MOE_BACKEND="${SGLANG_EXPERT_TIER_MOE_BACKEND:-auto}"
  export SGLANG_EXPERT_TIER_LOWM_MAX_M="${SGLANG_EXPERT_TIER_LOWM_MAX_M:-64}"
  export SGLANG_EXPERT_TIER_MOE_VARIANT="${SGLANG_EXPERT_TIER_MOE_VARIANT:-0}"
  export SGLANG_EXPERT_TIER_LOEA="${SGLANG_EXPERT_TIER_LOEA:-1}"
  export SGLANG_LOEA_PRESET="${SGLANG_LOEA_PRESET-L4_guard_k6_k3_cons}"
  export SGLANG_LOEA_MAX_BS="${SGLANG_LOEA_MAX_BS:-32}"
  export SGLANG_LOEA_BATCH_MIN_BS="${SGLANG_LOEA_BATCH_MIN_BS:-4}"
  export SGLANG_LOEA_BATCH_MIN_ROWS="${SGLANG_LOEA_BATCH_MIN_ROWS:-16}"
  export SGLANG_LOEA_BATCH_MAX_ROWS="${SGLANG_LOEA_BATCH_MAX_ROWS:-64}"
  export SGLANG_LOEA_BATCH_K0_INNER="${SGLANG_LOEA_BATCH_K0_INNER-4}"
  export SGLANG_LOEA_BATCH_THETA="${SGLANG_LOEA_BATCH_THETA-0.18}"
  export SGLANG_LOEA_BATCH_MIN_CNT="${SGLANG_LOEA_BATCH_MIN_CNT-3}"
  export SGLANG_LOEA_HI_MIN_ROWS="${SGLANG_LOEA_HI_MIN_ROWS:-33}"
  export SGLANG_LOEA_HI_K0_INNER="${SGLANG_LOEA_HI_K0_INNER-4}"
  export SGLANG_LOEA_HI_THETA="${SGLANG_LOEA_HI_THETA-0.22}"
  export SGLANG_LOEA_HI_MIN_CNT="${SGLANG_LOEA_HI_MIN_CNT-3}"
  export HB_1K_RHT_CUDA="${HB_1K_RHT_CUDA:-1}"
  export HB_1K_H22_OPT="${HB_1K_H22_OPT:-1}"
  export HB_1K_DRAFT_HEAD_FUSED="${HB_1K_DRAFT_HEAD_FUSED:-1}"
  export HB_1K_DRAFT_MISC_FUSED="${HB_1K_DRAFT_MISC_FUSED:-1}"
  export HB_1K_QSA_OPT="${HB_1K_QSA_OPT:-1}"
  export HB_1K_MTP_FC_MODE="${HB_1K_MTP_FC_MODE-fp8}"
  export HB_1K_HC_MODE="${HB_1K_HC_MODE-k1_nvfp4_k2_fp8}"
  # Opt-in SM120 ReplaySSM v2 (default 0; pass SGLANG_GDN_REPLAYSSM_V2=1 for high-concurrency c>=8 / minigun32).
  export SGLANG_GDN_REPLAYSSM_V2="${SGLANG_GDN_REPLAYSSM_V2:-0}"
fi
export FLASH_NEXT_EDITION="${FLASH_NEXT_EDITION:-normal}"
case "$FLASH_NEXT_EDITION" in
  normal)
    EDITION_OEA=0
    EDITION_PRUNE_TAU=0
    EDITION_GDN_QKVZ_NVFP4=0
    EDITION_PACKED_MXFP4=0
    EDITION_LOOPED=0
    EDITION_DENSE_NVFP4=""
    EDITION_DENSE_NVFP4_MSE=0
    EDITION_DENSE_RHT=0
    EDITION_DENSE_RHT_GDN_MODE=""
    EDITION_LMHEAD_H22=""
    EDITION_LMHEAD_H22_HOT_MAP=""
    EDITION_LOEA_PRESET=""
    EDITION_TOKEN_MAP="tokenmaps/public_49152.pt"
    EDITION_RECUR_HEAD="tokenmaps/public_32768.pt"
    EDITION_ADAPTIVE_STEP_A="7.943"
    EDITION_ADAPTIVE_STEP_B="0.5554"
    EDITION_DL_TAU_BY_S='3:0.1,7:0.2,15:0.4,31:0.5'
    EDITION_HB_1K=0
    EDITION_HB_1K_MTP_FC=""
    EDITION_HB_1K_HC=""
    EDITION_SM120_LOWM_MOE=1
    EDITION_SM120_MOE_PERSISTENT=0
    EDITION_SM120_MOE_V3=0
    EDITION_SM120_DECODE=0
    EDITION_GDN_BOUNDARY_COND=0
    EDITION_HC_MIX2_MAX_ROWS=32
    EDITION_SM120_HC_FUSED_K1K2=0
    EDITION_SM120_SE_LOWBIT=""
    EDITION_SM120_GDN_QKVZ_BA_FUSED=0
    EDITION_SM120_NVFP4_OUTPROJ_V4=0
    EDITION_SM120_FUSED_ROUTER=0
    EDITION_SM120_GREEN_CTX=0
    EDITION_HC_PREFILL_FUSED="bf16"
    EDITION_DRAFT_FIFO_OPT_VOCAB=0
    EDITION_DRAFT_TEMP_CAL=0
    EDITION_HYBRID_PLD_V2=0
    EDITION_GDN_TREE_WY=0
    EDITION_LUMOTREE_PLE=0
    EDITION_GRAFT_HYBRID_TREE=0
    ;;
  super)
    EDITION_OEA=0
    EDITION_PRUNE_TAU=0.08
    EDITION_GDN_QKVZ_NVFP4=0
    EDITION_PACKED_MXFP4=0
    EDITION_LOOPED=0
    EDITION_DENSE_NVFP4="d4_rht"
    EDITION_DENSE_NVFP4_MSE=1
    EDITION_DENSE_RHT=1
    EDITION_DENSE_RHT_GDN_MODE="2k_256"
    EDITION_LMHEAD_H22="nvfp4"
    EDITION_LMHEAD_H22_HOT_MAP=""
    EDITION_LOEA_PRESET=""
    EDITION_TOKEN_MAP="tokenmaps/public_49152.pt"
    EDITION_RECUR_HEAD="tokenmaps/public_32768.pt"
    EDITION_ADAPTIVE_STEP_A="7.943"
    EDITION_ADAPTIVE_STEP_B="0.5554"
    EDITION_DL_TAU_BY_S='3:0.1,7:0.2,15:0.4,31:0.5'
    EDITION_HB_1K=0
    EDITION_HB_1K_MTP_FC=""
    EDITION_HB_1K_HC=""
    EDITION_SM120_LOWM_MOE=1
    EDITION_SM120_MOE_PERSISTENT=0
    EDITION_SM120_MOE_V3=0
    EDITION_SM120_DECODE=0
    EDITION_GDN_BOUNDARY_COND=0
    EDITION_HC_MIX2_MAX_ROWS=32
    EDITION_SM120_HC_FUSED_K1K2=0
    EDITION_SM120_SE_LOWBIT=""
    EDITION_SM120_GDN_QKVZ_BA_FUSED=0
    EDITION_SM120_NVFP4_OUTPROJ_V4=0
    EDITION_SM120_FUSED_ROUTER=0
    EDITION_SM120_GREEN_CTX=0
    EDITION_HC_PREFILL_FUSED="fp8"
    EDITION_DRAFT_FIFO_OPT_VOCAB=0
    EDITION_DRAFT_TEMP_CAL=0
    EDITION_HYBRID_PLD_V2=0
    EDITION_GDN_TREE_WY=0
    EDITION_LUMOTREE_PLE=0
    EDITION_GRAFT_HYBRID_TREE=0
    ;;
  hyper|hyperpro)
    EDITION_OEA=1
    EDITION_PRUNE_TAU=0.08
    EDITION_GDN_QKVZ_NVFP4=0
    EDITION_PACKED_MXFP4=0
    EDITION_LOOPED=0
    EDITION_DENSE_NVFP4="d4_rht"
    EDITION_DENSE_NVFP4_MSE=1
    EDITION_DENSE_RHT=1
    EDITION_DENSE_RHT_GDN_MODE="2k_256"
    EDITION_LMHEAD_H22="nvfp4"
    EDITION_LMHEAD_H22_HOT_MAP="$REPO/tokenmaps/public_49152.pt"
    EDITION_LOEA_PRESET="L4_guard_k6_k3_cons"
    EDITION_TOKEN_MAP="tokenmaps/public_32768.pt"
    EDITION_RECUR_HEAD=""
    EDITION_ADAPTIVE_STEP_A="5.0"
    EDITION_ADAPTIVE_STEP_B="0.25"
    EDITION_DL_TAU_BY_S='3:0.1,7:0.20,15:0.30,31:0.5'
    EDITION_HB_1K=1
    EDITION_HB_1K_MTP_FC="fp8"
    EDITION_HB_1K_HC="k1_nvfp4_k2_fp8"
    EDITION_SM120_LOWM_MOE=1
    EDITION_SM120_MOE_PERSISTENT=0
    EDITION_SM120_MOE_V3=1
    EDITION_SM120_DECODE=1
    EDITION_GDN_BOUNDARY_COND=1
    EDITION_HC_MIX2_MAX_ROWS=64
    EDITION_SM120_HC_FUSED_K1K2=0
    EDITION_SM120_SE_LOWBIT="nvfp4_1k"
    EDITION_SM120_GDN_QKVZ_BA_FUSED=1
    EDITION_SM120_NVFP4_OUTPROJ_V4=1
    EDITION_SM120_FUSED_ROUTER=0
    EDITION_SM120_GREEN_CTX=0
    EDITION_HC_PREFILL_FUSED="fp8"
    # Lossless PLD v2 ThinkTmpl ON by default for hyper/hyperpro (normal/super keep OFF);
    # TreeWY / LumoTree / Graft, FIFO-32K, and Draft TempCal ship as opt-in default OFF.
    EDITION_DRAFT_FIFO_OPT_VOCAB=0
    EDITION_DRAFT_TEMP_CAL=0
    EDITION_HYBRID_PLD_V2=1
    EDITION_GDN_TREE_WY=0
    EDITION_LUMOTREE_PLE=0
    EDITION_GRAFT_HYBRID_TREE=0
    # Opt-in 1-flag zero-lossy tool-call stability preset (disables L4_guard_k6_k3_cons,
    # PRUNE_TAU=0.08, and 4-bit d4_rht while keeping H22 49K, MOE_V3, SE_LOWBIT=nvfp4_1k,
    # HC_MODE=k1_nvfp4_k2_fp8, QSA_OPT, SM120_DECODE, OUTPROJ_V4, and ThinkingCap weights;
    # verified 350/350 = 100.0% Tool Valid / 100.0% Schema Clean / 0 errors).
    if [ "${HB_STABLE_TOOLCALL:-0}" = 1 ]; then
      EDITION_OEA=0
      EDITION_PRUNE_TAU=0
      EDITION_DENSE_NVFP4=""
      EDITION_DENSE_NVFP4_MSE=0
      EDITION_DENSE_RHT=0
      EDITION_DENSE_RHT_GDN_MODE=""
      EDITION_LOEA_PRESET=""
      EDITION_HC_PREFILL_FUSED="bf16"
    fi
    ;;
  hyperloop)
    # Non-pro (standard RadixArk Qwen3.8-Flash-Next NVFP4 base, no ThinkingCap):
    # Full v4+v5 hyper kernel stack with 64L/80L accuracy guards (PRUNE_TAU=0, L1_guard_p2_k4,
    # W4A16 MoE v2.6 det, SE CUDA guard) + Looped Transformer recurrent-depth adapter
    # (aiueo52/Qwen3.8-Flash-Next-HyperLoop).
    EDITION_OEA=1
    EDITION_PRUNE_TAU=0
    EDITION_GDN_QKVZ_NVFP4=0
    EDITION_PACKED_MXFP4=0
    EDITION_LOOPED=1
    EDITION_DENSE_NVFP4="d4_rht"
    EDITION_DENSE_NVFP4_MSE=1
    EDITION_DENSE_RHT=1
    EDITION_DENSE_RHT_GDN_MODE="2k_256"
    EDITION_LMHEAD_H22="nvfp4"
    EDITION_LMHEAD_H22_HOT_MAP="$REPO/tokenmaps/public_49152.pt"
    EDITION_LOEA_PRESET="L1_guard_p2_k4"
    EDITION_TOKEN_MAP="tokenmaps/public_32768.pt"
    EDITION_RECUR_HEAD=""
    EDITION_ADAPTIVE_STEP_A="6.8"
    EDITION_ADAPTIVE_STEP_B="0.33"
    EDITION_DL_TAU_BY_S='3:0.1,7:0.20,15:0.30,31:0.5'
    EDITION_HB_1K=1
    EDITION_HB_1K_MTP_FC="fp8"
    EDITION_HB_1K_HC="k1_nvfp4_k2_fp8"
    EDITION_SM120_LOWM_MOE=1
    EDITION_SM120_MOE_PERSISTENT=0
    EDITION_SM120_MOE_V3=0
    EDITION_SM120_DECODE=1
    EDITION_GDN_BOUNDARY_COND=1
    EDITION_HC_MIX2_MAX_ROWS=64
    EDITION_SM120_HC_FUSED_K1K2=0
    EDITION_SM120_SE_LOWBIT=""
    EDITION_SM120_GDN_QKVZ_BA_FUSED=1
    EDITION_SM120_NVFP4_OUTPROJ_V4=1
    EDITION_SM120_FUSED_ROUTER=0
    EDITION_SM120_GREEN_CTX=0
    EDITION_HC_PREFILL_FUSED="fp8"
    EDITION_DRAFT_FIFO_OPT_VOCAB=0
    EDITION_DRAFT_TEMP_CAL=0
    EDITION_HYBRID_PLD_V2=1
    EDITION_GDN_TREE_WY=0
    EDITION_LUMOTREE_PLE=0
    EDITION_GRAFT_HYBRID_TREE=0
    ;;
  *) echo "[serve-fast] FLASH_NEXT_EDITION must be normal, super, hyper, hyperpro or hyperloop" >&2; exit 2 ;;
esac
# Strict normal isolation: prevent caller env vars or minigun/minigun32 presets from
# leaking any lossy super/hyper/hyperpro quantization or pruning into normal.
if [ "$FLASH_NEXT_EDITION" = normal ] && [ "${FLASH_NEXT_NORMAL_ALLOW_DIRTY:-0}" != 1 ]; then
  unset FLASHINFER_MOE_PRUNE_SINGLETON_TAU SGLANG_MOE_PRUNE_SINGLETON_TAU PRUNE_TAU \
        SGLANG_EXPERT_TIER_LOEA SGLANG_LOEA_PRESET SGLANG_LOEA_BATCH_PRESET \
        SGLANG_LOEA_CONFIG SGLANG_LOEA_WIDTHS SGLANG_LOEA_MAX_BS OEA \
        SGLANG_SM120_SUB4BIT_MOE SGLANG_SM120_MOE_V3 SGLANG_SM120_SE_LOWBIT \
        HB_1K_HC_MODE HB_1K_MTP_FC_MODE HB_1K_RHT_CUDA HB_1K_H22_OPT \
        HB_1K_DRAFT_MISC_FUSED HB_1K_QSA_OPT \
        SGLANG_DENSE_NVFP4 SGLANG_DENSE_NVFP4_MSE SGLANG_DENSE_NVFP4_PREFILL \
        SGLANG_DENSE_RHT SGLANG_DENSE_RHT_GDN_MODE SGLANG_GDN_QKVZ_NVFP4 \
        SGLANG_LMHEAD_H22 SGLANG_QSA_PACKED_MXFP4 SGLANG_T21_SKIP SGLANG_PLE_Q4 \
        SGLANG_ASC_THINK SGLANG_ASC_THINK_CALIB \
        SGLANG_SM120_SHARED_EXPERT_CUDA SGLANG_SM120_ROUTER_SOFTMAX_CUDA \
        SGLANG_SM120_FUSED_ROUTER SGLANG_SM120_HC_MIX2_CUDA SGLANG_SM120_HC_FUSED_K1K2 \
        SGLANG_SM120_GDN_BA_CUDA SGLANG_SM120_GDN_QKVZ_BA_FUSED \
        SGLANG_SM120_NVFP4_OUTPROJ_V3 SGLANG_SM120_NVFP4_OUTPROJ_V4 SGLANG_SM120_GREEN_CTX \
        SGLANG_GDN_REPLAYSSM_V2 SGLANG_GDN_REPLAYSSM_V2_FLUSH_STEPS SGLANG_GDN_REPLAYSSM_V2_FLUSH_TOK \
        SGLANG_GDN_REPLAYSSM_V2_FP32_RESYNC SGLANG_GDN_REPLAYSSM_V2_NV_B1 SGLANG_GDN_REPLAYSSM_V2_ASYNC \
        SGLANG_SPARSE_CTX_ENABLE SGLANG_SPARSE_CTX_MODE SGLANG_SPARSE_CTX_BUDGET \
        SGLANG_SPARSE_CTX_MIN_TOKENS SGLANG_SPARSE_CTX_MIN_BUDGET SGLANG_SPARSE_CTX_MID_BUDGET \
        SGLANG_SPARSE_CTX_MAX_BUDGET SGLANG_SPARSE_CTX_SINK_TOKENS SGLANG_SPARSE_CTX_TAIL_TOKENS \
        SGLANG_SPARSE_CTX_WINDOW SGLANG_SPARSE_CTX_HALO SGLANG_SPARSE_CTX_HOPS \
        SGLANG_SPARSE_CTX_HOP_DECAY SGLANG_SPARSE_CTX_COOC_RADIUS SGLANG_SPARSE_CTX_RRF_K \
        SGLANG_SPARSE_CTX_EMBED_DIM SGLANG_SPARSE_CTX_PLE_HYGIENE SGLANG_SPARSE_CTX_LOG_STATS
  export SGLANG_HC_PREFILL_FUSED="bf16"
  export SGLANG_DENSE_NVFP4_PREFILL="off"
fi
export SGLANG_GDN_REPLAYSSM_V2="${SGLANG_GDN_REPLAYSSM_V2:-0}"
export SGLANG_SPARSE_CTX_ENABLE="${SGLANG_SPARSE_CTX_ENABLE:-0}"
export SGLANG_HB_BENCH_V2_HOOKS="${SGLANG_HB_BENCH_V2_HOOKS:-0}"
TOKEN_MAP="${TOKEN_MAP:-$EDITION_TOKEN_MAP}"
# Use the 32768-row public map for the recurrent head when configured and present.
if [ "${FLASH_NEXT_RECUR_HEAD+x}" != x ]; then
  if [ -n "$EDITION_RECUR_HEAD" ] && [ -f "$REPO/$EDITION_RECUR_HEAD" ]; then
    FLASH_NEXT_RECUR_HEAD="$EDITION_RECUR_HEAD"
  else
    FLASH_NEXT_RECUR_HEAD=""
  fi
fi
if [ -n "${FLASH_NEXT_RECUR_HEAD:-}" ]; then
  export SGLANG_RND_MTP_RECUR_HEAD="$FLASH_NEXT_RECUR_HEAD"
else
  unset SGLANG_RND_MTP_RECUR_HEAD
fi
export -n TOKEN_MAP
export PORT="${PORT:-8001}"
PYTHON="${PYTHON:-python3}"
if [ "$PRINT_ONLY" = 0 ]; then
  [ -d "$TARGET_MODEL" ] || { echo "[serve-fast] TARGET_MODEL must be a model directory" >&2; exit 2; }
  ASSETS=()
  [ "$TOKEN_MAP" = none ] || ASSETS+=("$TOKEN_MAP")
  [ -z "${FLASH_NEXT_RECUR_HEAD:-}" ] || ASSETS+=("$FLASH_NEXT_RECUR_HEAD")
  for asset in "${ASSETS[@]}"; do
    case "$asset" in /*) file="$asset" ;; *) file="$REPO/$asset" ;; esac
    [ -f "$file" ] || { echo "[serve-fast] required asset not found: $asset" >&2; exit 2; }
  done
fi
if [ "$EDITION_LOOPED" = 1 ]; then
  LOOP_PRESET="${LOOP_PRESET:-synth}"
  case "$LOOP_PRESET" in
    synth)  LOOP_PRESET_PASSES=2 ;;
    rlvr2)  LOOP_PRESET_PASSES=3 ;;
    s1b2k)  LOOP_PRESET_PASSES=3 ;;
    none)   LOOP_PRESET_PASSES=1 ;;
    *) echo "[serve-fast] LOOP_PRESET must be synth, rlvr2, s1b2k or none" >&2; exit 2 ;;
  esac
  if [ -z "${SGLANG_LOOPED_CKPT:-}" ]; then
    if [ "$LOOP_PRESET" = none ]; then
      export SGLANG_LOOPED_CKPT=none
    elif [ -n "${LOOP_ADAPTER_DIR:-}" ]; then
      export SGLANG_LOOPED_CKPT="${LOOP_ADAPTER_DIR%/}/${LOOP_PRESET}/adapter.safetensors"
    elif [ "$PRINT_ONLY" = 0 ]; then
      echo "[serve-fast] hyperloop requires LOOP_ADAPTER_DIR (from: hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop) or SGLANG_LOOPED_CKPT" >&2
      exit 2
    else
      export SGLANG_LOOPED_CKPT="<unset:${LOOP_PRESET}/adapter.safetensors>"
    fi
  fi
  if [ "$PRINT_ONLY" = 0 ] && [ "$SGLANG_LOOPED_CKPT" != none ] && [ ! -f "$SGLANG_LOOPED_CKPT" ]; then
    echo "[serve-fast] Looped adapter checkpoint not found: $SGLANG_LOOPED_CKPT" >&2
    exit 2
  fi
  export SGLANG_LOOPED_NUM_PASSES="${SGLANG_LOOPED_NUM_PASSES:-$LOOP_PRESET_PASSES}"
  export SGLANG_LOOPED_CD_OMEGA="${SGLANG_LOOPED_CD_OMEGA:-0.0}"
  export SGLANG_LOOPED_ADAPTIVE_TUNE="${SGLANG_LOOPED_ADAPTIVE_TUNE:-1}"
  if [ "$SGLANG_LOOPED_ADAPTIVE_TUNE" = 1 ] && [ "$SGLANG_LOOPED_NUM_PASSES" -ge 2 ]; then
    if [ -z "${SGLANG_ADAPTIVE_STEP_A:-}" ]; then
      if [ "$SGLANG_LOOPED_NUM_PASSES" -eq 2 ]; then
        export SGLANG_ADAPTIVE_STEP_A="6.8"
      else
        export SGLANG_ADAPTIVE_STEP_A="9.0"
      fi
    fi
  fi
fi
_LOOP_PASSES="${SGLANG_LOOPED_NUM_PASSES:-}"
_LOOP_CKPT_NORM="${SGLANG_LOOPED_CKPT:-}"
case "${_LOOP_CKPT_NORM,,}" in
  ""|none|off|0|false) _LOOP_CKPT_NORM="" ;;
esac
if [ -z "$_LOOP_PASSES" ] && [ -n "$_LOOP_CKPT_NORM" ]; then
  _LOOP_PASSES=3
fi
_LOOP_ACTIVE=0
if [[ "${_LOOP_PASSES:-1}" =~ ^[0-9]+$ ]] && (( _LOOP_PASSES > 1 )); then
  _LOOP_ACTIVE=1
fi
if [ "$_LOOP_ACTIVE" = 1 ]; then
  # Looped recurrent-depth guards (64L/80L): prevent double-pruning & W4A4 quant accumulation
  # across repeated core passes, and disable SM120 shared-expert CUDA kernels (hidden behind MoE).
  EDITION_PRUNE_TAU=0
  EDITION_SM120_SE_LOWBIT=""
  EDITION_SM120_MOE_V3=0
  export SGLANG_SM120_SHARED_EXPERT_CUDA="${SGLANG_SM120_SHARED_EXPERT_CUDA:-0}"
  export SGLANG_SM120_SE_LOWBIT="${SGLANG_SM120_SE_LOWBIT-}"
  export SGLANG_SM120_MOE_V3="${SGLANG_SM120_MOE_V3:-0}"
  if [ "$FLASH_NEXT_EDITION" = hyper ] || [ "$FLASH_NEXT_EDITION" = hyperpro ] || [ "$FLASH_NEXT_EDITION" = hyperloop ]; then
    EDITION_LOEA_PRESET="L1_guard_p2_k4"
    EDITION_ADAPTIVE_STEP_A="6.8"
    EDITION_ADAPTIVE_STEP_B="0.33"
  fi
  if [[ "${CONC:-4}" =~ ^[0-9]+$ ]] && (( ${CONC:-4} <= 4 )) && (( _LOOP_PASSES <= 2 )); then
    export SGLANG_QSA_PACKED_MXFP4="${SGLANG_QSA_PACKED_MXFP4:-0}"
  else
    export SGLANG_QSA_PACKED_MXFP4="${SGLANG_QSA_PACKED_MXFP4:-1}"
  fi
  # Scale HiCache EK prepin unit from 48L (13 QSA+MTP = 425984B) to 64L/80L (13 + 4*(T-1) layers).
  export SGLANG_HICACHE_PREPIN_REGISTER_UNIT="${SGLANG_HICACHE_PREPIN_REGISTER_UNIT:-$(( (13 + 4 * (_LOOP_PASSES - 1)) * 32768 ))}"
elif [ "$EDITION_PACKED_MXFP4" = 1 ] || [ "${SGLANG_QSA_PACKED_MXFP4+x}" = x ]; then
  export SGLANG_QSA_PACKED_MXFP4="${SGLANG_QSA_PACKED_MXFP4:-$EDITION_PACKED_MXFP4}"
fi
# Lossless 1-layer MTP draft-side acceleration (kill switches: =0).
export SGLANG_DRAFT_EXTEND_COMPACT="${SGLANG_DRAFT_EXTEND_COMPACT:-1}"
export SGLANG_MTP_SPARSE_IDX_ONCE="${SGLANG_MTP_SPARSE_IDX_ONCE:-1}"
export SGLANG_SM120_DRAFT_FAST="${SGLANG_SM120_DRAFT_FAST:-1}"
export SGLANG_DL_WHILE="${SGLANG_DL_WHILE:-1}"
# 0-byte bit-exact speedups active across all editions (kill switches: =0).
export SGLANG_NVFP4_GEMV_PTX="${SGLANG_NVFP4_GEMV_PTX:-1}"
export SGLANG_HC_SIDE_GATE_ALL="${SGLANG_HC_SIDE_GATE_ALL:-1}"
export SGLANG_HC_PREFILL_FUSED="${SGLANG_HC_PREFILL_FUSED-$EDITION_HC_PREFILL_FUSED}"
export SGLANG_RND_VT_DENSE="${SGLANG_RND_VT_DENSE:-1}"
export SGLANG_RND_VT_DENSE_MIN_ROWS="${SGLANG_RND_VT_DENSE_MIN_ROWS:-16}"
# SM120 step-time kernel fusions & low-M NVFP4 Fused MoE.
export HB_1K_RHT_CUDA="${HB_1K_RHT_CUDA:-$EDITION_HB_1K}"
export HB_1K_H22_OPT="${HB_1K_H22_OPT:-$EDITION_HB_1K}"
export HB_1K_DRAFT_HEAD_FUSED="${HB_1K_DRAFT_HEAD_FUSED:-1}"
export HB_1K_DRAFT_MISC_FUSED="${HB_1K_DRAFT_MISC_FUSED:-$EDITION_HB_1K}"
export HB_1K_QSA_OPT="${HB_1K_QSA_OPT:-$EDITION_HB_1K}"
export HB_1K_MTP_FC_MODE="${HB_1K_MTP_FC_MODE-$EDITION_HB_1K_MTP_FC}"
export HB_1K_HC_MODE="${HB_1K_HC_MODE-$EDITION_HB_1K_HC}"
_EDITION_SM120_HC_MODE=0
if [ "$EDITION_SM120_DECODE" = 1 ]; then _EDITION_SM120_HC_MODE=3; fi
export SGLANG_SM120_SHARED_EXPERT_CUDA="${SGLANG_SM120_SHARED_EXPERT_CUDA:-$EDITION_SM120_DECODE}"
export SGLANG_SM120_SE_LOWBIT="${SGLANG_SM120_SE_LOWBIT-$EDITION_SM120_SE_LOWBIT}"
export SGLANG_SM120_ROUTER_SOFTMAX_CUDA="${SGLANG_SM120_ROUTER_SOFTMAX_CUDA:-$EDITION_SM120_DECODE}"
export SGLANG_SM120_FUSED_ROUTER="${SGLANG_SM120_FUSED_ROUTER:-$EDITION_SM120_FUSED_ROUTER}"
export SGLANG_SM120_HC_MIX2_CUDA="${SGLANG_SM120_HC_MIX2_CUDA:-$_EDITION_SM120_HC_MODE}"
export SGLANG_SM120_HC_K2_MAX_M="${SGLANG_SM120_HC_K2_MAX_M:-8}"
export SGLANG_SM120_HC_FUSED_K1K2="${SGLANG_SM120_HC_FUSED_K1K2:-$EDITION_SM120_HC_FUSED_K1K2}"
export SGLANG_SM120_HC_FUSED_K1K2_MAX_M="${SGLANG_SM120_HC_FUSED_K1K2_MAX_M:-8}"
export SGLANG_SM120_GDN_BA_CUDA="${SGLANG_SM120_GDN_BA_CUDA:-$EDITION_SM120_DECODE}"
export SGLANG_SM120_GDN_BA_MAX_M="${SGLANG_SM120_GDN_BA_MAX_M:-8}"
export SGLANG_SM120_GDN_QKVZ_BA_FUSED="${SGLANG_SM120_GDN_QKVZ_BA_FUSED:-$EDITION_SM120_GDN_QKVZ_BA_FUSED}"
export SGLANG_SM120_GDN_QKVZ_BA_VARIANT="${SGLANG_SM120_GDN_QKVZ_BA_VARIANT:-0}"
export SGLANG_SM120_GDN_QKVZ_BA_MAX_M="${SGLANG_SM120_GDN_QKVZ_BA_MAX_M:-8}"
export SGLANG_SM120_NVFP4_OUTPROJ_V4="${SGLANG_SM120_NVFP4_OUTPROJ_V4:-$EDITION_SM120_NVFP4_OUTPROJ_V4}"
export SGLANG_SM120_NVFP4_OUTPROJ_V4_MAX_M="${SGLANG_SM120_NVFP4_OUTPROJ_V4_MAX_M:-4}"
export SGLANG_SM120_GREEN_CTX="${SGLANG_SM120_GREEN_CTX:-$EDITION_SM120_GREEN_CTX}"
export SGLANG_SM120_GREEN_CTX_SM_SMALL="${SGLANG_SM120_GREEN_CTX_SM_SMALL:-16}"
export SGLANG_SM120_LOWM_MOE="${SGLANG_SM120_LOWM_MOE:-$EDITION_SM120_LOWM_MOE}"
export SGLANG_SM120_LOWM_MOE_MAX_M="${SGLANG_SM120_LOWM_MOE_MAX_M:-64}"
export SGLANG_SM120_LOWM_MOE_VARIANT="${SGLANG_SM120_LOWM_MOE_VARIANT:-0}"
export SGLANG_SM120_LOWM_MOE_DET="${SGLANG_SM120_LOWM_MOE_DET:-1}"
export SGLANG_GDN_BOUNDARY_COND="${SGLANG_GDN_BOUNDARY_COND:-$EDITION_GDN_BOUNDARY_COND}"
export SGLANG_SM120_MOE_PERSISTENT="${SGLANG_SM120_MOE_PERSISTENT:-$EDITION_SM120_MOE_PERSISTENT}"
export SGLANG_SM120_MOE_PERSISTENT_MAX_M="${SGLANG_SM120_MOE_PERSISTENT_MAX_M:-8}"
export SGLANG_SM120_MOE_PERSISTENT_CTAS="${SGLANG_SM120_MOE_PERSISTENT_CTAS:-0}"
export SGLANG_SM120_MOE_V3="${SGLANG_SM120_MOE_V3:-$EDITION_SM120_MOE_V3}"
export SGLANG_SM120_MOE_V3_MIN_M="${SGLANG_SM120_MOE_V3_MIN_M:-16}"
export SGLANG_SM120_MOE_V3_VARIANT="${SGLANG_SM120_MOE_V3_VARIANT:-0}"
export CONC="${CONC:-4}"
export DISPLAY_RESERVE_GB="${DISPLAY_RESERVE_GB:-7}" GPU_MEMORY_GB="${GPU_MEMORY_GB:-95.6}"
export WA_MEM_FRACTION="${WA_MEM_FRACTION:-0.96}" FLASH_NEXT_HICACHE_GB="${FLASH_NEXT_HICACHE_GB:-32}"
export FLASH_NEXT_PD_INTERVAL="${FLASH_NEXT_PD_INTERVAL:-0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export PYTHONNOUSERSITE=1
export LANG="${LANG:-C.UTF-8}" LC_ALL="${LC_ALL:-C.UTF-8}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FLASHINFER_NO_DOWNLOAD=1 SGLANG_LOG_MS=1
# Capture the user's XDG base and cache-dir overrides before assigning per-application defaults.
_CALLER_SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR+x}"
_CALLER_FI_WORKSPACE="${FLASHINFER_WORKSPACE_BASE+x}"
CACHE_BASE="${XDG_CACHE_HOME:-$HOME/.cache}/flash-next-fast/$FLASH_NEXT_EDITION"
export HF_HOME="${HF_HOME:-$CACHE_BASE/hf}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_BASE/xdg}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HUB_CACHE}" TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HUB_CACHE}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_BASE/triton}" SGLANG_JIT_CACHE_DIR="${SGLANG_JIT_CACHE_DIR:-$CACHE_BASE/jit}"
export SGLANG_NVFP4_CACHE_DIR="${SGLANG_NVFP4_CACHE_DIR:-$CACHE_BASE/nvfp4}" SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-$CACHE_BASE/sglang}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_BASE/inductor}" CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$CACHE_BASE/cuda}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$CACHE_BASE/extensions}" TORCH_HOME="${TORCH_HOME:-$CACHE_BASE/torch}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$CACHE_BASE/numba}" TRITON_HOME="${TRITON_HOME:-$CACHE_BASE/triton-home}"
export TMPDIR="${TMPDIR:-$CACHE_BASE/tmp}"
export TMP="${TMP:-$TMPDIR}" TEMP="${TEMP:-$TMPDIR}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$CACHE_BASE/runtime}" SGLANG_OEA_CTL_FILE="${SGLANG_OEA_CTL_FILE:-$CACHE_BASE/oea/flash-next.ctl}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$CACHE_BASE/workspace}"
# Edition-scoped dense NVFP4 quantization (d4_rht) & H22 hybrid lm_head.
export SGLANG_DENSE_NVFP4="${SGLANG_DENSE_NVFP4-$EDITION_DENSE_NVFP4}"
export SGLANG_DENSE_NVFP4_MSE="${SGLANG_DENSE_NVFP4_MSE:-$EDITION_DENSE_NVFP4_MSE}"
export SGLANG_DENSE_RHT="${SGLANG_DENSE_RHT:-$EDITION_DENSE_RHT}"
export SGLANG_DENSE_RHT_GDN_MODE="${SGLANG_DENSE_RHT_GDN_MODE-$EDITION_DENSE_RHT_GDN_MODE}"
if [ -n "$SGLANG_DENSE_NVFP4" ]; then
  export SGLANG_DENSE_NVFP4_CACHE="${SGLANG_DENSE_NVFP4_CACHE:-1}"
  export SGLANG_DENSE_NVFP4_CACHE_DIR="${SGLANG_DENSE_NVFP4_CACHE_DIR:-$CACHE_BASE/d4_rht}"
  export SGLANG_NVFP4_EXTEND_OPT="${SGLANG_NVFP4_EXTEND_OPT:-1}"
  export SGLANG_NVFP4_OUTPROJ_USE_TABLE="${SGLANG_NVFP4_OUTPROJ_USE_TABLE:-1}"
  export SGLANG_NVFP4_GEMV_V4_TILES="${SGLANG_NVFP4_GEMV_V4_TILES:-$EDITION_SM120_DECODE}"
  export SGLANG_SM120_NVFP4_OUTPROJ_V3="${SGLANG_SM120_NVFP4_OUTPROJ_V3:-$EDITION_SM120_DECODE}"
  export SGLANG_SM120_NVFP4_OUTPROJ_V3_MAX_M="${SGLANG_SM120_NVFP4_OUTPROJ_V3_MAX_M:-8}"
fi
export SGLANG_LMHEAD_H22="${SGLANG_LMHEAD_H22-$EDITION_LMHEAD_H22}"
if [ -n "$SGLANG_LMHEAD_H22" ]; then
  export SGLANG_LMHEAD_H22_CACHE_DIR="${SGLANG_LMHEAD_H22_CACHE_DIR:-$CACHE_BASE/h22}"
  if [ -n "${SGLANG_LMHEAD_H22_HOT_MAP-$EDITION_LMHEAD_H22_HOT_MAP}" ]; then
    export SGLANG_LMHEAD_H22_HOT_MAP="${SGLANG_LMHEAD_H22_HOT_MAP-$EDITION_LMHEAD_H22_HOT_MAP}"
  else
    unset SGLANG_LMHEAD_H22_HOT_MAP
  fi
fi
if [ "$CONC" = 8 ]; then
  if [ "$EDITION_LOOPED" = 1 ] && [ "${SGLANG_LOOPED_ADAPTIVE_TUNE:-1}" = 1 ] && [ "${SGLANG_LOOPED_NUM_PASSES:-1}" -ge 2 ]; then
    if [ "$SGLANG_LOOPED_NUM_PASSES" -eq 2 ] && [ -f "$REPO/adaptive/w16_c8_loop_t2.json" ]; then
      export ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$REPO/adaptive/w16_c8_loop_t2.json}"
    elif [ "$SGLANG_LOOPED_NUM_PASSES" -ge 3 ] && [ -f "$REPO/adaptive/w16_c8_loop_t3.json" ]; then
      export ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$REPO/adaptive/w16_c8_loop_t3.json}"
    else
      export ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$REPO/adaptive/w16_c8.json}"
    fi
  else
    export ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$REPO/adaptive/w16_c8.json}"
  fi
elif [ "$CONC" = 16 ] || [ "$CONC" = 32 ]; then
  export ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$REPO/adaptive/w16_c$CONC.json}"
else
  export ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$REPO/adaptive/w16_c4.json}"
fi
export SGLANG_TACTIC_ROWS="${SGLANG_TACTIC_ROWS:-0}"
PREBUILT_CACHE="${PREBUILT_CACHE:-0}"
export -n PREBUILT_CACHE
case "$PREBUILT_CACHE" in
  0|1) ;;
  *) echo "[serve-fast] PREBUILT_CACHE must be 0 or 1" >&2; exit 2 ;;
esac
unset FLASHINFER_DISABLE_JIT FLASHINFER_P2_NO_NINJA
unset SGLANG_TACTIC_ROWS_APPROVED_SHA256
if [ "$PREBUILT_CACHE" = 1 ]; then export FLASHINFER_P2_NO_NINJA=1; fi

case "$CONC" in
  1|4|6|8|16|32) ;;
  *) echo "[serve-fast] CONC must be 1, 4, 6, 8, 16 or 32" >&2; exit 2 ;;
esac
if [ "$CONC" != 1 ] && [ "$PROFILE" != wa ]; then
  echo "[serve-fast] CONC=4/6/8/16/32 requires profile wa" >&2; exit 2
fi
# Expert residency is opt-in. Do not alter the inherited environment when off.
EXPERT_TIER_K="${EXPERT_TIER_K:-0}"
if [[ ! "$EXPERT_TIER_K" =~ ^(0|[1-9][0-9]{0,2})$ ]] || ((EXPERT_TIER_K > 512)); then
  echo "[serve-fast] EXPERT_TIER_K must be an integer in 0..512" >&2; exit 2
fi
if ((EXPERT_TIER_K > 0)); then
  # H40 rewrites the VT MoE prologue and is untested with the expert tier.
  EXPERT_TIER_VT_KERNELS="$REPO/flashinfer-vt/flashinfer/data/csrc/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh"
  if [ -f "$EXPERT_TIER_VT_KERNELS" ] && grep -qF 'H40 S2' "$EXPERT_TIER_VT_KERNELS"; then
    echo "[serve-fast] EXPERT_TIER_K>0 has not been tested with the H40 FlashInfer patch (flashinfer-vt carries it); rebuild flashinfer-vt without h40.patch in a fresh FLASHINFER_WORKSPACE_BASE, or set EXPERT_TIER_K=0" >&2
    exit 2
  fi
  EXPERT_TIER_HOT="${EXPERT_TIER_HOT:-$REPO/expert-tier/hot-set.json}"
  EXPERT_TIER_SOURCE="${EXPERT_TIER_SOURCE:-mmap}"
  EXPERT_TIER_KEEP="${EXPERT_TIER_KEEP:-60}"
  if [[ ! "$EXPERT_TIER_KEEP" =~ ^(0|[1-9][0-9]{0,3})$ ]] ||
     ((EXPERT_TIER_KEEP != 0 && (EXPERT_TIER_KEEP < 5 || EXPERT_TIER_KEEP > 3600))); then
    echo "[serve-fast] EXPERT_TIER_KEEP must be 0 or seconds in 5..3600" >&2; exit 2
  fi
  [ -f "$EXPERT_TIER_HOT" ] || {
    echo "[serve-fast] expert tier HOT file not found: $EXPERT_TIER_HOT" >&2; exit 2;
  }
  # Route each graph batch to the greatest table bucket <= batch (or first).
  # Verify/extend has steps+1 rows per request, each with top-k 10.
  EXPERT_TIER_ROWS="$("$PYTHON" -I -B -c '
import bisect, json, sys
with open(sys.argv[1]) as stream:
    table = {int(k): v["candidate_steps"] for k, v in json.load(stream).items() if k.isdigit()}
keys = sorted(table)
if not keys or any(not v or any(type(s) is not int or s < 0 for s in v) for v in table.values()):
    sys.exit("[serve-fast] invalid adaptive candidate_steps table")
print(max(bs * (max(table[keys[max(0, bisect.bisect_right(keys, bs)-1)]]) + 1)
          for bs in range(1, int(sys.argv[2])+1)))
' "$ADAPTIVE_CONFIG" "$CONC")"
  EXPERT_TIER_REQUIRED=$((10 * EXPERT_TIER_ROWS))
  if ((EXPERT_TIER_K < EXPERT_TIER_REQUIRED)); then
    echo "[serve-fast] warning: expert tier K=$EXPERT_TIER_K < required K=$EXPERT_TIER_REQUIRED (M=$EXPERT_TIER_ROWS, 10*M); some calls use the arena fallback" >&2
  fi
  export MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-${CONTEXT_LENGTH:-262144}}"
  export SGLANG_MOE_PRUNE_IN_PROLOGUE=0
  if [ "$EXPERT_TIER_SOURCE" = pinned ]; then
    export SGLANG_EXPERT_TIER_BULK="${SGLANG_EXPERT_TIER_BULK:-1}"
  fi
  export SGLANG_EXPERT_TIER_K="$EXPERT_TIER_K" SGLANG_EXPERT_TIER_HOT="$EXPERT_TIER_HOT"
  export SGLANG_EXPERT_TIER_SOURCE="$EXPERT_TIER_SOURCE" SGLANG_EXPERT_TIER_GATHER="${SGLANG_EXPERT_TIER_GATHER:-v2}"
  export SGLANG_EXPERT_TIER_GATHER_CHUNK="${SGLANG_EXPERT_TIER_GATHER_CHUNK:-8192}" SGLANG_EXPERT_TIER_GATHER_CTAS="${SGLANG_EXPERT_TIER_GATHER_CTAS:-376}"
  export SGLANG_EXPERT_TIER_PRETOUCH="${SGLANG_EXPERT_TIER_PRETOUCH:-1}" SGLANG_EXPERT_TIER_DECIDE=sort SGLANG_EXPERT_TIER_PREDICT=0
  export SGLANG_EXPERT_TIER_KEEP="$EXPERT_TIER_KEEP" SGLANG_EXPERT_TIER_TIMING=0
  export SGLANG_EXPERT_TIER_ARENA=v2 SGLANG_EXPERT_TIER_PREFETCH=0 SGLANG_EXPERT_TIER_FUSED=0 SGLANG_EXPERT_TIER_POLICY=lru
  export SGLANG_EXPERT_TIER_SKIP_EMPTY=0 SGLANG_RND_PLE_META=1
fi
OEA="${OEA:-$EDITION_OEA}"
EDITION_DL_TAU_BY_S="${EDITION_DL_TAU_BY_S:-3:0.1,7:0.2,15:0.4,31:0.5}"
EDITION_DL_STEPUP=1
EDITION_VT_TAU=''
WA_DEFAULT_CONFIG="$REPO/adaptive/w16_c4.json"
WA_SLOTS=10
WA_CHUNK=4096
WA_GRAPH_BS=(1)
if [ "$PROFILE" = wa ] && [ "$CONC" != 1 ]; then
  WA_DEFAULT_CONFIG="$REPO/adaptive/w16_c$CONC.json"
  WA_SLOTS=$((5 * CONC))
  WA_CHUNK=8192
  if [ "$FLASH_NEXT_EDITION" = normal ]; then
    case "${FLASH_NEXT_CHUNK-8192}" in
      4096|8192|16384|32768) WA_CHUNK="${FLASH_NEXT_CHUNK-8192}" ;;
      *) echo "[serve-fast] FLASH_NEXT_CHUNK must be 4096, 8192, 16384 or 32768" >&2; exit 2 ;;
    esac
    WA_PD_INTERVAL="${FLASH_NEXT_PD_INTERVAL-0}"
    if [[ ! "$WA_PD_INTERVAL" =~ ^[0-9]+$ ]]; then
      echo "[serve-fast] FLASH_NEXT_PD_INTERVAL must be a nonnegative integer" >&2; exit 2
    fi
  fi
  WA_HICACHE_GB="${FLASH_NEXT_HICACHE_GB-0}"
  if [[ ! "$WA_HICACHE_GB" =~ ^[0-9]+$ ]]; then
    echo "[serve-fast] FLASH_NEXT_HICACHE_GB must be a nonnegative integer" >&2; exit 2
  fi
  WA_GRAPH_BS=()
  if [ "$CONC" = 32 ] && { ((EXPERT_TIER_K > 0)) || [ "${SGLANG_SM120_SUB4BIT_MOE:-0}" = 1 ]; } && [ "${MINIGUN32_DENSE_GRAPH_BS:-0}" != 1 ]; then
    WA_GRAPH_BS=(1 2 3 4 5 6 7 8 10 12 14 16 20 24 28 32)
  else
    for ((bs=1; bs<=CONC; bs++)); do WA_GRAPH_BS+=("$bs"); done
  fi
  WA_MEM_FRACTION="${WA_MEM_FRACTION:-0.96}"
  export SGLANG_FP8_W8A16_GEMV_MAX_M="${SGLANG_FP8_W8A16_GEMV_MAX_M:-32}"
  export SGLANG_NVFP4_GEMV_MAX_M="${SGLANG_NVFP4_GEMV_MAX_M:-32}"
  export SGLANG_HC_MIX2_MAX_ROWS="${SGLANG_HC_MIX2_MAX_ROWS:-$EDITION_HC_MIX2_MAX_ROWS}"
  # OUTPUT-CHANGING: target GDN in_proj_qkvz through the NVFP4 GEMV for small decode batches (an FP8 copy stays for
  # prefill). Costs about 0.55 GB of KV pool; falls back to FP8 by itself on a shape mismatch or OOM.
  # Off by default in normal (strict non-degrading FP8 baseline); on by default in hyperpro. Override: SGLANG_GDN_QKVZ_NVFP4=0|1
  export SGLANG_GDN_QKVZ_NVFP4="${SGLANG_GDN_QKVZ_NVFP4:-$EDITION_GDN_QKVZ_NVFP4}"
  export SGLANG_OPT_MAMBA_NONE_MODE_SIZING="${SGLANG_OPT_MAMBA_NONE_MODE_SIZING:-1}"
fi
if [ "$CONC" != 1 ]; then
  WA_LAUNCH_SLOTS="${MAMBA_SLOTS:-$WA_SLOTS}"
  if [[ ! "$WA_LAUNCH_SLOTS" =~ ^[1-9][0-9]*$ ]] ||
     [[ ${#WA_LAUNCH_SLOTS} -lt ${#WA_SLOTS} ]] ||
     { [[ ${#WA_LAUNCH_SLOTS} -eq ${#WA_SLOTS} ]] && [[ "$WA_LAUNCH_SLOTS" < "$WA_SLOTS" ]]; }; then
    echo "[serve-fast] MAMBA_SLOTS must be an integer >= $WA_SLOTS for CONC=$CONC" >&2; exit 2
  fi
  TRAILING=("$@")
  for ((i=0; i<${#TRAILING[@]}; i++)); do
    flag="${TRAILING[i]%%=*}"
    case "$flag" in
      --max-running-requests) expected="$CONC" ;;
      --max-mamba-cache-size) expected="$WA_LAUNCH_SLOTS" ;;
      --chunked-prefill-size) expected="$WA_CHUNK" ;;
      --prefill-decode-interval)
        [ "$FLASH_NEXT_EDITION" = normal ] || continue
        expected="$WA_PD_INTERVAL" ;;
      --enable-hierarchical-cache)
        [ "$FLASH_NEXT_EDITION" = normal ] || [ "${FLASH_NEXT_HICACHE_GB+x}" = x ] || continue
        if [[ "$WA_HICACHE_GB" =~ ^0+$ ]] || [[ "${TRAILING[i]}" == *=* ]] ||
           { ((i+1<${#TRAILING[@]})) && [[ "${TRAILING[i+1]}" != --* ]]; }; then
          echo "[serve-fast] $flag conflicts with FLASH_NEXT_HICACHE_GB=$WA_HICACHE_GB" >&2; exit 2
        fi
        continue ;;
      --hicache-size|--hicache-host-memory-mode|--hicache-write-policy|--hicache-io-backend|--hicache-mem-layout)
        [ "$FLASH_NEXT_EDITION" = normal ] || [ "${FLASH_NEXT_HICACHE_GB+x}" = x ] || continue
        if [[ "$WA_HICACHE_GB" =~ ^0+$ ]]; then
          echo "[serve-fast] $flag conflicts with FLASH_NEXT_HICACHE_GB=$WA_HICACHE_GB" >&2; exit 2
        fi
        case "$flag" in
          --hicache-size) expected="$WA_HICACHE_GB" ;;
          --hicache-host-memory-mode) expected=cache ;;
          --hicache-write-policy) expected=write_through ;;
          --hicache-io-backend) expected=kernel ;;
          --hicache-mem-layout) expected=page_first ;;
        esac ;;
      --hicache-storage-*|--hicache-prefetch-*)
        [ "$FLASH_NEXT_EDITION" = normal ] || [ "${FLASH_NEXT_HICACHE_GB+x}" = x ] || continue
        echo "[serve-fast] $flag conflicts with RAM-only HiCache" >&2; exit 2 ;;
      --cuda-graph-bs|--cuda-graph-bs-decode) expected="${WA_GRAPH_BS[*]}" ;;
      *) continue ;;
    esac
    values=()
    if [[ "${TRAILING[i]}" == *=* ]]; then
      values+=("${TRAILING[i]#*=}")
    else
      while ((i+1<${#TRAILING[@]})) && [[ "${TRAILING[i+1]}" != --* ]]; do
        i=$((i+1)); values+=("${TRAILING[i]}")
        [[ "$flag" == --cuda-graph-bs* ]] || break
      done
    fi
    if [ "${values[*]}" != "$expected" ] ||
       { [[ "$flag" == --cuda-graph-bs* ]] && [ "${#values[@]}" -ne "${#WA_GRAPH_BS[@]}" ]; }; then
      echo "[serve-fast] $flag conflicts with CONC=$CONC (expected $expected)" >&2; exit 2
    fi
  done
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
export SGLANG_FP8_W8A16_GEMV="${SGLANG_FP8_W8A16_GEMV:-1}" SGLANG_GDN_BA_TRITON_GEMV="${SGLANG_GDN_BA_TRITON_GEMV:-1}"
export SGLANG_KV_FP8_FUSED_STORE=${SGLANG_KV_FP8_FUSED_STORE:-1}
export SGLANG_HC_MIX2=${SGLANG_HC_MIX2:-1}
export FLASHINFER_GDN_WY_STRIDED_QKV=${FLASHINFER_GDN_WY_STRIDED_QKV:-1}
export SGLANG_DRAFT_LOGITS_OUT=${SGLANG_DRAFT_LOGITS_OUT:-1}
export SGLANG_ROUTER_GEMV=${SGLANG_ROUTER_GEMV:-1}
export SGLANG_HC_MIX2_FP8=${SGLANG_HC_MIX2_FP8:-1}
export SGLANG_SHARED_GATEUP_FUSED=${SGLANG_SHARED_GATEUP_FUSED:-1}
export SGLANG_DRAFT_SKIP_VOCAB_WEIGHTS=${SGLANG_DRAFT_SKIP_VOCAB_WEIGHTS:-1}
export SGLANG_QSA_META_PAGE_PARALLEL=${SGLANG_QSA_META_PAGE_PARALLEL:-1}
# Key-split QSA indexer prefill (bit-identical logits). SGLANG_QSA_MQA_KSPLIT=0 turns it off.
export SGLANG_QSA_MQA_KSPLIT=${SGLANG_QSA_MQA_KSPLIT:-1}
export SGLANG_MTP_EMBED_TABLE=${SGLANG_MTP_EMBED_TABLE:-1}
export SGLANG_GDN_CONV_CHAIN_PARALLEL=${SGLANG_GDN_CONV_CHAIN_PARALLEL:-1}
export SGLANG_GDN_PROJ_DIRECT_LAYOUT=${SGLANG_GDN_PROJ_DIRECT_LAYOUT:-1}
export SGLANG_GDN_AB_STASH_DIRECT=${SGLANG_GDN_AB_STASH_DIRECT:-1}
export SGLANG_HC_GATE_EARLY=${SGLANG_HC_GATE_EARLY:-2}
export SGLANG_SHARED_GATE_EARLY=${SGLANG_SHARED_GATE_EARLY:-1}
export SGLANG_HC_APPLY_MIX_FUSED=${SGLANG_HC_APPLY_MIX_FUSED:-1}
export SGLANG_HC_LAYER_APPLY_FUSED=${SGLANG_HC_LAYER_APPLY_FUSED:-1}
export SGLANG_NORM_INTO_GEMV=${SGLANG_NORM_INTO_GEMV:-1}
if [ "${E_DRAFT:-1}" = 1 ] && [ "$PROFILE" != ngram ]; then
  export SGLANG_MTP_LMHEAD_NVFP4=${SGLANG_MTP_LMHEAD_NVFP4:-1} SGLANG_RND_DRAFT_CTX_VOCAB=${SGLANG_RND_DRAFT_CTX_VOCAB:-256}
  export SGLANG_RND_DRAFT_CTX_TOPK=${SGLANG_RND_DRAFT_CTX_TOPK:-0}
fi
export SGLANG_MTP_LMHEAD_NVFP4=${SGLANG_MTP_LMHEAD_NVFP4:-0}
# OUTPUT-CHANGING: singleton-route pruning in FlashInfer's fused routing prologue.
# Off by default in normal (strict non-degrading FP8 baseline); 0.08 in hyperpro. Override: PRUNE_TAU=0.08 or =0
export SGLANG_MOE_PRUNE_SINGLETON_TAU=${SGLANG_MOE_PRUNE_SINGLETON_TAU:-${PRUNE_TAU:-$EDITION_PRUNE_TAU}}
export SGLANG_MOE_PRUNE_IN_PROLOGUE=${SGLANG_MOE_PRUNE_IN_PROLOGUE:-1}
export SGLANG_LMHEAD_NVFP4=${SGLANG_LMHEAD_NVFP4:-0}
export FLASHINFER_MOE_PACK_GROUPS=${FLASHINFER_MOE_PACK_GROUPS:-1}
export SGLANG_TRITON_PDL=${SGLANG_TRITON_PDL:-1}
# Start-up path (cold start, RTX PRO 6000 Max-Q, 32 GB HiCache). Each switch is read only at start-up; set it to 0 (or as
# noted) to get the previous behaviour. Cold ready went from 88.2 s to about 37 s with all of them on.
# HiCache host pool: fill its pages in paced steps and keep 1 GiB of RAM free while filling (MIN_FREE_MB=2048 = before);
# touch the pages from 4 threads; pin the pool after the CUDA graphs instead of before them.
export SGLANG_HICACHE_PACED_POPULATE=${SGLANG_HICACHE_PACED_POPULATE:-1}
export SGLANG_HICACHE_POPULATE_MIN_FREE_MB="${SGLANG_HICACHE_POPULATE_MIN_FREE_MB:-1024}"
export SGLANG_HICACHE_POPULATE_TOUCH="${SGLANG_HICACHE_POPULATE_TOUCH:-1}"
export SGLANG_HICACHE_PREPIN_LATE="${SGLANG_HICACHE_PREPIN_LATE:-1}"
export SGLANG_HICACHE_POPULATE_TOUCH_THREADS_HICACHE="${SGLANG_HICACHE_POPULATE_TOUCH_THREADS_HICACHE:-8}"
export SGLANG_HICACHE_PREPIN_PRIVATE="${SGLANG_HICACHE_PREPIN_PRIVATE:-1}"
# Keep Python's cyclic GC off during imports and freeze the objects alive at target load (45.6 -> 39.5 s).
export SGLANG_LOAD_GC_FREEZE="${SGLANG_LOAD_GC_FREEZE:-1}"
export SGLANG_IMPORT_GC_OFF="${SGLANG_IMPORT_GC_OFF:-1}"
# Draft (MTP) and graph set-up: precomputed index plan, one GC pass after graph capture (SGLANG_GRAPH_GC_COLLECT= for
# every graph), persistent CuTe DSL and GDN DSL compile caches, ahead-of-time GDN kernels (target_verify 12.5 -> 3.1 s),
# one pinned FlashInfer workspace slab, and the PLE host buffer as anonymous memory (SGLANG_PLE_HOST_ALLOC= for pinned).
export SGLANG_MTP_INDEX_PLAN="${SGLANG_MTP_INDEX_PLAN:-1}"
export SGLANG_GRAPH_GC_COLLECT="${SGLANG_GRAPH_GC_COLLECT-once}"
export SGLANG_CUTE_DSL_PERSIST="${SGLANG_CUTE_DSL_PERSIST:-1}"
export SGLANG_FI_PINNED_SLAB="${SGLANG_FI_PINNED_SLAB:-1}"
export SGLANG_PLE_HOST_ALLOC="${SGLANG_PLE_HOST_ALLOC-anon}"
export SGLANG_GDN_DSL_PERSIST="${SGLANG_GDN_DSL_PERSIST:-1}"
export SGLANG_GDN_AOT="${SGLANG_GDN_AOT:-1}"
# Read the draft weights in the background while the target loads, under a lock so the two reads do not interleave.
export SGLANG_MTP_PREFETCH="${SGLANG_MTP_PREFETCH:-1}"
export SGLANG_MTP_PREFETCH_LOCK="${SGLANG_MTP_PREFETCH_LOCK:-1}"
# Weight read: kernel readahead plus a page touch ahead of the loader, O_DIRECT reads of large tensors, one bulk read per
# MoE expert group through a staged host-to-device copy with an expert-map index, and a reused header scratch buffer
# (88.2 -> 61.8 s together with the next block; the header scratch alone 12.75 -> 11.56 s of target load).
export SGLANG_WEIGHT_READAHEAD="${SGLANG_WEIGHT_READAHEAD:-1}"
export SGLANG_WEIGHT_READAHEAD_TOUCH="${SGLANG_WEIGHT_READAHEAD_TOUCH:-1}"
export SGLANG_WEIGHT_DIRECT_READ="${SGLANG_WEIGHT_DIRECT_READ:-1}"
export SGLANG_EXPERT_MAP_INDEX="${SGLANG_EXPERT_MAP_INDEX:-1}"
export SGLANG_MOE_STAGED_H2D="${SGLANG_MOE_STAGED_H2D:-1}"
export SGLANG_MOE_BULK_LOAD="${SGLANG_MOE_BULK_LOAD:-1}"
export SGLANG_MOE_BULK_LOAD_BLOCK_MB="${SGLANG_MOE_BULK_LOAD_BLOCK_MB:-64}"
export SGLANG_MOE_BULK_LOAD_EXACT_SLOT="${SGLANG_MOE_BULK_LOAD_EXACT_SLOT:-1}"
export SGLANG_MOE_BULK_PLAN_CACHE="${SGLANG_MOE_BULK_PLAN_CACHE:-1}"
export SGLANG_MOE_BULK_PLAN_CACHE_DIR="${SGLANG_MOE_BULK_PLAN_CACHE_DIR:-$CACHE_BASE/bulk_plan}"
export SGLANG_BULK_HEADER_SCRATCH="${SGLANG_BULK_HEADER_SCRATCH:-1}"
# Overlap host set-up with the load: pin the HiCache pool and allocate the PLE host buffer on helper threads, batch the
# MTP embedding table, start the HTTP front end early, warm the GDN prefill kernel, and log front-end timings.
export SGLANG_HICACHE_PREPIN_ASYNC="${SGLANG_HICACHE_PREPIN_ASYNC:-1}"
export SGLANG_PLE_HOST_ALLOC_ASYNC="${SGLANG_PLE_HOST_ALLOC_ASYNC:-1}"
export SGLANG_PLE_COPY_THREADS="${SGLANG_PLE_COPY_THREADS:-4}"
export SGLANG_MTP_EMBED_TABLE_BATCH="${SGLANG_MTP_EMBED_TABLE_BATCH:-1}"
export SGLANG_FAST_FRONT="${SGLANG_FAST_FRONT:-1}"
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="${SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION:-0}"
export SGLANG_WARMUP_GDN_PREFILL="${SGLANG_WARMUP_GDN_PREFILL:-1}"
export SGLANG_FRONT_TIMING="${SGLANG_FRONT_TIMING:-1}"
# Read the PLE tables in the server process before the scheduler starts, in 64 MB populate and 256 MB register chunks
# (36.32 -> 34.78 s; one piece as before: SGLANG_PLE_EARLY_REGISTER_CHUNK_MB=0 SGLANG_PLE_EARLY_POPULATE_CHUNK_MB=1024).
export SGLANG_PLE_EARLY_READ="${SGLANG_PLE_EARLY_READ:-1}"
export SGLANG_PLE_EARLY_THREADS="${SGLANG_PLE_EARLY_THREADS:-6}"
export SGLANG_PLE_EARLY_CHUNK_MB="${SGLANG_PLE_EARLY_CHUNK_MB:-8}"
export SGLANG_PLE_EARLY_NICE="${SGLANG_PLE_EARLY_NICE:-0}"
export SGLANG_PLE_EARLY_MMAP="${SGLANG_PLE_EARLY_MMAP:-1}"
export SGLANG_PLE_EARLY_PIN_LATE="${SGLANG_PLE_EARLY_PIN_LATE:-1}"
export SGLANG_PLE_EARLY_POPULATE_THREADS="${SGLANG_PLE_EARLY_POPULATE_THREADS:-8}"
export SGLANG_MTP_EXPERT_CACHE="${SGLANG_MTP_EXPERT_CACHE:-1}"
export SGLANG_MTP_EXPERT_CACHE_DIR="${SGLANG_MTP_EXPERT_CACHE_DIR:-$CACHE_BASE/mtp_experts}"
export SGLANG_MTP_EMBED_TABLE_CACHE="${SGLANG_MTP_EMBED_TABLE_CACHE:-1}"
export SGLANG_MTP_EMBED_TABLE_CACHE_DIR="${SGLANG_MTP_EMBED_TABLE_CACHE_DIR:-$CACHE_BASE/mtp_embed}"
export SGLANG_MOE_BULK_PAGE_CACHE="${SGLANG_MOE_BULK_PAGE_CACHE:-1}"
export SGLANG_WEIGHT_DIRECT_PAGE_CACHE="${SGLANG_WEIGHT_DIRECT_PAGE_CACHE:-1}"
export SGLANG_DENSE_CACHE_PAGE_CACHE="${SGLANG_DENSE_CACHE_PAGE_CACHE:-1}"
export SGLANG_PLE_EARLY_POPULATE_CHUNK_MB="${SGLANG_PLE_EARLY_POPULATE_CHUNK_MB:-64}"
export SGLANG_PLE_EARLY_REGISTER_CHUNK_MB="${SGLANG_PLE_EARLY_REGISTER_CHUNK_MB:-256}"
# Register the pinned HiCache pool with CUDA in 256 MB pieces cut at KV-page edges (425,984 B) while the graphs are
# captured (graphs -> event loop 1.1 s shorter).
export SGLANG_HICACHE_PREPIN_REGISTER_EARLY="${SGLANG_HICACHE_PREPIN_REGISTER_EARLY:-1}"
export SGLANG_HICACHE_PREPIN_REGISTER_PIECE_MB="${SGLANG_HICACHE_PREPIN_REGISTER_PIECE_MB:-256}"
export SGLANG_HICACHE_PREPIN_REGISTER_UNIT="${SGLANG_HICACHE_PREPIN_REGISTER_UNIT:-425984}"
# Swizzle the NVFP4 scales on the GPU instead of the CPU (post-load 11.9 -> 0.08 s).
export SGLANG_SWIZZLE_ON_DEVICE="${SGLANG_SWIZZLE_ON_DEVICE:-1}"
# H4 draft-loop trims 1-4 (h4-trims patches 01-05 are now in the tree; h4-trims/README.md says what each does): output-identical, about
# -0.6% per step at 1 stream. Any of them =0 turns that trim off. TRIM5 stays off by default.
export HBMTP_PB_TRIM1=${HBMTP_PB_TRIM1:-1}
export HBMTP_PB_TRIM2=${HBMTP_PB_TRIM2:-1}
export HBMTP_PB_TRIM3=${HBMTP_PB_TRIM3:-1}
export HBMTP_PB_TRIM4=${HBMTP_PB_TRIM4:-1}
export PYTHONPATH="$REPO/flashinfer-vt:$REPO/python"
export FLASHINFER_WORKSPACE_BASE
case "${PLE_SIDE:-1}:${STACK_D:-1}" in
  [01]:[01]) ;;
  *) echo "[serve-fast] PLE_SIDE and STACK_D must be 0 or 1" >&2; exit 2 ;;
esac
case "${VT_GRAMMAR:-1}" in
  [01]) ;;
  *) echo "[serve-fast] VT_GRAMMAR must be 0 or 1" >&2; exit 2 ;;
esac
export SGLANG_RND_VT_GRAMMAR="${VT_GRAMMAR:-1}"
export SGLANG_RND_PLE_SIDE="${PLE_SIDE:-1}" SGLANG_RND_PLE_SIDE_PARTS=ab
unset SGLANG_RND_PLE_TEST SGLANG_RND_VT_TAU SGLANG_RND_DL_TAU_BY_S
export SGLANG_RND_DL_TAU=0 SGLANG_RND_DL_STEPUP=0 SGLANG_RND_DL_HOSTW=0 SGLANG_RND_DL_STEPUP31=0
if [ "$PROFILE" = wa ] && [ "${STACK_D:-1}" = 1 ] && [ "${E_DRAFT:-1}" = 1 ]; then
  export SGLANG_RND_DL_TAU="${DL_TAU:-0}"
  if [ -n "${DL_TAU_BY_S-$EDITION_DL_TAU_BY_S}" ]; then
    export SGLANG_RND_DL_TAU_BY_S="${DL_TAU_BY_S-$EDITION_DL_TAU_BY_S}"
  fi
  export SGLANG_RND_DL_STEPUP="${STEPUP:-$EDITION_DL_STEPUP}"
  if [ -n "${VT_TAU-$EDITION_VT_TAU}" ]; then
    export SGLANG_RND_VT_TAU="${VT_TAU-$EDITION_VT_TAU}"
  fi
  export PYTHONPATH="$REPO/flashinfer-vt:$REPO/python"
  export FLASHINFER_WORKSPACE_BASE
else
  unset SGLANG_RND_VT_TAU SGLANG_RND_DL_TAU_BY_S
  export SGLANG_RND_DL_TAU=0 SGLANG_RND_DL_STEPUP=0
fi
case "$OEA:${OEA_STATS:-0}" in
  [01]:[01]) ;;
  *) echo "[serve-fast] OEA and OEA_STATS must be 0 or 1" >&2; exit 2 ;;
esac
# OUTPUT-CHANGING: hyperpro / hyperloop wa at CONC 4 or 8 starts with OEA_K0=1 (CONC 4 A/B: c2 x1.17, c4 x1.16, gsm8k 118 vs 114 of
# 128). Other forms keep 6. Off: OEA_K0=6.
if [ "$PROFILE" = wa ] && { [ "$CONC" = 4 ] || [ "$CONC" = 8 ]; } && { [ "$FLASH_NEXT_EDITION" = hyper ] || [ "$FLASH_NEXT_EDITION" = hyperpro ] || [ "$FLASH_NEXT_EDITION" = hyperloop ]; } && [ -z "${OEA_K0+x}" ]; then OEA_K0=1; fi
case "${OEA_K0:-6}" in [1-9]) ;; *) echo "[serve-fast] OEA_K0 must be 1..9" >&2; exit 2 ;; esac
case "${OEA_MIN_ROWS:-16}" in
  [2-9]|1[0-6]) ;;
  *) echo "[serve-fast] OEA_MIN_ROWS must be 2..16" >&2; exit 2 ;;
esac
unset SGLANG_OEA_WIDTH SGLANG_OEA_MAX_BS SGLANG_OEA_STATS SGLANG_OEA_MODE SGLANG_OEA_MIN_ROWS
# Mathematically lossless Hybrid PLD + MTP-1 with dynamic W=32 burst (Schur-doubling WY GDN).
# Kill-switches: SGLANG_HYBRID_PLD=0, SGLANG_HYBRID_PLD_W32=0, SGLANG_GDN_WY_RECOVER_T32=0.
if [ "$ORIG_PROFILE" = wa ]; then
  export SGLANG_HYBRID_PLD="${SGLANG_HYBRID_PLD:-1}"
  if [ "$SGLANG_HYBRID_PLD" = 1 ]; then
    export SGLANG_HYBRID_PLD_W32="${SGLANG_HYBRID_PLD_W32:-1}"
    if [ "$SGLANG_HYBRID_PLD_W32" = 1 ]; then
      export SGLANG_HYBRID_PLD_FORCE_W="${SGLANG_HYBRID_PLD_FORCE_W:-31}"
    else
      export SGLANG_HYBRID_PLD_FORCE_W="${SGLANG_HYBRID_PLD_FORCE_W:-15}"
    fi
    # Lossless PLD v2 ThinkTmpl (TMPL_W32=0; hyper/hyperpro/hyperloop default ON, normal/super OFF).
    export SGLANG_HYBRID_PLD_V2="${SGLANG_HYBRID_PLD_V2:-$EDITION_HYBRID_PLD_V2}"
    export SGLANG_HYBRID_PLD_V2_TMPL="${SGLANG_HYBRID_PLD_V2_TMPL:-1}"
    export SGLANG_HYBRID_PLD_V2_TMPL_W32="${SGLANG_HYBRID_PLD_V2_TMPL_W32:-0}"
  else
    export SGLANG_HYBRID_PLD_W32=0
    export SGLANG_HYBRID_PLD_V2=0
  fi
fi
# Opt-in same-budget Dynamic Hybrid Tree (TreeWY + LumoTree PLE/QSA + Graft, W in {4, 8}, lossless; default OFF).
export SGLANG_GDN_TREE_WY="${SGLANG_GDN_TREE_WY:-$EDITION_GDN_TREE_WY}"
export SGLANG_LUMOTREE_PLE="${SGLANG_LUMOTREE_PLE:-$EDITION_LUMOTREE_PLE}"
export SGLANG_GRAFT_HYBRID_TREE="${SGLANG_GRAFT_HYBRID_TREE:-$EDITION_GRAFT_HYBRID_TREE}"
export SGLANG_DYNAMIC_TREE_W="${SGLANG_DYNAMIC_TREE_W:-4,8}"
export SGLANG_TREE_BRANCH_P_HI="${SGLANG_TREE_BRANCH_P_HI:-0.58}"
export SGLANG_GRAFT_PRUNE_TAU="${SGLANG_GRAFT_PRUNE_TAU:-0.06}"
# Opt-in FIFO-optimized 32K draft vocab & post-hoc Draft Calibration (default OFF).
export SGLANG_DRAFT_FIFO_OPT_VOCAB="${SGLANG_DRAFT_FIFO_OPT_VOCAB:-$EDITION_DRAFT_FIFO_OPT_VOCAB}"
export SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH="${SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH:-}"
if [ "$SGLANG_DRAFT_FIFO_OPT_VOCAB" = 1 ]; then
  if [ -z "$SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH" ] || [ ! -f "$SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH" ]; then
    echo "[serve-fast] SGLANG_DRAFT_FIFO_OPT_VOCAB=1 requires an existing SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH" >&2
    exit 2
  fi
  TOKEN_MAP="$SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH"
fi
export SGLANG_DRAFT_TEMP_CAL="${SGLANG_DRAFT_TEMP_CAL:-$EDITION_DRAFT_TEMP_CAL}"
if [ "$FLASH_NEXT_EDITION" = hyperloop ]; then
  # v6 hyperloop default: calibrated 4096-token all-scope DRY with </think> ring reset
  # (catches long-period prose loops while protecting post-</think> code/math answers;
  # override with SGLANG_THINK_GUARD=0 to disable).
  export SGLANG_THINK_GUARD="${SGLANG_THINK_GUARD:-1}"
  export SGLANG_THINK_GUARD_DRY="${SGLANG_THINK_GUARD_DRY:-1}"
  export SGLANG_THINK_GUARD_DRY_SCOPE="${SGLANG_THINK_GUARD_DRY_SCOPE:-all}"
  export SGLANG_THINK_GUARD_DRY_WINDOW="${SGLANG_THINK_GUARD_DRY_WINDOW:-4096}"
  export SGLANG_THINK_GUARD_DRY_ALLOW="${SGLANG_THINK_GUARD_DRY_ALLOW:-12}"
  export SGLANG_THINK_GUARD_DRY_MIN_OCC="${SGLANG_THINK_GUARD_DRY_MIN_OCC:-2}"
  export SGLANG_THINK_GUARD_DRY_LONG_BYPASS="${SGLANG_THINK_GUARD_DRY_LONG_BYPASS:-24}"
  export SGLANG_THINK_GUARD_DRY_SEED_PROMPT="${SGLANG_THINK_GUARD_DRY_SEED_PROMPT:-0}"
  export SGLANG_THINK_GUARD_DRY_RESET_ON_THINK_END="${SGLANG_THINK_GUARD_DRY_RESET_ON_THINK_END:-1}"
  export SGLANG_THINK_GUARD_DRY_BREAK_NL="${SGLANG_THINK_GUARD_DRY_BREAK_NL:-0}"
  export SGLANG_THINK_GUARD_DRAFT_MASK="${SGLANG_THINK_GUARD_DRAFT_MASK:-0}"
else
  # Opt-in inference-time thinking compression & DRY-Spec loop guard (default OFF for strict bit-identity).
  export SGLANG_THINK_GUARD="${SGLANG_THINK_GUARD:-0}"
fi
if [ "$OEA" = 1 ] && [ "$PROFILE" != ngram ]; then
  export PYTHONPATH="$REPO/flashinfer-vtoea:$REPO/python"
  export FLASHINFER_WORKSPACE_BASE
  export SGLANG_LOEA_PRESET="${SGLANG_LOEA_PRESET-$EDITION_LOEA_PRESET}"
  if [ -n "$SGLANG_LOEA_PRESET" ]; then
    # In-prologue Q14 batch-consensus L-OEA (explicit SGLANG_LOEA_PRESET="" restores legacy static OEA_K0).
    export SGLANG_LOEA_CONFIG="${SGLANG_LOEA_CONFIG:-$REPO/policies/dynk_schedules.json}"
    if [ "${SGLANG_HYBRID_PLD_W32:-0}" = 1 ]; then
      export SGLANG_LOEA_WIDTHS="${SGLANG_LOEA_WIDTHS:-8,16,32}"
    else
      export SGLANG_LOEA_WIDTHS="${SGLANG_LOEA_WIDTHS:-8,16}"
    fi
    if [ "$CONC" != 1 ]; then
      _loea_default_bs=$((CONC <= 8 ? CONC : 8))
      export SGLANG_LOEA_MAX_BS="${SGLANG_LOEA_MAX_BS:-$_loea_default_bs}"
      if [ "$_LOOP_ACTIVE" = 1 ]; then
        export SGLANG_LOEA_BATCH_PRESET="${SGLANG_LOEA_BATCH_PRESET-$SGLANG_LOEA_PRESET}"
        export SGLANG_LOEA_BATCH_MIN_BS="${SGLANG_LOEA_BATCH_MIN_BS:-2}"
        export SGLANG_LOEA_BATCH_MAX_ROWS="${SGLANG_LOEA_BATCH_MAX_ROWS:-64}"
        export SGLANG_LOEA_BATCH_K0_OUTER="${SGLANG_LOEA_BATCH_K0_OUTER-}"
        export SGLANG_LOEA_BATCH_K0_ATTN="${SGLANG_LOEA_BATCH_K0_ATTN-}"
        export SGLANG_LOEA_BATCH_K0_INNER="${SGLANG_LOEA_BATCH_K0_INNER-}"
        export SGLANG_LOEA_BATCH_THETA="${SGLANG_LOEA_BATCH_THETA-}"
        export SGLANG_LOEA_BATCH_MIN_CNT="${SGLANG_LOEA_BATCH_MIN_CNT-}"
        export SGLANG_LOEA_HI_MIN_ROWS="${SGLANG_LOEA_HI_MIN_ROWS:-0}"
      else
        export SGLANG_LOEA_BATCH_PRESET="${SGLANG_LOEA_BATCH_PRESET-L4_guard_k6_k3_cons}"
        export SGLANG_LOEA_BATCH_MIN_BS="${SGLANG_LOEA_BATCH_MIN_BS:-3}"
        export SGLANG_LOEA_BATCH_MAX_ROWS="${SGLANG_LOEA_BATCH_MAX_ROWS:-64}"
        export SGLANG_LOEA_BATCH_K0_OUTER="${SGLANG_LOEA_BATCH_K0_OUTER-5}"
        export SGLANG_LOEA_BATCH_K0_ATTN="${SGLANG_LOEA_BATCH_K0_ATTN-4}"
        export SGLANG_LOEA_BATCH_K0_INNER="${SGLANG_LOEA_BATCH_K0_INNER-2}"
        export SGLANG_LOEA_BATCH_THETA="${SGLANG_LOEA_BATCH_THETA-0.24}"
        export SGLANG_LOEA_BATCH_MIN_CNT="${SGLANG_LOEA_BATCH_MIN_CNT-3}"
        export SGLANG_LOEA_HI_MIN_ROWS="${SGLANG_LOEA_HI_MIN_ROWS:-17}"
        export SGLANG_LOEA_HI_K0_OUTER="${SGLANG_LOEA_HI_K0_OUTER-5}"
        export SGLANG_LOEA_HI_K0_ATTN="${SGLANG_LOEA_HI_K0_ATTN-3}"
        export SGLANG_LOEA_HI_K0_INNER="${SGLANG_LOEA_HI_K0_INNER-2}"
        export SGLANG_LOEA_HI_THETA="${SGLANG_LOEA_HI_THETA-0.35}"
        export SGLANG_LOEA_HI_MIN_CNT="${SGLANG_LOEA_HI_MIN_CNT-5}"
      fi
    else
      export SGLANG_LOEA_MAX_BS="${SGLANG_LOEA_MAX_BS:-1}"
    fi
    export SGLANG_OEA_K0=0
    export FLASHINFER_MOE_PRUNE_SINGLETON_TAU="${FLASHINFER_MOE_PRUNE_SINGLETON_TAU:-$SGLANG_MOE_PRUNE_SINGLETON_TAU}"
    export FLASHINFER_MOE_PRUNE_MIN_RANK="${FLASHINFER_MOE_PRUNE_MIN_RANK:-1}"
    export FLASHINFER_MOE_PRUNE_MIN_ROWS="${FLASHINFER_MOE_PRUNE_MIN_ROWS:-2}"
    export FLASHINFER_MOE_PRUNE_MAX_ROWS="${FLASHINFER_MOE_PRUNE_MAX_ROWS:-64}"
  else
    export SGLANG_OEA_K0="${OEA_K0:-6}" SGLANG_OEA_MODE=oea SGLANG_OEA_MIN_ROWS="${OEA_MIN_ROWS:-16}"
    export SGLANG_OEA_STATS="${OEA_STATS:-0}"
    export SGLANG_OEA_CTL_FILE="${SGLANG_OEA_CTL_FILE-${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/oea/flash-next.ctl}"
  fi
else
  export SGLANG_OEA_K0=0
  if [ "${SGLANG_EXPERT_TIER_LOEA:-0}" != 1 ]; then
    unset SGLANG_LOEA_PRESET SGLANG_LOEA_BATCH_PRESET SGLANG_LOEA_CONFIG SGLANG_LOEA_WIDTHS SGLANG_LOEA_MAX_BS
  fi
  if [ "$PROFILE" = wa ] && { [ "$FLASH_NEXT_EDITION" = hyper ] || [ "$FLASH_NEXT_EDITION" = hyperpro ]; }; then
    # Separate OEA=0 VT stack caches (e.g. HB_STABLE_TOOLCALL=1) from OEA=1 VT+OEA under $CACHE_BASE.
    [ -z "$_CALLER_SGLANG_CACHE_DIR" ] && export SGLANG_CACHE_DIR="$CACHE_BASE/sglang-vt"
    [ -z "$_CALLER_FI_WORKSPACE" ] && export FLASHINFER_WORKSPACE_BASE="$CACHE_BASE/workspace-vt"
  fi
fi
export SGLANG_ROUTER_FAST_TOPK=${SGLANG_ROUTER_FAST_TOPK:-1} SGLANG_OPT_SPEC_SPARSE_VERIFY=${SGLANG_OPT_SPEC_SPARSE_VERIFY:-1}
export SGLANG_OPT_SPEC_SPARSE_TOPK=${SGLANG_OPT_SPEC_SPARSE_TOPK:-1} SGLANG_OPT_GDN_FRONT_OVERLAP=${SGLANG_OPT_GDN_FRONT_OVERLAP:-1}
export SGLANG_OPT_DRAFT_MOE_GEMV=${SGLANG_OPT_DRAFT_MOE_GEMV:-1}
export SGLANG_SPEC_MIN_P=${SGLANG_SPEC_MIN_P:-1}
export SGLANG_ENABLE_QSA_SHARED_TAIL_PREFIX=${SGLANG_ENABLE_QSA_SHARED_TAIL_PREFIX:-1} SGLANG_OPT_TRITON_DECODE_ATTN=${SGLANG_OPT_TRITON_DECODE_ATTN:-1}
export SGLANG_OPT_SPEC_SPARSE_RS=${SGLANG_OPT_SPEC_SPARSE_RS:-1} SGLANG_RS_DRAFT_TOPK=${SGLANG_RS_DRAFT_TOPK:-16}
export SGLANG_RS_DRAFT_TEMP_SCALE=${SGLANG_RS_DRAFT_TEMP_SCALE:-0.7} SGLANG_RS_DRAFT_ONEHOT_ABOVE=${SGLANG_RS_DRAFT_ONEHOT_ABOVE:-0.9}
export SGLANG_RS_GREEDY_FAST=${SGLANG_RS_GREEDY_FAST:-1} SGLANG_RS_BLOCK_VERIFY=${SGLANG_RS_BLOCK_VERIFY:-1}
if [ "${PROFILE:-}" != ngram ]; then
  export SGLANG_OPT_RS_EXTEND_TAIL=${SGLANG_OPT_RS_EXTEND_TAIL:-1} SGLANG_OPT_RS_EXTEND_FUSED_CONF=${SGLANG_OPT_RS_EXTEND_FUSED_CONF:-1}
  export SGLANG_OPT_QSA_DRAFT_META_BATCH=${SGLANG_OPT_QSA_DRAFT_META_BATCH:-1} SGLANG_OPT_DRAFT_TAIL=${SGLANG_OPT_DRAFT_TAIL:-1}
  export SGLANG_OPT_COMMIT_GLUE_FUSED=${SGLANG_OPT_COMMIT_GLUE_FUSED:-1} SGLANG_OPT_DRAFT_EXTEND_LENS=${SGLANG_OPT_DRAFT_EXTEND_LENS:-1}
fi
# Bundle 2 (2026-11-08; hyper pro since 2026-11-09): with wa, STACK_D=1, E_DRAFT=1 and sparse RS
# on, HB_BUNDLE2=1 (default) supplies H35a (fused draft-step confidence) and H38 (MTP FC GEMV)
# as :- defaults, with OEA=0 and with OEA=1 (hyper pro), so a value set by the caller is kept.
# HB_BUNDLE2=0 supplies nothing and leaves the caller's environment unchanged. H40 (hyperburst
# patches/flashinfer/2026-11-08) is a FlashInfer build-time patch and is not switched here; the
# hyper pro MoE uses its own vtoea prologue.
case "${HB_BUNDLE2:-1}" in
  0) ;;
  1)
    if [ "$PROFILE" = wa ] && [ "${STACK_D:-1}" = 1 ] && [ "${E_DRAFT:-1}" = 1 ] && [ "$OEA" = 0 ] &&
       [ "$SGLANG_OPT_SPEC_SPARSE_RS" = 1 ]; then
      export SGLANG_OPT_DRAFT_STEP_FUSED_CONF=${SGLANG_OPT_DRAFT_STEP_FUSED_CONF:-1} SGLANG_MTP_FC_GEMV=${SGLANG_MTP_FC_GEMV:-1}
    elif [ "$PROFILE" = wa ] && [ "${STACK_D:-1}" = 1 ] && [ "${E_DRAFT:-1}" = 1 ] && [ "$OEA" = 1 ] &&
         [ "$SGLANG_OPT_SPEC_SPARSE_RS" = 1 ]; then
      export SGLANG_OPT_DRAFT_STEP_FUSED_CONF=${SGLANG_OPT_DRAFT_STEP_FUSED_CONF:-1} SGLANG_MTP_FC_GEMV=${SGLANG_MTP_FC_GEMV:-1}
    fi ;;
  *) echo "[serve-fast] HB_BUNDLE2 must be 0 or 1" >&2; exit 2 ;;
esac
export TARGET_MODEL


[ "$PROFILE" = wa ] && [ "${CONTEXT_LENGTH:-0}" -gt 262144 ] && WA_MEM_FRACTION="${WA_LONG_MEM_FRACTION:-0.96}"
# Reserve is GiB; use the last effective fraction, just as the measured launcher did.
# No hardware probing or ML imports are needed to resolve a launch.
WA_EFFECTIVE_MEM_FRACTION="$("$PYTHON" -I -B -c '
import math, os, sys
try:
    base, reserve, total = (float(os.environ[k]) for k in
                            ("WA_MEM_FRACTION", "DISPLAY_RESERVE_GB", "GPU_MEMORY_GB"))
    if not all(map(math.isfinite, (base, reserve, total))) or not (0 < base <= 1 and reserve >= 0 and total > 0):
        raise ValueError()
    fraction = base - reserve / total
    if fraction <= 0.10:
        raise ValueError()
except (ValueError, OverflowError):
    sys.exit("[serve-fast] invalid WA_MEM_FRACTION / DISPLAY_RESERVE_GB / GPU_MEMORY_GB (remaining fraction must exceed 0.10)")
print(format(fraction, ".12g"))
')"
if [ "$PRINT_ONLY" = 0 ]; then
  for directory in "$HF_HOME" "$HF_HUB_CACHE" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" \
      "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$SGLANG_JIT_CACHE_DIR" "$SGLANG_NVFP4_CACHE_DIR" \
      "$SGLANG_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" \
      "$TORCH_HOME" "$NUMBA_CACHE_DIR" "$TRITON_HOME" "$TMPDIR" "$TMP" "$TEMP" \
      "$XDG_RUNTIME_DIR" "$FLASHINFER_WORKSPACE_BASE" \
      ${SGLANG_DENSE_NVFP4_CACHE_DIR:+"$SGLANG_DENSE_NVFP4_CACHE_DIR"} \
      ${SGLANG_LMHEAD_H22_CACHE_DIR:+"$SGLANG_LMHEAD_H22_CACHE_DIR"} \
      ${SGLANG_MOE_BULK_PLAN_CACHE_DIR:+"$SGLANG_MOE_BULK_PLAN_CACHE_DIR"} \
      ${SGLANG_MTP_EXPERT_CACHE_DIR:+"$SGLANG_MTP_EXPERT_CACHE_DIR"} \
      ${SGLANG_MTP_EMBED_TABLE_CACHE_DIR:+"$SGLANG_MTP_EMBED_TABLE_CACHE_DIR"}; do mkdir -p "$directory"; done
fi
if [ "$PRINT_ONLY" = 0 ] && [ "$SGLANG_OEA_K0" != 0 ] && [ -n "$SGLANG_OEA_CTL_FILE" ]; then
  mkdir -p "$(dirname "$SGLANG_OEA_CTL_FILE")"; : > "$SGLANG_OEA_CTL_FILE"
  [ -f "$SGLANG_OEA_CTL_FILE.status.jsonl" ] && mv -f "$SGLANG_OEA_CTL_FILE.status.jsonl" "$SGLANG_OEA_CTL_FILE.status.jsonl.prev"
  printf '{"launch": true, "pid": %d, "t": %d, "cfg": {"mode": "oea", "k0": %d, "min_rows": %d}}\n' \
    "$$" "$(date +%s)" "$SGLANG_OEA_K0" "$SGLANG_OEA_MIN_ROWS" > "$SGLANG_OEA_CTL_FILE.status.jsonl"
fi
COMMON=()
[ "$TOKEN_MAP" != none ] && COMMON+=(--speculative-token-map "$TOKEN_MAP")
COMMON+=(--qwen4-exp-dense-fp8 shared_expert,attn,linear_attn,lm_head,mtp_dense
        --speculative-draft-model-quantization modelopt_fp4 --enable-metrics)
if [ "$PROFILE" = wa ] && [ "$CONC" != 1 ]; then
  COMMON+=(--max-running-requests "$CONC" --cuda-graph-bs-decode "${WA_GRAPH_BS[@]}"
           --chunked-prefill-size "$WA_CHUNK")
  if [ "$FLASH_NEXT_EDITION" = normal ]; then
    if [[ ! "$WA_PD_INTERVAL" =~ ^0+$ ]]; then
      COMMON+=(--prefill-decode-interval "$WA_PD_INTERVAL")
    fi
  fi
  if [[ ! "$WA_HICACHE_GB" =~ ^0+$ ]]; then
    COMMON+=(--enable-hierarchical-cache --hicache-size "$WA_HICACHE_GB"
             --hicache-host-memory-mode cache --hicache-write-policy write_through
             --hicache-io-backend kernel --hicache-mem-layout page_first)
    # Pin the HiCache host pool once, before the weights load (P9). SGLANG_HICACHE_PREPIN_BYTES=0 keeps the previous path.
    # Both editions (hyper pro used to pin the same pool later: cold ready 61 s vs 51 s).
    export SGLANG_HICACHE_PREPIN_BYTES="${SGLANG_HICACHE_PREPIN_BYTES-$((10#$WA_HICACHE_GB * 1000000000 + 200000000))}"
  fi
fi
if [ "$PROFILE" = ngram ]; then export SGLANG_OPT_SPEC_SPARSE_RS=0
elif [ "$SGLANG_OPT_SPEC_SPARSE_RS" = 1 ]; then COMMON+=(--speculative-use-rejection-sampling); fi
case "$PROFILE" in
  w4)    MEM_FRACTION="${MEM_FRACTION:-${W4_MEM_FRACTION:-0.935}}" exec "$REPO/serve-local.sh" "${COMMON[@]}" "$@" ;;
  w8)    MAMBA_SLOTS="${MAMBA_SLOTS:-10}" exec "$REPO/serve-local.sh" "${COMMON[@]}" --speculative-num-steps 7 --speculative-num-draft-tokens 8 "$@" ;;
  w16)   MAMBA_SLOTS="${MAMBA_SLOTS:-10}" SGLANG_SHARED_GATEUP_FUSED="${W16_GATEUP:-0}" SGLANG_ROUTER_GEMV="${W16_ROUTER:-1}" exec "$REPO/serve-local.sh" "${COMMON[@]}" --speculative-num-steps 15 --speculative-num-draft-tokens 16 --mem-fraction-static "${W16_MEM_FRACTION:-0.93}" "$@" ;;
  wa)
    if [ "${SGLANG_HYBRID_PLD_W32:-0}" = 1 ]; then
      export SGLANG_FP8_W8A16_GEMV_MAX_M="${SGLANG_FP8_W8A16_GEMV_MAX_M:-32}"
      export SGLANG_NVFP4_GEMV_MAX_M="${SGLANG_NVFP4_GEMV_MAX_M:-32}"
    fi
    SGLANG_ADAPTIVE_STEP_A="${SGLANG_ADAPTIVE_STEP_A:-$EDITION_ADAPTIVE_STEP_A}" SGLANG_ADAPTIVE_STEP_B="${SGLANG_ADAPTIVE_STEP_B:-$EDITION_ADAPTIVE_STEP_B}" SGLANG_ADAPTIVE_TARGET_AUTOTUNE="${SGLANG_ADAPTIVE_TARGET_AUTOTUNE:-1}" SGLANG_ADAPTIVE_POLICY="${SGLANG_ADAPTIVE_POLICY:-confidence}" MAMBA_SLOTS="${MAMBA_SLOTS:-$WA_SLOTS}" SGLANG_SHARED_GATEUP_FUSED="${W16_GATEUP:-${_CALLER_SHARED_GATEUP_FUSED:-0}}" SGLANG_ROUTER_GEMV="${W16_ROUTER:-${_CALLER_ROUTER_GEMV:-1}}" exec "$REPO/serve-local.sh" "${COMMON[@]}" --speculative-num-steps 15 --speculative-num-draft-tokens 16 --mem-fraction-static "$WA_EFFECTIVE_MEM_FRACTION" --speculative-adaptive --speculative-adaptive-config "${ADAPTIVE_CONFIG:-$WA_DEFAULT_CONFIG}" "$@" ;;
  ngram) MAMBA_SLOTS="${MAMBA_SLOTS:-10}" exec "$REPO/serve-local.sh" "${COMMON[@]}" --speculative-algorithm NGRAM_CHAIN --speculative-num-steps 15 --speculative-num-draft-tokens 16 "$@" ;;
  *) echo "usage: $0 {w4|w8|w16|wa|minigun|minigun32|ngram} [extra sglang args]" >&2; exit 2 ;;
esac
