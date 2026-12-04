# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

if os.getenv("SGLANG_FAST_FRONT") == "1":

    def _is_loaded_instance(obj: Any, specs: tuple[tuple[str, str], ...]) -> bool:
        for mod_name, cls_name in specs:
            mod = sys.modules.get(mod_name)
            if mod is not None:
                cls = getattr(mod, cls_name, None)
                if cls is not None and isinstance(obj, cls):
                    return True
        return False

    _QWEN3_NEXT_SPECS = (("sglang.srt.configs.qwen3_next", "Qwen3NextConfig"),)
    _BAILING_HYBRID_SPECS = (
        ("sglang.srt.configs.bailing_hybrid", "BailingHybridConfig"),
    )
    _MINICPM_HYBRID_SPECS = (("sglang.srt.configs.minicpm", "MiniCPMHybridConfig"),)
    _HYBRID_GDN_SPECS = (
        ("sglang.srt.configs.qwen3_next", "Qwen3NextConfig"),
        ("sglang.srt.configs.qwen3_5", "Qwen3_5Config"),
        ("sglang.srt.configs.qwen3_5", "Qwen3_5MoeConfig"),
        ("sglang.srt.configs.interns2preview", "InternS2PreviewConfig"),
        ("sglang.srt.configs.jet_nemotron", "JetNemotronConfig"),
        ("sglang.srt.configs.jet_vlm", "JetVLMConfig"),
    )
    _NEMOTRON_H_SPECS = (("sglang.srt.configs.nemotron_h", "NemotronHConfig"),)
    _MAMBA2_BASE_SPECS = (
        ("sglang.srt.configs.falcon_h1", "FalconH1Config"),
        ("sglang.srt.configs.nemotron_h", "NemotronHConfig"),
        ("sglang.srt.configs.lfm2", "Lfm2Config"),
        ("sglang.srt.configs.lfm2_moe", "Lfm2MoeConfig"),
        ("sglang.srt.configs.lfm2_vl", "Lfm2VlConfig"),
        ("sglang.srt.configs.zaya", "ZayaConfig"),
    )
    _INKLING_MODEL_SPECS = (("sglang.srt.configs.inkling", "InklingModelConfig"),)
    _INKLING_MM_SPECS = (("sglang.srt.configs.inkling", "InklingMMConfig"),)
    _NEMOTRON_H_VL_V2_SPECS = (
        ("sglang.srt.configs.nano_nemotron_vl", "NemotronH_Nano_VL_V2_Config"),
    )
    _GRANITE_MOE_HYBRID_SPECS = (
        ("sglang.srt.configs.granitemoehybrid", "GraniteMoeHybridConfig"),
    )
    _KIMI_LINEAR_SPECS = (("sglang.srt.configs.kimi_linear", "KimiLinearConfig"),)
else:
    from sglang.srt.configs import (
        BailingHybridConfig,
        FalconH1Config,
        GraniteMoeHybridConfig,
        InklingMMConfig,
        InklingModelConfig,
        InternS2PreviewConfig,
        JetNemotronConfig,
        JetVLMConfig,
        KimiLinearConfig,
        Lfm2Config,
        Lfm2MoeConfig,
        Lfm2VlConfig,
        MiniCPMHybridConfig,
        NemotronH_Nano_VL_V2_Config,
        NemotronHConfig,
        Qwen3_5Config,
        Qwen3_5MoeConfig,
        Qwen3NextConfig,
        ZayaConfig,
    )

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


def _get_linear_attn_registry_result(model_config: ModelConfig) -> Any:
    return model_config.linear_attn_registry_result


def qwen3_next_config(model_config: ModelConfig):
    config = model_config.hf_config
    if os.getenv("SGLANG_FAST_FRONT") == "1":
        if _is_loaded_instance(config, _QWEN3_NEXT_SPECS):
            return config
        return None
    if isinstance(config, Qwen3NextConfig):
        return config
    return None


def hybrid_lightning_config(model_config: ModelConfig):
    config = model_config.hf_config
    if os.getenv("SGLANG_FAST_FRONT") == "1":
        if _is_loaded_instance(config, _BAILING_HYBRID_SPECS):
            return config
        if (
            _is_loaded_instance(config, _MINICPM_HYBRID_SPECS)
            and config.has_lightning_layers
        ):
            return config
        return None
    if isinstance(config, BailingHybridConfig):
        return config
    if isinstance(config, MiniCPMHybridConfig) and config.has_lightning_layers:
        return config
    return None


def hybrid_gdn_config(model_config: ModelConfig):
    config = model_config.hf_config.get_text_config()
    if os.getenv("SGLANG_FAST_FRONT") == "1":
        if _is_loaded_instance(config, _HYBRID_GDN_SPECS):
            return config
        return None
    if isinstance(
        config,
        Qwen3NextConfig
        | Qwen3_5Config
        | Qwen3_5MoeConfig
        | InternS2PreviewConfig
        | JetNemotronConfig
        | JetVLMConfig,
    ):
        return config
    return None


def mamba2_config(model_config: ModelConfig):
    config = model_config.hf_config
    if os.getenv("SGLANG_FAST_FRONT") == "1":
        if (
            _is_loaded_instance(config, _NEMOTRON_H_SPECS)
            and model_config.is_draft_model
        ):
            pattern = getattr(config, "mtp_hybrid_override_pattern", None)
            if pattern is not None and "M" not in pattern:
                return None
        if _is_loaded_instance(config, _MAMBA2_BASE_SPECS):
            return config
        if _is_loaded_instance(config, _INKLING_MODEL_SPECS):
            return config if config.mamba2_cache_params is not None else None
        if _is_loaded_instance(config, _INKLING_MM_SPECS):
            text_config = config.text_config
            return text_config if text_config.mamba2_cache_params is not None else None
        if _is_loaded_instance(config, _NEMOTRON_H_VL_V2_SPECS):
            return config.llm_config
        if _is_loaded_instance(config, _GRANITE_MOE_HYBRID_SPECS):
            has_mamba = any(
                layer_type == "mamba"
                for layer_type in getattr(config, "layer_types", [])
            )
            return config if has_mamba else None
        return None
    if isinstance(config, NemotronHConfig) and model_config.is_draft_model:
        # NemotronH MTP draft models have no Mamba layers (pattern like "*E")
        # so they shouldn't use HybridLinearAttnBackend
        pattern = getattr(config, "mtp_hybrid_override_pattern", None)
        if pattern is not None and "M" not in pattern:
            return None
    if isinstance(
        config,
        FalconH1Config
        | NemotronHConfig
        | Lfm2Config
        | Lfm2MoeConfig
        | Lfm2VlConfig
        | ZayaConfig,
    ):
        return config
    if isinstance(config, InklingModelConfig):
        return config if config.mamba2_cache_params is not None else None
    if isinstance(config, InklingMMConfig):
        text_config = config.text_config
        return text_config if text_config.mamba2_cache_params is not None else None
    if isinstance(config, NemotronH_Nano_VL_V2_Config):
        return config.llm_config

    if isinstance(config, GraniteMoeHybridConfig):
        has_mamba = any(
            layer_type == "mamba" for layer_type in getattr(config, "layer_types", [])
        )
        if not has_mamba:
            return None
        else:
            return config

    return None


def kimi_linear_config(model_config: ModelConfig):
    config = model_config.hf_config
    if os.getenv("SGLANG_FAST_FRONT") == "1":
        if _is_loaded_instance(config, _KIMI_LINEAR_SPECS):
            return config
        text_config = getattr(config, "text_config", None)
        if text_config is not None and _is_loaded_instance(
            text_config, _KIMI_LINEAR_SPECS
        ):
            return text_config
        return None
    if isinstance(config, KimiLinearConfig):
        return config
    text_config = getattr(config, "text_config", None)
    if isinstance(text_config, KimiLinearConfig):
        return text_config
    return None


def linear_attn_model_spec(model_config: ModelConfig):
    result = _get_linear_attn_registry_result(model_config)
    return result[0] if result else None


def mambaish_config(model_config: ModelConfig):
    existing = (
        mamba2_config(model_config)
        or hybrid_gdn_config(model_config)
        or kimi_linear_config(model_config)
        or hybrid_lightning_config(model_config)
    )
    if existing:
        return existing
    result = _get_linear_attn_registry_result(model_config)
    return result[1] if result else None
