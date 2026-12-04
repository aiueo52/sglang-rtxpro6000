# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://raw.githubusercontent.com/vllm-project/vllm/v0.5.5/vllm/model_executor/layers/quantization/__init__.py
from __future__ import annotations

import builtins
import importlib
import inspect
import os
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Dict, Optional, Type

import torch


# Define empty classes as placeholders when vllm is not available
class DummyConfig:
    def override_quantization_method(self, *args, **kwargs):
        return None


CompressedTensorsConfig = DummyConfig

_FAST_FRONT = os.getenv("SGLANG_FAST_FRONT") == "1"

if _FAST_FRONT:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.platforms import current_platform
    from sglang.srt.utils import (
        cpu_has_amx_support,
        is_cpu,
        is_cuda,
        is_gfx95_supported,
        is_mps,
        is_npu,
        is_xpu,
    )

    _is_gfx95_supported = is_gfx95_supported()

    if TYPE_CHECKING:
        from sglang.srt.layers.moe.topk import TopKOutput

    _SYMBOL_SPECS: Dict[str, tuple[str, str]] = {
        "AutoRoundConfig": ("sglang.srt.layers.quantization.auto_round", "AutoRoundConfig"),
        "AWQConfig": ("sglang.srt.layers.quantization.awq", "AWQConfig"),
        "AWQCPUConfig": ("sglang.srt.layers.quantization.awq", "AWQCPUConfig"),
        "AWQMarlinConfig": ("sglang.srt.layers.quantization.awq", "AWQMarlinConfig"),
        "AWQXPUConfig": ("sglang.srt.layers.quantization.awq", "AWQXPUConfig"),
        "BitsAndBytesConfig": ("sglang.srt.layers.quantization.bitsandbytes", "BitsAndBytesConfig"),
        "BlockInt8Config": ("sglang.srt.layers.quantization.blockwise_int8", "BlockInt8Config"),
        "CompressedTensorsConfig": (
            "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors",
            "CompressedTensorsConfig",
        ),
        "Fp8Config": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
        "GGUFConfig": ("sglang.srt.layers.quantization.gguf", "GGUFConfig"),
        "CPUGPTQConfig": ("sglang.srt.layers.quantization.gptq", "CPUGPTQConfig"),
        "GPTQAscendConfig": ("sglang.srt.layers.quantization.gptq", "GPTQAscendConfig"),
        "GPTQConfig": ("sglang.srt.layers.quantization.gptq", "GPTQConfig"),
        "GPTQMarlinConfig": ("sglang.srt.layers.quantization.gptq", "GPTQMarlinConfig"),
        "GPTQXPUConfig": ("sglang.srt.layers.quantization.gptq", "GPTQXPUConfig"),
        "HummingConfig": ("sglang.srt.layers.quantization.humming", "HummingConfig"),
        "MlxQuantizationConfig": ("sglang.srt.layers.quantization.mlx", "MlxQuantizationConfig"),
        "ModelOptFp4Config": ("sglang.srt.layers.quantization.modelopt_quant", "ModelOptFp4Config"),
        "ModelOptFp8Config": ("sglang.srt.layers.quantization.modelopt_quant", "ModelOptFp8Config"),
        "ModelOptMixedPrecisionConfig": (
            "sglang.srt.layers.quantization.modelopt_quant",
            "ModelOptMixedPrecisionConfig",
        ),
        "ModelSlimConfig": ("sglang.srt.layers.quantization.modelslim.modelslim", "ModelSlimConfig"),
        "MoeWNA16Config": ("sglang.srt.layers.quantization.moe_wna16", "MoeWNA16Config"),
        "Mxfp4Config": ("sglang.srt.layers.quantization.mxfp4", "Mxfp4Config"),
        "Mxfp4W4A8Config": ("sglang.srt.layers.quantization.npu_mxfp4", "Mxfp4W4A8Config"),
        "Mxfp4W4A4Config": ("sglang.srt.layers.quantization.npu_mxfp4_w4a4", "Mxfp4W4A4Config"),
        "NvFp4OnlineConfig": ("sglang.srt.layers.quantization.nvfp4_online", "NvFp4OnlineConfig"),
        "PetitNvFp4Config": ("sglang.srt.layers.quantization.petit", "PetitNvFp4Config"),
        "QuarkConfig": ("sglang.srt.layers.quantization.quark.quark", "QuarkConfig"),
        "QuarkInt4Fp8Config": ("sglang.srt.layers.quantization.quark_int4fp8_moe", "QuarkInt4Fp8Config"),
        "W4AFp8Config": ("sglang.srt.layers.quantization.w4afp8", "W4AFp8Config"),
        "W8A8Fp8Config": ("sglang.srt.layers.quantization.w8a8_fp8", "W8A8Fp8Config"),
        "W8A8Int8Config": ("sglang.srt.layers.quantization.w8a8_int8", "W8A8Int8Config"),
    }
    _RESOLVED_SYMBOLS: Dict[str, Type[QuantizationConfig]] = {}

    def _resolve_symbol(sym_name: str):
        cls = _RESOLVED_SYMBOLS.get(sym_name)
        if cls is None:
            mod_name, attr_name = _SYMBOL_SPECS[sym_name]
            cls = getattr(importlib.import_module(mod_name), attr_name)
            _RESOLVED_SYMBOLS[sym_name] = cls
            globals()[sym_name] = cls
        return cls

    def __getattr__(name: str):
        if name in _SYMBOL_SPECS:
            return _resolve_symbol(name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    class _LazyQuantDict(MutableMapping):
        def __init__(self, entries: Dict[str, str | Type[QuantizationConfig]]):
            self._entries = dict(entries)

        def __getitem__(self, key: str) -> Type[QuantizationConfig]:
            val = self._entries[key]
            if isinstance(val, str):
                cls = _resolve_symbol(val)
                self._entries[key] = cls
                return cls
            return val

        def __setitem__(self, key: str, value) -> None:
            self._entries[key] = value

        def __delitem__(self, key: str) -> None:
            del self._entries[key]

        def __iter__(self):
            return iter(self._entries)

        def __len__(self) -> int:
            return len(self._entries)

        def __contains__(self, key) -> bool:
            return key in self._entries

        def raw_entries(self):
            return self._entries

    # Quantization methods whose config class defines a non-trivial override_quantization_method.
    _OVERRIDE_CAPABLE_METHODS = (
        "modelopt",
        "modelopt_fp8",
        "modelopt_fp4",
        "modelopt_mixed",
        "awq",
        "awq_marlin",
        "gptq",
        "gptq_marlin",
        "moe_wna16",
        "petit_nvfp4",
        "humming",
        "mlx_q4",
        "mlx_q8",
    )

    BASE_QUANTIZATION_METHODS = _LazyQuantDict(
        {
            "fp8": "Fp8Config",
            "mxfp8": "Fp8Config",
            "blockwise_int8": "BlockInt8Config",
            "modelopt": "ModelOptFp8Config",
            "modelopt_fp8": "ModelOptFp8Config",
            "modelopt_fp4": "ModelOptFp4Config",
            "nvfp4_online": "NvFp4OnlineConfig",
            "modelopt_mixed": "ModelOptMixedPrecisionConfig",
            "w8a8_int8": "W8A8Int8Config",
            "w8a8_fp8": "W8A8Fp8Config",
            "awq": "AWQConfig",
            "awq_marlin": "AWQMarlinConfig",
            "bitsandbytes": "BitsAndBytesConfig",
            "gguf": "GGUFConfig",
            "gptq": "GPTQConfig",
            "gptq_marlin": "GPTQMarlinConfig",
            "moe_wna16": "MoeWNA16Config",
            "compressed-tensors": "CompressedTensorsConfig",
            "w4afp8": "W4AFp8Config",
            "petit_nvfp4": "PetitNvFp4Config",
            "quark": "QuarkConfig",
            "quark_mxfp4": "QuarkConfig",
            "auto-round": "AutoRoundConfig",
            "auto-round-int8": "W8A8Int8Config",
            "modelslim": "ModelSlimConfig",
            "quark_int4fp8_moe": "QuarkInt4Fp8Config",
            "humming": "HummingConfig",
            "mxfp_w4a8": "Mxfp4W4A8Config",
        }
    )

    if is_cpu() or is_cuda() or _is_gfx95_supported:
        BASE_QUANTIZATION_METHODS["mxfp4"] = "Mxfp4Config"
    if is_npu():
        BASE_QUANTIZATION_METHODS["gptq"] = "GPTQAscendConfig"
        BASE_QUANTIZATION_METHODS["mxfp4"] = "Mxfp4W4A4Config"
    if is_xpu():
        BASE_QUANTIZATION_METHODS["gptq"] = "GPTQXPUConfig"
        BASE_QUANTIZATION_METHODS["awq"] = "AWQXPUConfig"
    if is_mps():
        BASE_QUANTIZATION_METHODS["mlx_q4"] = "MlxQuantizationConfig"
        BASE_QUANTIZATION_METHODS["mlx_q8"] = "MlxQuantizationConfig"

    CPU_QUANTIZATION_METHODS = _LazyQuantDict(
        {
            "fp8": "Fp8Config",
            "w8a8_int8": "W8A8Int8Config",
            "compressed-tensors": "CompressedTensorsConfig",
            "awq": "AWQCPUConfig",
            "gptq": "CPUGPTQConfig",
            "mxfp4": "Mxfp4Config",
            "auto-round": "AutoRoundConfig",
        }
    )

    QUANTIZATION_METHODS = _LazyQuantDict(BASE_QUANTIZATION_METHODS.raw_entries())
else:
    from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
    from sglang.srt.layers.quantization.awq import (
        AWQConfig,
        AWQCPUConfig,
        AWQMarlinConfig,
        AWQXPUConfig,
    )
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.layers.quantization.bitsandbytes import BitsAndBytesConfig
    from sglang.srt.layers.quantization.blockwise_int8 import BlockInt8Config
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.layers.quantization.gguf import GGUFConfig
    from sglang.srt.layers.quantization.gptq import (
        CPUGPTQConfig,
        GPTQAscendConfig,
        GPTQConfig,
        GPTQMarlinConfig,
        GPTQXPUConfig,
    )
    from sglang.srt.layers.quantization.humming import HummingConfig
    from sglang.srt.layers.quantization.mlx import MlxQuantizationConfig
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptFp8Config,
        ModelOptMixedPrecisionConfig,
    )
    from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
    from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.srt.layers.quantization.npu_mxfp4 import Mxfp4W4A8Config
    from sglang.srt.layers.quantization.npu_mxfp4_w4a4 import Mxfp4W4A4Config
    from sglang.srt.layers.quantization.nvfp4_online import NvFp4OnlineConfig
    from sglang.srt.layers.quantization.petit import PetitNvFp4Config
    from sglang.srt.layers.quantization.quark.quark import QuarkConfig
    from sglang.srt.layers.quantization.quark_int4fp8_moe import QuarkInt4Fp8Config
    from sglang.srt.layers.quantization.w4afp8 import W4AFp8Config
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
    from sglang.srt.platforms import current_platform
    from sglang.srt.utils import (
        cpu_has_amx_support,
        is_cpu,
        is_cuda,
        is_gfx95_supported,
        is_mps,
        is_npu,
        is_xpu,
    )

    _is_gfx95_supported = is_gfx95_supported()

    if TYPE_CHECKING:
        from sglang.srt.layers.moe.topk import TopKOutput

    # Base quantization methods
    BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {
        "fp8": Fp8Config,
        "mxfp8": Fp8Config,
        "blockwise_int8": BlockInt8Config,
        "modelopt": ModelOptFp8Config,  # Auto-detect, defaults to FP8
        "modelopt_fp8": ModelOptFp8Config,
        "modelopt_fp4": ModelOptFp4Config,
        "nvfp4_online": NvFp4OnlineConfig,
        "modelopt_mixed": ModelOptMixedPrecisionConfig,
        "w8a8_int8": W8A8Int8Config,
        "w8a8_fp8": W8A8Fp8Config,
        "awq": AWQConfig,
        "awq_marlin": AWQMarlinConfig,
        "bitsandbytes": BitsAndBytesConfig,
        "gguf": GGUFConfig,
        "gptq": GPTQConfig,
        "gptq_marlin": GPTQMarlinConfig,
        "moe_wna16": MoeWNA16Config,
        "compressed-tensors": CompressedTensorsConfig,
        "w4afp8": W4AFp8Config,
        "petit_nvfp4": PetitNvFp4Config,
        "quark": QuarkConfig,
        "quark_mxfp4": QuarkConfig,
        "auto-round": AutoRoundConfig,
        "auto-round-int8": W8A8Int8Config,
        "modelslim": ModelSlimConfig,
        "quark_int4fp8_moe": QuarkInt4Fp8Config,
        "humming": HummingConfig,
        "mxfp_w4a8": Mxfp4W4A8Config,
    }

    if is_cpu() or is_cuda() or _is_gfx95_supported:
        BASE_QUANTIZATION_METHODS.update(
            {
                "mxfp4": Mxfp4Config,
            }
        )

    if is_npu():
        BASE_QUANTIZATION_METHODS.update(
            {
                "gptq": GPTQAscendConfig,
                # On NPU, `mxfp4` means single-level W4A4 MXFP4 for dense LLM (the
                # upstream `Mxfp4Config` OCP-MoE path is only registered on
                # cpu/cuda/hip above, so there is no collision here).
                "mxfp4": Mxfp4W4A4Config,
            }
        )

    if is_xpu():
        BASE_QUANTIZATION_METHODS.update(
            {
                "gptq": GPTQXPUConfig,
                "awq": AWQXPUConfig,
            }
        )

    if is_mps():
        BASE_QUANTIZATION_METHODS.update(
            {
                "mlx_q4": MlxQuantizationConfig,
                "mlx_q8": MlxQuantizationConfig,
            }
        )

    # subset of above quant methods, supported on CPU
    CPU_QUANTIZATION_METHODS = {
        "fp8": Fp8Config,
        "w8a8_int8": W8A8Int8Config,
        "compressed-tensors": CompressedTensorsConfig,
        "awq": AWQCPUConfig,
        "gptq": CPUGPTQConfig,
        "mxfp4": Mxfp4Config,
        "auto-round": AutoRoundConfig,
    }

    QUANTIZATION_METHODS = {**BASE_QUANTIZATION_METHODS}


def iter_override_quantization_methods(
    preferred_keys=(),
):
    """Yield quantization config classes that can override a checkpoint's method.

    Tries ``preferred_keys`` first so callers with an explicit CLI/HF method do
    not trigger lazy imports of unrelated quantizers.
    """
    seen = set()
    if _FAST_FRONT and hasattr(QUANTIZATION_METHODS, "raw_entries"):
        raw = QUANTIZATION_METHODS.raw_entries()
        # Any non-string value was registered dynamically (e.g. plugin) and must be checked.
        candidates = list(preferred_keys) + list(_OVERRIDE_CAPABLE_METHODS) + [
            k for k, v in raw.items() if not isinstance(v, str)
        ]
        for key in candidates:
            if key and key not in seen and key in QUANTIZATION_METHODS:
                seen.add(key)
                yield QUANTIZATION_METHODS[key]
    else:
        for method in QUANTIZATION_METHODS.values():
            yield method


def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    from sglang.srt.utils import is_cpu

    if is_cpu() and cpu_has_amx_support():
        if quantization not in CPU_QUANTIZATION_METHODS:
            raise ValueError(
                f"Invalid quantization method on CPU: {quantization}. "
                f"Available methods on CPU: {list(QUANTIZATION_METHODS.keys())}"
            )
        else:
            return CPU_QUANTIZATION_METHODS[quantization]

    if current_platform.is_out_of_tree():
        config = current_platform.get_quantization_config(quantization)

        # If the platform has a quantization config, use it else use the default
        if config is not None:
            return config

    return QUANTIZATION_METHODS[quantization]


original_isinstance = builtins.isinstance
