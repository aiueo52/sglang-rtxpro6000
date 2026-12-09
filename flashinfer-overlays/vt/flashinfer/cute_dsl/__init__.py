# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.
# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FlashInfer CuTe-DSL Kernels
===========================

This module provides high-performance GPU kernels implemented using NVIDIA CuTe-DSL.

.. deprecated::
    Importing GEMM kernels (``grouped_gemm_nt_masked``,
    ``Sm100BlockScaledPersistentDenseGemmKernel``, ``create_scale_factor_tensor``)
    from ``flashinfer.cute_dsl`` is deprecated.
    Use ``flashinfer.gemm`` instead. The old import paths will be
    removed in a future release.
"""

from .utils import (
    is_cute_dsl_available,
    make_ptr,
    get_cutlass_dtype,
    torch_to_cutlass_dtype,
    get_num_sm,
    convert_sf_to_mma_layout,
    convert_sf_from_mma_layout,
    get_mma_sf_shape,
)

# Lazy re-exports of CuTe-DSL kernels to avoid importing cutlass/blockscaled_gemm
# (~125 ms) during module import when only utility checks are needed.
_LAZY_EXPORTS = {
    # Blockscaled GEMM (deprecated, use flashinfer.gemm instead)
    "grouped_gemm_nt_masked": (".blockscaled_gemm", "grouped_gemm_nt_masked"),
    "Sm100BlockScaledPersistentDenseGemmKernel": (
        ".blockscaled_gemm",
        "Sm100BlockScaledPersistentDenseGemmKernel",
    ),
    "create_scale_factor_tensor": (".blockscaled_gemm", "create_scale_factor_tensor"),
    # RMSNorm + FP4 Quantization
    "rmsnorm_fp4quant": (".rmsnorm_fp4quant", "rmsnorm_fp4quant"),
    "RMSNormFP4QuantKernel": (".rmsnorm_fp4quant", "RMSNormFP4QuantKernel"),
    "get_sm_version": (".rmsnorm_fp4quant", "get_sm_version"),
    # Add + RMSNorm + FP4 Quantization
    "add_rmsnorm_fp4quant": (".add_rmsnorm_fp4quant", "add_rmsnorm_fp4quant"),
    "AddRMSNormFP4QuantKernel": (".add_rmsnorm_fp4quant", "AddRMSNormFP4QuantKernel"),
    # Norm kernels (CuTe DSL) - backwards-compatible re-exports
    "RMSNormKernel": ("..norm.kernels", "RMSNormKernel"),
    "QKRMSNormKernel": ("..norm.kernels", "QKRMSNormKernel"),
    "RMSNormQuantKernel": ("..norm.kernels", "RMSNormQuantKernel"),
    "FusedAddRMSNormKernel": ("..norm.kernels", "FusedAddRMSNormKernel"),
    "FusedAddRMSNormQuantKernel": ("..norm.kernels", "FusedAddRMSNormQuantKernel"),
    "LayerNormKernel": ("..norm.kernels", "LayerNormKernel"),
    "rmsnorm_cute": ("..norm.kernels", "rmsnorm_cute"),
    "qk_rmsnorm_cute": ("..norm.kernels", "qk_rmsnorm_cute"),
    "rmsnorm_quant_cute": ("..norm.kernels", "rmsnorm_quant_cute"),
    "fused_add_rmsnorm_cute": ("..norm.kernels", "fused_add_rmsnorm_cute"),
    "fused_add_rmsnorm_quant_cute": ("..norm.kernels", "fused_add_rmsnorm_quant_cute"),
    "layernorm_cute": ("..norm.kernels", "layernorm_cute"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is not None and is_cute_dsl_available():
        import importlib

        mod_name, attr_name = target
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Utils (always available)
    "is_cute_dsl_available",
    "make_ptr",
    "get_cutlass_dtype",
    "torch_to_cutlass_dtype",
    "get_num_sm",
    # Scale factor layout conversion utilities
    "convert_sf_to_mma_layout",
    "convert_sf_from_mma_layout",
    "get_mma_sf_shape",
]

if is_cute_dsl_available():
    __all__ += [
        # Blockscaled GEMM (deprecated, use flashinfer.gemm instead)
        "grouped_gemm_nt_masked",
        "Sm100BlockScaledPersistentDenseGemmKernel",
        "create_scale_factor_tensor",
        # RMSNorm + FP4 Quantization
        "rmsnorm_fp4quant",
        "RMSNormFP4QuantKernel",
        "get_sm_version",
        # Add + RMSNorm + FP4 Quantization
        "add_rmsnorm_fp4quant",
        "AddRMSNormFP4QuantKernel",
        # Norm kernels (CuTe DSL) - backwards-compatible re-exports
        "RMSNormKernel",
        "QKRMSNormKernel",
        "RMSNormQuantKernel",
        "FusedAddRMSNormKernel",
        "FusedAddRMSNormQuantKernel",
        "LayerNormKernel",
        "rmsnorm_cute",
        "qk_rmsnorm_cute",
        "rmsnorm_quant_cute",
        "fused_add_rmsnorm_cute",
        "fused_add_rmsnorm_quant_cute",
        "layernorm_cute",
    ]
