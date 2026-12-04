# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Hugging Face Transformers utilities.

This package provides HF Transformers helpers, split into submodules
(common, config, tokenizer, processor, mistral_utils).  Compatibility
monkey-patches live in the sibling ``sglang.srt.utils.hf_transformers_patches``
module and are applied at sglang import time.
All public symbols are re-exported here for convenience.  The old import
path ``sglang.srt.utils.hf_transformers_utils`` is preserved by a
separate shim module.
"""

import importlib as _importlib
import os as _os

if _os.getenv("SGLANG_FAST_FRONT") == "1":
    _LAZY_ATTRS = {
        "normalize_rope_scaling_compat": (
            "sglang.srt.utils.hf_transformers_patches",
            "normalize_rope_scaling_compat",
        ),
        "CONTEXT_LENGTH_KEYS": ("sglang.srt.utils.hf_transformers.common", "CONTEXT_LENGTH_KEYS"),
        "AutoConfig": ("sglang.srt.utils.hf_transformers.common", "AutoConfig"),
        "attach_additional_stop_token_ids": (
            "sglang.srt.utils.hf_transformers.common",
            "attach_additional_stop_token_ids",
        ),
        "check_gguf_file": ("sglang.srt.utils.hf_transformers.common", "check_gguf_file"),
        "download_from_hf": ("sglang.srt.utils.hf_transformers.common", "download_from_hf"),
        "get_context_length": ("sglang.srt.utils.hf_transformers.common", "get_context_length"),
        "get_generation_config": (
            "sglang.srt.utils.hf_transformers.common",
            "get_generation_config",
        ),
        "get_hf_text_config": ("sglang.srt.utils.hf_transformers.common", "get_hf_text_config"),
        "get_rope_config": ("sglang.srt.utils.hf_transformers.common", "get_rope_config"),
        "get_sparse_attention_config": (
            "sglang.srt.utils.hf_transformers.common",
            "get_sparse_attention_config",
        ),
        "get_tokenizer_from_processor": (
            "sglang.srt.utils.hf_transformers.common",
            "get_tokenizer_from_processor",
        ),
        "resolve_hf_gguf_reference": (
            "sglang.srt.utils.hf_transformers.common",
            "resolve_hf_gguf_reference",
        ),
        "get_config": ("sglang.srt.utils.hf_transformers.config", "get_config"),
        "get_processor": ("sglang.srt.utils.hf_transformers.processor", "get_processor"),
        "resolve_image_processor_backend": (
            "sglang.srt.utils.hf_transformers.processor",
            "resolve_image_processor_backend",
        ),
        "_fix_added_tokens_encoding": (
            "sglang.srt.utils.hf_transformers.tokenizer",
            "_fix_added_tokens_encoding",
        ),
        "_fix_v5_add_bos_eos_token": (
            "sglang.srt.utils.hf_transformers.tokenizer",
            "_fix_v5_add_bos_eos_token",
        ),
        "get_tokenizer": ("sglang.srt.utils.hf_transformers.tokenizer", "get_tokenizer"),
    }

    def __getattr__(name):
        target = _LAZY_ATTRS.get(name)
        if target is not None:
            mod_name, attr_name = target
            val = getattr(_importlib.import_module(mod_name), attr_name)
            globals()[name] = val
            return val
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
else:
    from ..hf_transformers_patches import normalize_rope_scaling_compat
    from .common import (
        CONTEXT_LENGTH_KEYS,
        AutoConfig,
        attach_additional_stop_token_ids,
        check_gguf_file,
        download_from_hf,
        get_context_length,
        get_generation_config,
        get_hf_text_config,
        get_rope_config,
        get_sparse_attention_config,
        get_tokenizer_from_processor,
        resolve_hf_gguf_reference,
    )
    from .config import get_config
    from .processor import get_processor, resolve_image_processor_backend
    from .tokenizer import (
        _fix_added_tokens_encoding,
        _fix_v5_add_bos_eos_token,
        get_tokenizer,
    )

__all__ = [
    "AutoConfig",
    "CONTEXT_LENGTH_KEYS",
    "_fix_added_tokens_encoding",
    "_fix_v5_add_bos_eos_token",
    "attach_additional_stop_token_ids",
    "check_gguf_file",
    "resolve_hf_gguf_reference",
    "download_from_hf",
    "get_config",
    "get_context_length",
    "get_generation_config",
    "get_hf_text_config",
    "get_processor",
    "resolve_image_processor_backend",
    "get_rope_config",
    "get_sparse_attention_config",
    "get_tokenizer",
    "get_tokenizer_from_processor",
    "normalize_rope_scaling_compat",
]
