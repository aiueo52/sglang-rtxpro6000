# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

"""SGLang public API."""

from sglang._front_timing import front_phase as _front_phase

_front_phase("first_sglang_import")

import os as _os
import platform as _platform
import sys as _sys

# sglang.srt.environ must run before the rest of this file's imports
# (hf_transformers_patches, lang.api, ...), which pull in torch and
# FlashInfer: those claim these cache dirs early, and the first value set is
# the one that sticks. Safe here -- environ has no heavy dependency (no torch).
from sglang.srt.environ import (
    redirect_third_party_caches as _redirect_third_party_caches,
)

_redirect_third_party_caches()

if _sys.platform == "darwin" and _platform.machine() == "arm64":
    from sglang._platform_stubs import install_platform_stubs as _install_platform_stubs

    _install_platform_stubs()

_FAST_FRONT = _os.getenv("SGLANG_FAST_FRONT") == "1"

if _FAST_FRONT:
    from sglang._hf_lazy_hook import install as _install_hf_lazy_patches

    _install_hf_lazy_patches()
    from sglang.version import __version__

    _LAZY_EXPORTS = {
        # sglang.lang.api
        "Runtime": ("sglang.lang.api", "Runtime"),
        "assistant": ("sglang.lang.api", "assistant"),
        "assistant_begin": ("sglang.lang.api", "assistant_begin"),
        "assistant_end": ("sglang.lang.api", "assistant_end"),
        "flush_cache": ("sglang.lang.api", "flush_cache"),
        "function": ("sglang.lang.api", "function"),
        "gen": ("sglang.lang.api", "gen"),
        "gen_int": ("sglang.lang.api", "gen_int"),
        "gen_string": ("sglang.lang.api", "gen_string"),
        "get_server_info": ("sglang.lang.api", "get_server_info"),
        "image": ("sglang.lang.api", "image"),
        "select": ("sglang.lang.api", "select"),
        "separate_reasoning": ("sglang.lang.api", "separate_reasoning"),
        "set_default_backend": ("sglang.lang.api", "set_default_backend"),
        "system": ("sglang.lang.api", "system"),
        "system_begin": ("sglang.lang.api", "system_begin"),
        "system_end": ("sglang.lang.api", "system_end"),
        "user": ("sglang.lang.api", "user"),
        "user_begin": ("sglang.lang.api", "user_begin"),
        "user_end": ("sglang.lang.api", "user_end"),
        "video": ("sglang.lang.api", "video"),
        "RuntimeEndpoint": ("sglang.lang.backend.runtime_endpoint", "RuntimeEndpoint"),
        "greedy_token_selection": ("sglang.lang.choices", "greedy_token_selection"),
        "token_length_normalized": ("sglang.lang.choices", "token_length_normalized"),
        "unconditional_likelihood_normalized": (
            "sglang.lang.choices",
            "unconditional_likelihood_normalized",
        ),
        "global_config": ("sglang.lang.global_config", "global_config"),
        "Anthropic": ("sglang.lang.backend.anthropic", "Anthropic"),
        "Crusoe": ("sglang.lang.backend.crusoe", "Crusoe"),
        "LiteLLM": ("sglang.lang.backend.litellm", "LiteLLM"),
        "OpenAI": ("sglang.lang.backend.openai", "OpenAI"),
        "VertexAI": ("sglang.lang.backend.vertexai", "VertexAI"),
        "ServerArgs": ("sglang.srt.server_args", "ServerArgs"),
        "Engine": ("sglang.srt.entrypoints.engine", "Engine"),
    }

    def __getattr__(name):
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            mod_name, attr_name = target
            val = getattr(importlib.import_module(mod_name), attr_name)
            globals()[name] = val
            return val
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

else:
    from sglang.srt.utils.hf_transformers_patches import (
        apply_all as _apply_hf_patches,
    )

    _apply_hf_patches()

    from sglang.lang.api import (
        Runtime,
        assistant,
        assistant_begin,
        assistant_end,
        flush_cache,
        function,
        gen,
        gen_int,
        gen_string,
        get_server_info,
        image,
        select,
        separate_reasoning,
        set_default_backend,
        system,
        system_begin,
        system_end,
        user,
        user_begin,
        user_end,
        video,
    )
    from sglang.lang.backend.runtime_endpoint import RuntimeEndpoint
    from sglang.lang.choices import (
        greedy_token_selection,
        token_length_normalized,
        unconditional_likelihood_normalized,
    )
    from sglang.lang.global_config import global_config

    # Lazy backend clients
    from sglang.utils import LazyImport
    from sglang.version import __version__

    Anthropic = LazyImport("sglang.lang.backend.anthropic", "Anthropic")
    Crusoe = LazyImport("sglang.lang.backend.crusoe", "Crusoe")
    LiteLLM = LazyImport("sglang.lang.backend.litellm", "LiteLLM")
    OpenAI = LazyImport("sglang.lang.backend.openai", "OpenAI")
    VertexAI = LazyImport("sglang.lang.backend.vertexai", "VertexAI")

    # Runtime API
    ServerArgs = LazyImport("sglang.srt.server_args", "ServerArgs")
    Engine = LazyImport("sglang.srt.entrypoints.engine", "Engine")

__all__ = [
    "Anthropic",
    "Crusoe",
    "Engine",
    "LiteLLM",
    "OpenAI",
    "Runtime",
    "RuntimeEndpoint",
    "ServerArgs",
    "VertexAI",
    "__version__",
    "assistant",
    "assistant_begin",
    "assistant_end",
    "flush_cache",
    "function",
    "gen",
    "gen_int",
    "gen_string",
    "get_server_info",
    "global_config",
    "greedy_token_selection",
    "image",
    "select",
    "separate_reasoning",
    "set_default_backend",
    "system",
    "system_begin",
    "system_end",
    "token_length_normalized",
    "unconditional_likelihood_normalized",
    "user",
    "user_begin",
    "user_end",
    "video",
]
