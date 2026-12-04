# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Zero-import lazy hook for transformers v5 compatibility patches.

Replaces eager ``hf_transformers_patches.apply_all()`` during ``import sglang``
when ``SGLANG_FAST_FRONT=1`` so unused heavy submodules (``modeling_llama``,
``torch._dynamo``, ``image_processing_*``, ``nemotron_h``) are never imported
until a caller actually imports them. Every patch fires immediately after its
target module's ``exec_module``, preserving identical behavior for all models.
"""

import inspect
import os
import sys

_installed = False


def _patch_configuration_utils(mod):
    cls = getattr(mod, "PretrainedConfig", None)
    if cls is None or not hasattr(cls, "standardize_rope_params"):
        return
    if getattr(cls.standardize_rope_params, "_sglang_safe_rope", False):
        return
    orig = cls.standardize_rope_params

    def _safe_standardize(self):
        if not hasattr(self, "max_position_embeddings"):
            return
        return orig(self)

    _safe_standardize._sglang_safe_rope = True
    cls.standardize_rope_params = _safe_standardize


def _patch_import_utils(mod):
    if not hasattr(mod, "is_torch_fx_available"):
        mod.is_torch_fx_available = lambda: True
    try:
        import flash_attn as _fa

        if not hasattr(_fa, "flash_attn_func"):
            mod.is_flash_attn_2_available = lambda: False
    except ImportError:
        pass


def _patch_transformers_utils(mod):
    if not hasattr(mod, "is_flash_attn_greater_or_equal_2_10"):
        if hasattr(mod, "is_flash_attn_greater_or_equal"):
            mod.is_flash_attn_greater_or_equal_2_10 = (
                lambda: mod.is_flash_attn_greater_or_equal("2.10.0")
            )
        else:
            mod.is_flash_attn_greater_or_equal_2_10 = lambda: False
    try:
        import flash_attn as _fa

        if not hasattr(_fa, "flash_attn_func"):
            mod.is_flash_attn_2_available = lambda: False
    except ImportError:
        pass


def _patch_modeling_llama(mod):
    if not hasattr(mod, "LlamaFlashAttention2") and hasattr(mod, "LlamaAttention"):
        mod.LlamaFlashAttention2 = mod.LlamaAttention


def _patch_image_processing_utils(mod):
    cls = getattr(mod, "BaseImageProcessor", None)
    if cls is None or getattr(cls.__call__, "_sglang_safe_call", False):
        return
    original = cls.__call__
    accepted_kwargs_cache = {}
    warned_unsupported_kwargs = set()

    def safe_call(self, images, *args, **kwargs):
        processor_type = type(self)
        accepted_kwargs = accepted_kwargs_cache.get(processor_type)
        if accepted_kwargs is None and processor_type not in accepted_kwargs_cache:
            sig = inspect.signature(self.preprocess)
            params = sig.parameters
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                accepted_kwargs = None
            else:
                accepted_kwargs = frozenset(params)
            accepted_kwargs_cache[processor_type] = accepted_kwargs

        if accepted_kwargs is None:
            return original(self, images, *args, **kwargs)

        dropped = frozenset(kwargs) - accepted_kwargs
        if dropped:
            warning_key = (processor_type, dropped)
            if warning_key not in warned_unsupported_kwargs:
                import logging

                logging.getLogger(__name__).warning(
                    "Image processor %s.preprocess() does not accept %s; "
                    "filtering them before preprocessing. Update the model's image "
                    "processor to accept **kwargs.",
                    processor_type.__name__,
                    sorted(dropped),
                )
                warned_unsupported_kwargs.add(warning_key)
            kwargs = {k: v for k, v in kwargs.items() if k in accepted_kwargs}
        return original(self, images, *args, **kwargs)

    safe_call._sglang_safe_call = True
    cls.__call__ = safe_call


def _patch_image_processing_backends(mod):
    try:
        import torch
    except ImportError:
        return
    for cls_name in ("PilBackend", "PilImageProcessingMixin"):
        cls = getattr(mod, cls_name, None)
        if cls is None or not hasattr(cls, "process_image"):
            continue
        if getattr(cls.process_image, "_sglang_cuda_cpu_patched", False):
            continue
        original = cls.process_image

        def patched_process_image(
            self, image, *args, _orig=original, _Tensor=torch.Tensor, **kwargs
        ):
            if isinstance(image, _Tensor) and image.is_cuda:
                image = image.cpu()
            return _orig(self, image, *args, **kwargs)

        patched_process_image._sglang_cuda_cpu_patched = True
        cls.process_image = patched_process_image


def _patch_nemotron_h(mod):
    cls = getattr(mod, "NemotronHConfig", None)
    if cls is None:
        return

    @staticmethod
    def _pattern_to_list(pattern: str) -> list:
        pattern_mapping = {"M": "mamba", "E": "moe", "*": "attention"}
        return [pattern_mapping[char] for char in pattern if char in pattern_mapping]

    cls._pattern_to_list = _pattern_to_list


def _patch_tokenization_base(mod):
    cls = getattr(mod, "PreTrainedTokenizerBase", None)
    if cls is None or hasattr(cls, "clean_up_tokenization"):
        return

    @staticmethod
    def clean_up_tokenization(out_string: str) -> str:
        return (
            out_string.replace(" .", ".")
            .replace(" ?", "?")
            .replace(" !", "!")
            .replace(" ,", ",")
            .replace(" ' ", "'")
            .replace(" n't", "n't")
            .replace(" 'm", "'m")
            .replace(" 's", "'s")
            .replace(" 've", "'ve")
            .replace(" 're", "'re")
        )

    cls.clean_up_tokenization = clean_up_tokenization


def _patch_tokenization_fast(mod):
    if os.environ.get("SGLANG_IS_IN_CI", "").lower() not in ("1", "true"):
        return
    cls = getattr(mod, "PreTrainedTokenizerFast", None)
    if cls is None or not hasattr(cls, "_patch_mistral_regex"):
        return

    @classmethod
    def _noop_patch_mistral_regex(cls, tokenizer, *args, **kwargs):
        return tokenizer

    cls._patch_mistral_regex = _noop_patch_mistral_regex


_HOOKS = {
    "transformers.configuration_utils": _patch_configuration_utils,
    "transformers.utils.import_utils": _patch_import_utils,
    "transformers.utils": _patch_transformers_utils,
    "transformers.models.llama.modeling_llama": _patch_modeling_llama,
    "transformers.image_processing_utils": _patch_image_processing_utils,
    "transformers.image_processing_backends": _patch_image_processing_backends,
    "transformers.models.nemotron_h.configuration_nemotron_h": _patch_nemotron_h,
    "transformers.tokenization_utils_base": _patch_tokenization_base,
    "transformers.tokenization_utils_fast": _patch_tokenization_fast,
}


def install():
    global _installed
    if _installed:
        return
    _installed = True

    # Patch any target already loaded before `import sglang`.
    for name, fn in _HOOKS.items():
        mod = sys.modules.get(name)
        if mod is not None:
            fn(mod)

    if any(getattr(f, "_sglang_hf_lazy_hook", False) for f in sys.meta_path):
        return

    class _HfPatchLoader:
        def __init__(self, orig_loader, hook_fn):
            self._orig = orig_loader
            self._hook = hook_fn

        def create_module(self, spec):
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module):
            self._orig.exec_module(module)
            self._hook(module)

        def __getattr__(self, name):
            return getattr(self._orig, name)

    class _HfPatchFinder:
        _sglang_hf_lazy_hook = True

        def find_spec(self, fullname, path, target=None):
            hook_fn = _HOOKS.get(fullname)
            if hook_fn is None:
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _HfPatchLoader(spec.loader, hook_fn)
                        return spec
            return None

    sys.meta_path.insert(0, _HfPatchFinder())
