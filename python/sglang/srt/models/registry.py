# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/models/registry.py

import importlib
import logging
import os
import pkgutil
from dataclasses import dataclass, field
from functools import lru_cache
from typing import AbstractSet, Dict, List, Optional, Tuple, Type, Union

import torch.nn as nn

from sglang._front_timing import front_phase
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_BUILTIN_PACKAGE = "sglang.srt.models"
# Entries verified against the modules' EntryClass declarations. Keep unknown
# architectures on the normal discovery path, including custom backends.
_BUILTIN_MODULES = {
    "EmbeddingGemmaModel": "gemma3_causal",
    "Gemma3ForCausalLM": "gemma3_causal",
    "Gemma3ForConditionalGeneration": "gemma3_mm",
    "LlamaForCausalLM": "llama",
    "MixtralForCausalLM": "mixtral",
    "QuantMixtralForCausalLM": "mixtral_quant",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen2VLForConditionalGeneration": "qwen2_vl",
    "Qwen2_5_VLForConditionalGeneration": "qwen2_5_vl",
    "Qwen3ForCausalLM": "qwen3",
    "Qwen3MoeForCausalLM": "qwen3_moe",
    "Qwen3NextForCausalLM": "qwen3_next",
    "Qwen3NextForCausalLMMTP": "qwen3_next_mtp",
    "Qwen3VLForConditionalGeneration": "qwen3_vl",
    "Qwen3VLMoeForConditionalGeneration": "qwen3_vl_moe",
    "Qwen3_5ForCausalLM": "qwen3_5_text",
    "Qwen3_5MoeForCausalLM": "qwen3_5_text",
    "Qwen3_5ForConditionalGeneration": "qwen3_5",
    "Qwen3_5MoeForConditionalGeneration": "qwen3_5",
    "Qwen3_5ForCausalLMMTP": "qwen3_5_mtp",
    "Qwen4ExpForConditionalGeneration": "qwen4_exp",
    "Qwen4ExpForCausalLMMTP": "qwen4_exp_mtp",
    "TransformersForCausalLM": "transformers",
}


@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: Dict[str, Union[Type[nn.Module], str]] = field(default_factory=dict)
    _builtin_pending: bool = False

    def register(
        self, package_name: str, overwrite: bool = False, strict: bool = False
    ):
        self._load_all_builtin()
        new_models = import_model_classes(package_name, strict=strict)
        if overwrite:
            self.models.update(new_models)
        else:
            for arch, cls in new_models.items():
                if arch in self.models:
                    raise ValueError(
                        f"Model architecture {arch} already registered. Set overwrite=True to replace."
                    )
                self.models[arch] = cls

    def get_supported_archs(self) -> AbstractSet[str]:
        self._load_all_builtin()
        return self.models.keys()

    def _load_all_builtin(self):
        if self._builtin_pending:
            self.models.update(import_model_classes(_BUILTIN_PACKAGE))
            self._builtin_pending = False
            front_phase("model_registry_done")

    def _load_builtin_archs(self, architectures: List[str]):
        if not self._builtin_pending:
            return
        disabled = envs.SGLANG_DISABLED_MODEL_ARCHS.get()
        for arch in architectures:
            if arch in self.models:
                continue
            module_name = _BUILTIN_MODULES.get(arch)
            if module_name is not None and module_name in disabled:
                continue
            if module_name is not None:
                try:
                    module = importlib.import_module(f"{_BUILTIN_PACKAGE}.{module_name}")
                    entries = module.EntryClass
                    if not isinstance(entries, list):
                        entries = [entries]
                    match = next((cls for cls in entries if cls.__name__ == arch), None)
                    if match is not None:
                        self.models[arch] = match
                        continue
                except Exception:
                    # Full discovery retains its normal import warnings and fallback.
                    pass
            self._load_all_builtin()
            break

    def has_native_arch(self, architectures: List[str]) -> bool:
        self._load_builtin_archs(architectures)
        supported = self.models if self._builtin_pending else self.get_supported_archs()
        return any(arch in supported for arch in architectures)

    def _raise_for_unsupported(self, architectures: List[str]):
        all_supported_archs = self.get_supported_archs()

        if any(arch in all_supported_archs for arch in architectures):
            raise ValueError(
                f"Model architectures {architectures} failed "
                "to be inspected. Please check the logs for more details."
            )

        raise ValueError(
            f"Model architectures {architectures} are not supported for now. "
            f"Supported architectures: {all_supported_archs}"
        )

    def _try_load_model_cls(self, model_arch: str) -> Optional[Type[nn.Module]]:
        if model_arch not in self.models:
            return None

        return self.models[model_arch]

    def _normalize_archs(
        self,
        architectures: Union[str, List[str]],
    ) -> List[str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            logger.warning("No model architectures are specified")

        self._load_builtin_archs(architectures)
        # filter out support architectures
        normalized_arch = list(
            filter(lambda model: model in self.models, architectures)
        )

        # make sure Transformers backend is put at the last as a fallback
        if len(normalized_arch) != len(architectures):
            self._load_builtin_archs(["TransformersForCausalLM"])
            normalized_arch.append("TransformersForCausalLM")
        return normalized_arch

    def resolve_model_cls(
        self,
        architectures: Union[str, List[str]],
    ) -> Tuple[Type[nn.Module], str]:
        architectures = self._normalize_archs(architectures)

        for arch in architectures:
            model_cls = self._try_load_model_cls(arch)
            if model_cls is not None:
                front_phase("model_registry_done")
                return (model_cls, arch)

        return self._raise_for_unsupported(architectures)


@lru_cache()
def import_model_classes(package_name: str, strict: bool = False):
    model_arch_name_to_cls = {}
    package = importlib.import_module(package_name)
    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            if name.split(".")[-1] in envs.SGLANG_DISABLED_MODEL_ARCHS.get():
                logger.debug(f"Skip loading {name} due to SGLANG_DISABLED_MODEL_ARCHS")
                continue

            try:
                module = importlib.import_module(name)
            except Exception as e:
                if strict:
                    raise
                logger.warning(f"Ignore import error when loading {name}: {e}")
                continue
            if hasattr(module, "EntryClass"):
                entry = module.EntryClass
                if isinstance(
                    entry, list
                ):  # To support multiple model classes in one module
                    for tmp in entry:
                        assert (
                            tmp.__name__ not in model_arch_name_to_cls
                        ), f"Duplicated model implementation for {tmp.__name__}"
                        model_arch_name_to_cls[tmp.__name__] = tmp
                else:
                    assert (
                        entry.__name__ not in model_arch_name_to_cls
                    ), f"Duplicated model implementation for {entry.__name__}"
                    model_arch_name_to_cls[entry.__name__] = entry

    return model_arch_name_to_cls


ModelRegistry = _ModelRegistry(_builtin_pending=os.getenv("SGLANG_FAST_FRONT") == "1")
if not ModelRegistry._builtin_pending:
    ModelRegistry.register(_BUILTIN_PACKAGE)
if external_pkg := envs.SGLANG_EXTERNAL_MODEL_PACKAGE.get():
    ModelRegistry.register(external_pkg, overwrite=True)
if not ModelRegistry._builtin_pending:
    front_phase("model_registry_done")
