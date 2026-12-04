# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

# TODO: also move pad_input_ids into this module
import importlib
import inspect
import logging
import os
import pkgutil
from typing import Optional, Sequence

from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

PROCESSOR_MAPPING = {}


def _register_processor_module(module, overwrite: bool = False):
    all_members = inspect.getmembers(module, inspect.isclass)
    classes = [
        member
        for _, member in all_members
        if member.__module__ == module.__name__
    ]
    for cls in (cls for cls in classes if issubclass(cls, BaseMultimodalProcessor)):
        assert hasattr(cls, "models")
        for arch in getattr(cls, "models"):
            if overwrite:
                for model_cls in list(PROCESSOR_MAPPING.keys()):
                    if model_cls.__name__ == arch.__name__:
                        del PROCESSOR_MAPPING[model_cls]
                        break
            PROCESSOR_MAPPING[arch] = cls


def import_processors(
    package_name: str,
    overwrite: bool = False,
    architectures: Optional[Sequence[str]] = None,
):
    package = importlib.import_module(package_name)
    if (
        architectures
        and not overwrite
        and os.getenv("SGLANG_FAST_FRONT") == "1"
    ):
        arch_set = set(architectures)
        if any(m.__name__ in arch_set for m in PROCESSOR_MAPPING):
            return
        needles = [a.encode("utf-8") for a in arch_set]
        candidates = []
        for finder, name, ispkg in pkgutil.iter_modules(
            package.__path__, package_name + "."
        ):
            if ispkg:
                continue
            mod_leaf = name.rsplit(".", 1)[-1]
            pkg_dir = getattr(finder, "path", None)
            if pkg_dir:
                py_path = os.path.join(pkg_dir, mod_leaf + ".py")
                try:
                    with open(py_path, "rb") as f:
                        data = f.read()
                    if any(n in data for n in needles):
                        candidates.append(name)
                except OSError:
                    candidates.append(name)
            else:
                candidates.append(name)
        for name in candidates:
            try:
                module = importlib.import_module(name)
            except Exception as e:
                logger.warning(f"Ignore import error when loading {name}: {e}")
                continue
            _register_processor_module(module, overwrite=overwrite)
        if any(m.__name__ in arch_set for m in PROCESSOR_MAPPING):
            return

    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            try:
                module = importlib.import_module(name)
            except Exception as e:
                logger.warning(f"Ignore import error when loading {name}: {e}")
                continue
            _register_processor_module(module, overwrite=overwrite)


def get_mm_processor_cls(hf_config, server_args: ServerArgs, model_config=None):
    """The class :func:`get_mm_processor` would instantiate, or ``None`` when the
    architecture has no registered processor."""
    model_impl = str(getattr(server_args, "model_impl", "auto")).lower()
    uses_transformers_backend = model_impl == "transformers"
    if model_impl == "auto" and model_config is not None:
        from sglang.srt.model_loader.utils import get_resolved_model_impl

        uses_transformers_backend = (
            get_resolved_model_impl(model_config) == ModelImpl.TRANSFORMERS
        )

    for model_cls, processor_cls in PROCESSOR_MAPPING.items():
        if model_cls.__name__ not in hf_config.architectures:
            continue
        if not uses_transformers_backend or getattr(
            processor_cls, "supports_transformers_backend", False
        ):
            return processor_cls

    if uses_transformers_backend:
        from sglang.srt.multimodal.processors.transformers_auto import (
            TransformersAutoMultimodalProcessor,
        )

        return TransformersAutoMultimodalProcessor

    return None


def get_mm_processor(
    hf_config,
    server_args: ServerArgs,
    processor,
    transport_mode,
    model_config=None,
    **kwargs,
) -> BaseMultimodalProcessor:
    processor_cls = get_mm_processor_cls(hf_config, server_args, model_config)
    if processor_cls is None:
        raise ValueError(
            f"No processor registered for architecture: {hf_config.architectures}.\n"
            f"Registered architectures: {[model_cls.__name__ for model_cls in PROCESSOR_MAPPING.keys()]}"
        )
    return processor_cls(hf_config, server_args, processor, transport_mode, **kwargs)
