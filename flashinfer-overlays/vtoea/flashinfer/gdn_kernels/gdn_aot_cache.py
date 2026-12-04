# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Optional on-disk TVM FFI object cache for the GDN MTP launchers."""

import os
from functools import lru_cache


_loaded_modules = {}


def _raise_walk_error(error):
    raise error


def _tree_fingerprint(root, *, hash_python_only=False):
    import hashlib
    import stat

    files = []
    for directory, dirs, names in os.walk(root, onerror=_raise_walk_error):
        if "__pycache__" in dirs:
            dirs.remove("__pycache__")
        for name in names:
            if name.endswith(".pyc"):
                continue
            path = os.path.join(directory, name)
            info = os.stat(path)
            if not stat.S_ISREG(info.st_mode):
                continue
            relative = os.path.relpath(path, root)
            if hash_python_only and not name.endswith(".py"):
                files.append((relative, info.st_size, info.st_mtime_ns))
            else:
                with open(path, "rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                files.append((relative, digest))
    return tuple(sorted(files))


@lru_cache(maxsize=1)
def _environment_fingerprint():
    import hashlib
    import platform
    import sys
    from importlib import metadata
    from pathlib import Path

    import cutlass
    import torch
    import tvm_ffi

    dsl_root = next(
        path
        for path in Path(cutlass.__file__).resolve().parents
        if path.name == "nvidia_cutlass_dsl"
    )
    versions = []
    for package in (
        "nvidia-cutlass-dsl",
        "nvidia-cutlass-dsl-libs-base",
        "nvidia-cutlass-dsl-libs-core",
        "nvidia-cutlass-dsl-libs-cu12",
        "nvidia-cutlass-dsl-libs-cu13",
        "apache-tvm-ffi",
    ):
        try:
            versions.append((package, metadata.version(package)))
        except metadata.PackageNotFoundError:
            pass

    fields = (
        _tree_fingerprint(Path(__file__).resolve().parent),
        _tree_fingerprint(dsl_root, hash_python_only=True),
        _tree_fingerprint(Path(tvm_ffi.__file__).resolve().parent),
        tuple(versions),
        cutlass.__version__,
        tvm_ffi.__version__,
        sys.version,
        sys.implementation.cache_tag,
        platform.machine(),
        torch.__version__,
        torch.version.cuda,
        tuple(
            sorted(
                (name, value)
                for name, value in os.environ.items()
                if name.startswith("CUTE_DSL_") and name != "CUTE_DSL_CACHE_DIR"
            )
        ),
    )
    return hashlib.sha256(repr(fields).encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def _cuda_fingerprint(device):
    import torch

    return (
        torch.cuda.get_device_capability(device),
        torch.cuda.get_device_name(device),
        torch.cuda.get_device_properties(device).multi_processor_count,
    )


def _device_fingerprint(tensors):
    devices = dict.fromkeys(tensor.device for _, _, tensor in tensors)
    if any(device.type != "cuda" for device in devices):
        raise ValueError("AOT tensor arguments must be on CUDA")
    return tuple(_cuda_fingerprint(device) for device in devices)


def _build_key(site, kernel, cache_key, tensors, scalars, stream, options):
    import hashlib

    key_parts = tuple(repr(part) for part in cache_key)
    if any(" at 0x" in part for part in key_parts):
        raise ValueError("unstable in-memory cache key")

    architecture = _device_fingerprint(tensors)
    fields = (
        "gdn-aot-v1",
        site,
        kernel.__module__,
        kernel.__qualname__,
        _environment_fingerprint(),
        architecture,
        key_parts,
        tuple(
            (
                label,
                mark,
                str(tensor.dtype),
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.device.type,
            )
            for label, mark, tensor in tensors
        ),
        tuple((type(value).__name__, repr(value)) for value in scalars),
        type(stream).__name__ if stream is not None else None,
        options,
    )
    return hashlib.sha256(repr(fields).encode("utf-8")).hexdigest()


def _load_symbol(path, symbol):
    from cutlass.runtime import load_module

    module = load_module(path, enable_tvm_ffi=True)
    return module, getattr(module, symbol)


def _store_object(directory, path, symbol, compiled):
    import tempfile

    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=directory, suffix=".o")
    try:
        os.close(fd)
        compiled.export_to_c(temp, symbol, enable_pic=True)
        _load_symbol(temp, symbol)
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    except Exception:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        raise


def _log(message):
    import sys

    try:
        print(f"[gdn-aot] {message}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _reason(error):
    try:
        return " ".join(str(error).splitlines()) or type(error).__name__
    except Exception:
        return type(error).__name__


def compile_or_load(
    *, site, kernel, cache_key, tensors, scalars, options, compile_fn, stream=None
):
    """Load a cached specialization or compile it and try to store it.

    Tensors describe the original Torch inputs to the marked CuTe tensors, in
    compile order. Scalars follow in compile order, with the stream separate
    because its handle is only known at runtime.
    """
    if os.environ.get("SGLANG_GDN_AOT") != "1":
        return compile_fn()
    root = os.environ.get("CUTE_DSL_CACHE_DIR")
    if not root:
        return compile_fn()

    import stat
    from time import perf_counter

    try:
        digest = _build_key(site, kernel, cache_key, tensors, scalars, stream, options)
        directory = os.path.join(root, "gdn_aot")
        path = os.path.join(directory, digest + ".o")
    except Exception as error:
        _log(f"{site}: fallback ({_reason(error)})")
        return compile_fn()

    symbol = "gdn_aot_" + digest[:24]
    label = f"{site} {digest[:12]}"
    start = perf_counter()
    load_failed = False
    try:
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("cached object is not a regular file")
            module, function = _load_symbol(path, symbol)
            _loaded_modules[digest] = module
            _log(f"{label}: hit (load {perf_counter() - start:.3f}s)")
            return function
    except Exception as error:
        load_failed = True
        _log(f"{site}: fallback ({_reason(error)})")

    start = perf_counter()
    compiled = compile_fn()
    export_start = perf_counter()
    try:
        _store_object(directory, path, symbol, compiled)
    except Exception as error:
        _log(f"{label}: miss, not stored ({_reason(error)})")
    else:
        if not load_failed:
            _log(
                f"{label}: miss, stored (compile {export_start - start:.3f}s, "
                f"export {perf_counter() - export_start:.3f}s)"
            )
    return compiled


def _load_dsl_symbol(path, symbol):
    from cutlass.runtime import load_module

    module = load_module(path, enable_tvm_ffi=False)
    return module, getattr(module, symbol)


def _store_dsl_object(directory, path, symbol, compiled):
    import tempfile

    data = compiled.dump_to_object(symbol)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=directory, suffix=".o")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        _load_dsl_symbol(temp, symbol)
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    except Exception:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        raise


def _stable_option_key(option):
    if hasattr(option, "value"):
        val_repr = repr(option.value)
        if " at 0x" in val_repr:
            raise ValueError(f"unstable compile option value: {val_repr}")
        return (type(option).__module__, type(option).__qualname__, val_repr)
    opt_repr = repr(option)
    if " at 0x" in opt_repr:
        raise ValueError(f"unstable compile option: {opt_repr}")
    return opt_repr


def compile_or_load_dsl_object(
    *, site, kernel, cache_key, tensors, scalars, options, compile_fn, stream=None
):
    """Load or compile/store a non-TVM-FFI CuTe DSL object (dump_to_object)."""
    if os.environ.get("SGLANG_GDN_AOT") != "1":
        return compile_fn()
    root = os.environ.get("CUTE_DSL_CACHE_DIR")
    if not root:
        return compile_fn()

    import hashlib
    import stat
    from time import perf_counter

    try:
        key_parts = tuple(repr(part) for part in cache_key)
        if any(" at 0x" in part for part in key_parts):
            raise ValueError("unstable in-memory cache key")
        architecture = _device_fingerprint(tensors)
        kernel_cls = kernel if isinstance(kernel, type) else type(kernel)
        if isinstance(options, (tuple, list)):
            options_key = tuple(_stable_option_key(o) for o in options)
        elif options is None:
            options_key = None
        else:
            options_key = _stable_option_key(options)
        fields = (
            "gdn-aot-dsl-v1",
            site,
            kernel_cls.__module__,
            kernel_cls.__qualname__,
            _environment_fingerprint(),
            architecture,
            key_parts,
            tuple(
                (
                    label,
                    mark,
                    str(tensor.dtype),
                    tuple(tensor.shape) if mark == "static" else tuple(tensor.shape[1:]),
                    tuple(tensor.stride()) if mark == "static" else tuple(tensor.stride()[1:]),
                    tensor.device.type,
                )
                for label, mark, tensor in tensors
            ),
            tuple(type(value).__name__ for value in scalars),
            type(stream).__name__ if stream is not None else None,
            options_key,
        )
        digest = hashlib.sha256(repr(fields).encode("utf-8")).hexdigest()
        directory = os.path.join(root, "gdn_aot")
        path = os.path.join(directory, "wy-" + digest + ".o")
    except Exception as error:
        _log(f"{site}: fallback ({_reason(error)})")
        return compile_fn()

    symbol = "gdn_wy_" + digest[:24]
    label = f"{site} {digest[:12]}"
    start = perf_counter()
    load_failed = False
    try:
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("cached object is not a regular file")
            module, function = _load_dsl_symbol(path, symbol)
            _loaded_modules[digest] = module
            _log(f"{label}: hit (load {perf_counter() - start:.3f}s)")
            return function
    except Exception as error:
        load_failed = True
        _log(f"{site}: fallback ({_reason(error)})")

    start = perf_counter()
    compiled = compile_fn()
    export_start = perf_counter()
    try:
        _store_dsl_object(directory, path, symbol, compiled)
    except Exception as error:
        _log(f"{label}: miss, not stored ({_reason(error)})")
    else:
        if not load_failed:
            _log(
                f"{label}: miss, stored (compile {export_start - start:.3f}s, "
                f"export {perf_counter() - export_start:.3f}s)"
            )
    return compiled
