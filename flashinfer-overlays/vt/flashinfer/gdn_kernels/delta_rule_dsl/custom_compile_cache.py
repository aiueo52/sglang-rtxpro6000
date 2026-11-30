# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.
import hashlib
import inspect
import os
import stat
import sys
import tempfile
import warnings
from collections.abc import Hashable
from contextlib import suppress
from functools import lru_cache
from importlib import metadata

import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import DumpDir


_in_mem_compile_cache: dict = {}


@lru_cache(maxsize=8)
def _sm12x_gpu_arch_cached(device_type: str, device_index: int | None) -> cute.GPUArch:
    device = (
        torch.device(device_type)
        if device_index is None
        else torch.device(device_type, device_index)
    )
    major, minor = torch.cuda.get_device_capability(device)
    if major != 12:
        raise RuntimeError(
            f"sm12x_gpu_arch requires an SM12x device, got compute capability "
            f"{major}.{minor}"
        )
    return cute.GPUArch(f"sm_{major}{minor}a")


def sm12x_gpu_arch(device: str | torch.device = "cuda") -> cute.GPUArch:
    """Return the on-device CuteDSL arch for SM12x (``sm_120a`` / ``sm_121a``)."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return _sm12x_gpu_arch_cached(d.type, d.index)


def sm12x_compile_options(
    device: str | torch.device = "cuda",
) -> tuple[cute.GPUArch]:
    return (sm12x_gpu_arch(device),)


_TMA_CLUSTER_LOAD = (
    "cp.async.bulk.tensor.3d.shared::cluster.global.tile."
    "mbarrier::complete_tx::bytes.L2::cache_hint"
)


def _as_options_tuple(options):
    if options is None:
        return ()
    if isinstance(options, tuple):
        return options
    return (options,)


class KeyedCompileMixin:
    def manual_cache_key(self, *attr_names):
        collected_attrs = tuple(
            (attr_name, getattr(self, attr_name)) for attr_name in attr_names
        )
        compile_key = (type(self).__mro__,) + collected_attrs
        hash(compile_key)
        setattr(self, "_KeyedCompileMixin_compile_key", compile_key)  # noqa: B010

    def _get_compile_key(self):
        compile_key = getattr(self, "_KeyedCompileMixin_compile_key", None)
        if compile_key is None:
            warnings.warn(
                f"{type(self).__name__} is using automatic DSL compile-cache key generation; "
                "call manual_cache_key(...) at the end of __init__ to avoid host launch overhead.",
                RuntimeWarning,
                stacklevel=2,
            )
            collected_attrs = tuple(
                (attr_name, attr_value)
                for attr_name, attr_value in sorted(self.__dict__.items())
                if not attr_name.startswith("_")
            )
            compile_key = (str(type(self).__mro__),) + tuple(collected_attrs)
            try:
                hash(compile_key)
            except TypeError:
                collected_attrs = tuple(
                    (attr_name, attr_value)
                    for attr_name, attr_value in collected_attrs
                    if isinstance(attr_value, Hashable)
                )
                compile_key = (str(type(self).__mro__),) + tuple(collected_attrs)
            setattr(self, "_KeyedCompileMixin_compile_key", compile_key)  # noqa: B010

        return compile_key


def _compile_options_key(options):
    if options is None:
        return None
    options = _as_options_tuple(options)
    return tuple((type(option), option.value) for option in options)


def _option_value(options, option_type):
    for option in _as_options_tuple(options):
        if isinstance(option, option_type):
            return option.value
    return None


def _has_option_value(options, option_type, option_value):
    for option in _as_options_tuple(options):
        if isinstance(option, option_type) and option.value == option_value:
            return True
    return False


def _needs_sm12x_ptx_check(options):
    # Arch-specific SM12x targets share the same cluster-TMA restriction.
    return _has_option_value(options, cute.GPUArch, "sm_120a") or _has_option_value(
        options, cute.GPUArch, "sm_121a"
    )


def _ptx_check_compile_options(options, dump_dir):
    options = _as_options_tuple(options)

    has_keep_ptx = _has_option_value(options, cute.KeepPTX, True)
    has_dump_dir = _option_value(options, DumpDir)
    extras = []
    if not has_keep_ptx:
        extras.append(cute.KeepPTX(True))
    if has_dump_dir:
        dump_dir = _option_value(options, DumpDir)
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
    else:
        extras.append(DumpDir(dump_dir))
    return options + tuple(extras)


def _read_ptx_text(ptx_artifact):
    if isinstance(ptx_artifact, str) and os.path.exists(ptx_artifact):
        with open(ptx_artifact, "r", encoding="utf-8") as f:
            return f.read()
    return ptx_artifact


def _sm12x_ptx_check(compiled_fn):
    ptx = _read_ptx_text(getattr(compiled_fn, "__ptx__", None))
    if not ptx:
        raise RuntimeError("Unable to inspect generated PTX for the SM12x GDN kernel")
    if _TMA_CLUSTER_LOAD in ptx:
        raise RuntimeError(
            "SM12x GDN kernel compilation produced unsupported cluster-scoped TMA loads. "
            "Install the CUDA 13 CUTLASS DSL compiler with "
            "`pip install --upgrade --force-reinstall 'nvidia-cutlass-dsl[cu13]'`. "
            "See https://github.com/NVIDIA/cutlass/issues/3170."
        )


def _ptx_check_stamp(cache_dir, func, cache_key):
    try:
        key_parts = tuple(repr(part) for part in cache_key)
        if any(" at 0x" in part for part in key_parts):
            return None, "unstable key"

        parts = ["gdn-ptxcheck-v1", cutlass.__version__]
        for distribution in (
            "nvidia-cutlass-dsl",
            "nvidia-cutlass-dsl-libs-base",
            "nvidia-cutlass-dsl-libs-core",
            "nvidia-cutlass-dsl-libs-cu12",
            "nvidia-cutlass-dsl-libs-cu13",
        ):
            try:
                version = metadata.version(distribution)
            except metadata.PackageNotFoundError:
                continue
            parts.append(f"{distribution}={version}")
        parts.extend(key_parts)
        for path in (inspect.getfile(type(func)), __file__):
            with open(path, "rb") as source:
                parts.append(hashlib.sha256(source.read()).hexdigest())
    except OSError:
        return None, "key unavailable"

    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return os.path.join(cache_dir, "gdn_ptx_check", f"{digest}.ok"), None


def _ptx_check_stamp_exists(path):
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


def _write_ptx_check_stamp(path):
    stamp_dir = os.path.dirname(path)
    try:
        os.makedirs(stamp_dir, mode=0o700, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(dir=stamp_dir)
        try:
            os.close(fd)
            os.replace(temp_path, path)
        except OSError:
            with suppress(OSError):
                os.unlink(temp_path)
            raise
    except OSError:
        return False
    return True


def cached_compile(func, *args, compile_options=None, **kwargs):
    cache_key = (func._get_compile_key(), _compile_options_key(compile_options))
    compiled_fn = _in_mem_compile_cache.get(cache_key)

    if compiled_fn is None:
        _needs_ptx_check = _needs_sm12x_ptx_check(compile_options)
        if not _needs_ptx_check:
            compiled_fn = cute.compile[compile_options](func, *args, **kwargs)
        else:
            cache_dir = None
            if os.environ.get("SGLANG_GDN_DSL_PERSIST") == "1":
                cache_dir = os.environ.get("CUTE_DSL_CACHE_DIR")
            stamp_path, reason = (
                _ptx_check_stamp(cache_dir, func, cache_key)
                if cache_dir
                else (None, None)
            )
            if stamp_path and _ptx_check_stamp_exists(stamp_path):
                print(
                    f"[gdn-dsl-persist] {type(func).__name__}: "
                    "stamp hit, plain compile",
                    file=sys.stderr,
                    flush=True,
                )
                compiled_fn = cute.compile[compile_options](func, *args, **kwargs)
            else:
                failure = "compile failed"
                try:
                    with tempfile.TemporaryDirectory(
                        prefix="cutedsl_ptx_check_"
                    ) as tempdir:
                        compile_options = _ptx_check_compile_options(
                            compile_options, tempdir
                        )
                        compiled_fn = cute.compile[compile_options](
                            func, *args, **kwargs
                        )
                        failure = "check failed"
                        _sm12x_ptx_check(compiled_fn)
                        failure = "temp cleanup failed"
                    failure = None
                    if stamp_path and not _write_ptx_check_stamp(stamp_path):
                        reason = "stamp write failed"
                finally:
                    if cache_dir:
                        reason = failure or reason
                        message = (
                            f"checked compile, no stamp ({reason})"
                            if reason
                            else "checked compile, stamp written"
                        )
                        print(
                            f"[gdn-dsl-persist] {type(func).__name__}: {message}",
                            file=sys.stderr,
                            flush=True,
                        )

        _in_mem_compile_cache[cache_key] = compiled_fn

    return compiled_fn
