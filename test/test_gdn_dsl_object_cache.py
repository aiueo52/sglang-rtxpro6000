"""CPU tests for the plain CuTe DSL object cache in the FlashInfer overlays."""

import importlib.util
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest


OVERLAYS = Path(__file__).resolve().parents[1] / "flashinfer-overlays"
CACHE_FILE = Path("flashinfer/gdn_kernels/delta_rule_dsl/custom_compile_cache.py")
OBJECT = b"plain ELF object:"
TIMING = r"\d+\.\d{3}s"


class Option:
    def __init__(self, value):
        self.value = value


class GPUArch(Option):
    pass


class KeepPTX(Option):
    pass


class DumpDir(Option):
    pass


class Kernel:
    def _get_compile_key(self):
        return ("prefill", False)


@dataclass
class Tensor:
    shape: tuple = (64, 2, 128)
    element_type: str = "BFloat16"


@dataclass(frozen=True)
class Device:
    type: str
    index: int


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SGLANG_GDN_AOT", "1")
    monkeypatch.delenv("SGLANG_GDN_DSL_PERSIST", raising=False)
    monkeypatch.setenv("CUTE_DSL_CACHE_DIR", str(tmp_path))

    compile_api = MagicMock()
    compiled = SimpleNamespace(
        __ptx__="// valid PTX",
        dump_to_object=Mock(side_effect=lambda prefix: OBJECT + prefix.encode()),
    )
    compile_api.__getitem__.return_value.return_value = compiled
    loaded_function = Mock(name="loaded function")

    class BinaryModule:
        def __init__(self, path):
            self.data = Path(path).read_bytes()

        def __getattr__(self, prefix):
            if self.data != OBJECT + prefix.encode():
                raise ValueError("corrupt\nobject")
            return loaded_function

    def load_object(path, *, enable_tvm_ffi):
        assert enable_tvm_ffi is False
        return BinaryModule(path)

    load = Mock(side_effect=load_object)
    current_device = Mock(return_value=2)
    aot = SimpleNamespace(
        _environment_fingerprint=Mock(return_value="environment"),
        _cuda_fingerprint=Mock(return_value=((12, 0), "test device", 100)),
    )
    for name, attributes in (
        ("flashinfer", {}),
        ("flashinfer.gdn_kernels", {"gdn_aot_cache": aot}),
        ("flashinfer.gdn_kernels.delta_rule_dsl", {}),
        ("cutlass", {"__version__": "4.6.2"}),
        (
            "cutlass.cute",
            {"GPUArch": GPUArch, "KeepPTX": KeepPTX, "compile": compile_api},
        ),
        ("cutlass.runtime", {"load_module": load}),
        ("cutlass.base_dsl.compiler", {"DumpDir": DumpDir}),
        (
            "torch",
            {"device": Device, "cuda": SimpleNamespace(current_device=current_device)},
        ),
    ):
        package = ModuleType(name)
        package.__path__ = []
        package.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, package)

    spec = importlib.util.spec_from_file_location(
        "flashinfer.gdn_kernels.delta_rule_dsl.custom_compile_cache",
        OVERLAYS / "vt" / CACHE_FILE,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return SimpleNamespace(
        module=module,
        call=module.cached_compile,
        kernel=Kernel(),
        get_compile=compile_api.__getitem__,
        compile=compile_api.__getitem__.return_value,
        compiled=compiled,
        current_device=current_device,
        aot=aot,
        load=load,
        loaded_function=loaded_function,
        directory=tmp_path / "gdn_aot",
    )


def assert_log(line, pattern):
    assert re.fullmatch(r"\[gdn-aot\] " + pattern, line), line


@pytest.mark.parametrize(
    ("switch", "directory"),
    [(None, True), ("0", True), ("true", True), ("1", None), ("1", False)],
)
def test_disabled(cache, monkeypatch, capsys, tmp_path, switch, directory):
    if switch is None:
        monkeypatch.delenv("SGLANG_GDN_AOT")
    else:
        monkeypatch.setenv("SGLANG_GDN_AOT", switch)
    if directory is None:
        monkeypatch.delenv("CUTE_DSL_CACHE_DIR")
    elif not directory:
        monkeypatch.setenv("CUTE_DSL_CACHE_DIR", "")

    tensor = Tensor()
    assert cache.call(cache.kernel, tensor, length=64) is cache.compiled
    cache.get_compile.assert_called_once_with(None)
    cache.compile.assert_called_once_with(cache.kernel, tensor, length=64)
    cache.aot._environment_fingerprint.assert_not_called()
    cache.load.assert_not_called()
    cache.compiled.dump_to_object.assert_not_called()
    assert capsys.readouterr().err == ""
    assert list(tmp_path.iterdir()) == []


def test_store_and_hit(cache, capsys):
    result = cache.call(cache.kernel, Tensor(), 64, output=None, count=1)
    assert result is cache.compiled
    (path,) = cache.directory.iterdir()
    assert re.fullmatch(r"dsl-[0-9a-f]{64}\.o", path.name)
    digest = path.stem.removeprefix("dsl-")
    prefix = "gdn_dsl_" + digest[:24]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(cache.directory.stat().st_mode) == 0o700
    assert path.read_bytes() == OBJECT + prefix.encode()
    cache.compiled.dump_to_object.assert_called_once_with(prefix)
    cache.current_device.assert_called_once_with()
    cache.aot._cuda_fingerprint.assert_called_once_with(Device("cuda", 2))
    (verification,) = cache.load.call_args_list
    temp = Path(verification.args[0])
    assert temp.parent == path.parent and temp != path and not temp.exists()
    assert verification.kwargs == {"enable_tvm_ffi": False}
    assert_log(
        capsys.readouterr().err.strip(),
        rf"Kernel {digest[:12]}: miss, stored \(compile {TIMING}, export {TIMING}\)",
    )

    cache.module._in_mem_compile_cache.clear()
    cache.compile.reset_mock()
    cache.load.reset_mock()
    assert (
        cache.call(cache.kernel, Tensor((192, 4, 128)), 192, count=7, output=None)
        is cache.loaded_function
    )
    cache.compile.assert_not_called()
    cache.load.assert_called_once_with(str(path), enable_tvm_ffi=False)
    assert digest in cache.module._loaded_dsl_modules
    assert_log(
        capsys.readouterr().err.strip(), rf"Kernel {digest[:12]}: hit \(load {TIMING}\)"
    )

    cache.load.reset_mock()
    cache.aot._environment_fingerprint.reset_mock()
    result = cache.call(cache.kernel, Tensor(), 64, count=1, output=None)
    assert result is cache.loaded_function
    cache.load.assert_not_called()
    cache.aot._environment_fingerprint.assert_not_called()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "change",
    [
        "manual key",
        "options",
        "tensor dtype",
        "tensor rank",
        "optional tensor",
        "cuda",
        "environment",
    ],
)
def test_disk_key_changes(cache, change):
    def digest(manual_key=None, options=None, tensor=None, output=None):
        key = (
            manual_key or cache.kernel._get_compile_key(),
            cache.module._compile_options_key(options),
        )
        return cache.module._dsl_object_digest(
            cache.kernel, key, (tensor or Tensor(), 64), {"output": output}
        )

    original = digest()
    changes = {}
    if change == "manual key":
        changes["manual_key"] = ("prefill", True)
    elif change == "options":
        changes["options"] = GPUArch("sm_120a")
    elif change == "tensor dtype":
        changes["tensor"] = Tensor(element_type="Float16")
    elif change == "tensor rank":
        changes["tensor"] = Tensor((64, 256))
    elif change == "optional tensor":
        changes["output"] = Tensor()
    elif change == "cuda":
        cache.aot._cuda_fingerprint.return_value = ((12, 1), "test device", 100)
    elif change == "environment":
        cache.aot._environment_fingerprint.return_value = "new environment"
    assert digest(**changes) != original


def test_unavailable_tensor_rank_is_guarded(cache):
    class TensorWithoutShape:
        element_type = "Float32"

        @property
        def shape(self):
            raise NotImplementedError

        @property
        def rank(self):
            raise RuntimeError

    assert cache.call(cache.kernel, TensorWithoutShape()) is cache.compiled
    assert len(list(cache.directory.iterdir())) == 1


@pytest.mark.parametrize("failure", ["unstable key", "environment fingerprint"])
def test_key_failure_falls_back(cache, capsys, monkeypatch, failure):
    if failure == "unstable key":
        monkeypatch.setattr(cache.kernel, "_get_compile_key", lambda: (object(),))
        reason = "unstable in-memory cache key"
    else:
        reason = "fingerprint unavailable"
        cache.aot._environment_fingerprint.side_effect = RuntimeError(reason)

    assert cache.call(cache.kernel, Tensor()) is cache.compiled
    cache.compile.assert_called_once()
    assert_log(capsys.readouterr().err.strip(), rf"Kernel: fallback \({reason}\)")
    assert not cache.directory.exists()


@pytest.mark.parametrize("entry", ["corrupt", "directory", "symlink"])
def test_bad_object_falls_back(cache, capsys, entry):
    cache.call(cache.kernel, Tensor())
    (path,) = cache.directory.iterdir()
    good = path.read_bytes()
    path.unlink()
    if entry == "corrupt":
        path.write_bytes(b"corrupt")
        reason = "corrupt object"
    elif entry == "directory":
        path.mkdir()
        reason = "cached object is not a regular file"
    else:
        path.symlink_to(cache.directory.parent / "missing")
        reason = "cached object is not a regular file"

    cache.module._in_mem_compile_cache.clear()
    cache.compile.reset_mock()
    cache.load.reset_mock()
    capsys.readouterr()
    assert cache.call(cache.kernel, Tensor()) is cache.compiled
    cache.compile.assert_called_once()
    lines = capsys.readouterr().err.splitlines()
    assert_log(lines[0], rf"Kernel: fallback \({reason}\)")
    if entry != "corrupt":
        assert all(Path(call.args[0]) != path for call in cache.load.call_args_list)
    assert list(cache.directory.iterdir()) == [path]
    if entry == "directory":
        assert "miss, not stored" in lines[1]
    else:
        assert "miss, stored" in lines[1]
        assert not path.is_symlink()
        assert path.read_bytes() == good


@pytest.mark.parametrize("failure", ["dump", "reload", "lookup", "rename"])
def test_store_failure_returns_compiled_without_temp_files(
    cache, capsys, monkeypatch, failure
):
    error = RuntimeError(f"{failure}\nfailed")
    if failure == "dump":
        cache.compiled.dump_to_object.side_effect = error
    elif failure == "reload":
        cache.load.side_effect = error
    elif failure == "lookup":
        cache.load.side_effect = None
        cache.load.return_value = SimpleNamespace()
    else:
        monkeypatch.setattr(cache.module.os, "replace", Mock(side_effect=error))

    assert cache.call(cache.kernel, Tensor()) is cache.compiled
    reason = ".*has no attribute.*" if failure == "lookup" else f"{failure} failed"
    assert_log(
        capsys.readouterr().err.strip(),
        rf"Kernel [0-9a-f]{{12}}: miss, not stored \({reason}\)",
    )
    assert not cache.directory.exists() or list(cache.directory.iterdir()) == []


def test_sm12x_object_hit_bypasses_compile_and_ptx_stamp(cache, capsys, monkeypatch):
    monkeypatch.setenv("SGLANG_GDN_DSL_PERSIST", "1")
    options = GPUArch("sm_120a")
    assert cache.call(cache.kernel, Tensor(), compile_options=options) is cache.compiled
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "[gdn-dsl-persist] Kernel: checked compile, stamp written"
    assert "miss, stored" in lines[1]
    assert len(list((cache.directory.parent / "gdn_ptx_check").glob("*.ok"))) == 1

    cache.module._in_mem_compile_cache.clear()
    cache.compile.reset_mock()
    result = cache.call(cache.kernel, Tensor(), compile_options=options)
    assert result is cache.loaded_function
    cache.compile.assert_not_called()
    assert_log(
        capsys.readouterr().err.strip(), rf"Kernel [0-9a-f]{{12}}: hit \(load {TIMING}\)"
    )


@pytest.mark.parametrize("failure", ["compile", "PTX check"])
def test_compile_errors_propagate_without_object(cache, capsys, monkeypatch, failure):
    monkeypatch.setenv("SGLANG_GDN_DSL_PERSIST", "1")
    if failure == "compile":
        cache.compile.side_effect = RuntimeError("compile failed")
        message = "compile failed"
        diagnostic = "compile failed"
    else:
        cache.compiled.__ptx__ = cache.module._TMA_CLUSTER_LOAD
        message = "unsupported cluster-scoped TMA loads"
        diagnostic = "check failed"

    with pytest.raises(RuntimeError, match=message):
        cache.call(cache.kernel, Tensor(), compile_options=GPUArch("sm_120a"))
    cache.compiled.dump_to_object.assert_not_called()
    assert not cache.directory.exists()
    assert not cache.module._in_mem_compile_cache
    assert capsys.readouterr().err.splitlines() == [
        f"[gdn-dsl-persist] Kernel: checked compile, no stamp ({diagnostic})"
    ]


def test_overlay_copies_match():
    assert (OVERLAYS / "vt" / CACHE_FILE).read_bytes() == (
        OVERLAYS / "vtoea" / CACHE_FILE
    ).read_bytes()
