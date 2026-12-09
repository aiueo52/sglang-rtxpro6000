# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Clean single-threaded pre-fork worker for the single-rank scheduler process.

Started from ``server.py`` BEFORE importing torch/sglang or spawning any threads
so the OS fork is 100% single-threaded and CUDA-free. While the launcher parses
arguments and resolves server_args (~2.0 s), the pre-forked child imports
``torch``, ``sglang.srt.managers.scheduler``, and (when detected from
``--model-path/config.json``) ``qwen4_exp`` in parallel.

When ``Engine._launch_scheduler_processes`` is ready to spawn rank 0, it hands
over ``(env_updates, args)`` plus the ``pipe_writer`` fd over an AF_UNIX
socketpair (``SCM_RIGHTS``), hiding the entire ~2.0 s scheduler import latency.

Kill switch: ``SGLANG_PREFORK_SCHEDULER=0`` (only active when
``SGLANG_FAST_FRONT=1`` and single-rank TP=DP=PP=nnodes=1).
"""

from __future__ import annotations

import array
import atexit
import ctypes
import gc
import importlib.util
import json
import os
from pathlib import Path
import pickle
import signal
import socket
import struct
import sys
import threading
import time
from typing import Any, Dict, Optional, Sequence, Tuple


_PR_SET_PDEATHSIG = 1

# Parent-side state (populated only in the parent process after maybe_prefork).
_STATE: Optional[Dict[str, Any]] = None


def _get_arg_value(argv: Sequence[str], names: Tuple[str, ...]) -> Optional[str]:
    for i, arg in enumerate(argv[1:], 1):
        if arg in names:
            return argv[i + 1] if i + 1 < len(argv) else None
        for name in names:
            prefix = name + "="
            if arg.startswith(prefix):
                return arg[len(prefix) :]
    return None


def _has_flag(argv: Sequence[str], names: Tuple[str, ...]) -> bool:
    for arg in argv[1:]:
        if arg in names:
            return True
    return False


def _int_arg_gt1(argv: Sequence[str], names: Tuple[str, ...]) -> bool:
    val = _get_arg_value(argv, names)
    if val is None:
        return False
    try:
        return int(val) > 1
    except ValueError:
        return True


def _eligible_argv(argv: Sequence[str]) -> bool:
    if len(argv) < 2:
        return False
    if _has_flag(argv, ("-h", "--help", "--version", "--enable-memory-saver")):
        return False
    # Must be launching a server (CLI `serve` or direct launch_server flags).
    if "serve" not in argv[1:3] and _get_arg_value(argv, ("--model-path", "--model")) is None:
        return False
    if _int_arg_gt1(argv, ("--tp", "--tp-size", "--tensor-parallel-size")):
        return False
    if _int_arg_gt1(argv, ("--dp", "--dp-size", "--data-parallel-size")):
        return False
    if _int_arg_gt1(argv, ("--pp", "--pp-size", "--pipeline-parallel-size")):
        return False
    if _int_arg_gt1(argv, ("--nnodes",)):
        return False
    return True


def _set_pdeathsig_sigkill(parent_pid: int) -> None:
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass
    if os.getppid() != parent_pid:
        os._exit(0)


def _install_compat_hooks(repo_dir: Path) -> None:
    """Mirror server.py's __mp_main__ compatibility hooks inside the prefork child."""
    fast_front = os.environ.get("SGLANG_FAST_FRONT") == "1"
    if os.environ.get("SGLANG_TACTIC_ROWS", "0") != "0":
        p = repo_dir / "tr_compat.py"
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_flash_next_tr_compat", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if fast_front:
                mod.install_lazy()
            else:
                mod.install()

    if os.environ.get("SGLANG_SM120_LOWM_MOE", "0").lower() in ("1", "true", "yes", "on") or os.environ.get("SGLANG_EXPERT_TIER_MOE_OPT", "0").lower() in ("1", "true", "yes", "on"):
        p = repo_dir / "lowm_moe_compat.py"
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_flash_next_lowm_moe_compat", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if fast_front:
                mod.install_lazy()
            else:
                mod.install()

    if os.environ.get("SGLANG_SM120_SUB4BIT_MOE", "0").lower() in ("1", "true", "yes", "on"):
        p = repo_dir / "lowbit_moe_compat.py"
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_flash_next_lowbit_moe_compat", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if fast_front:
                mod.install_lazy()
            else:
                mod.install()

    if os.environ.get("SGLANG_LOEA_PRESET", "").strip():
        p = repo_dir / "loea_compat.py"
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_flash_next_loea_compat", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if fast_front:
                mod.install_lazy()
            else:
                mod.install()


def _detect_preimport_models(argv: Sequence[str]) -> Tuple[str, ...]:
    model_path = _get_arg_value(argv, ("--model-path", "--model"))
    if not model_path:
        return ()
    cfg_path = Path(model_path) / "config.json"
    try:
        with cfg_path.open("rb") as f:
            cfg = json.loads(f.read(256 * 1024))
    except Exception:
        return ()
    archs = cfg.get("architectures") or ()
    mods = []
    if any("Qwen4Exp" in str(a) for a in archs):
        mods.append("sglang.srt.models.qwen4_exp")
        if os.environ.get("SGLANG_LOOPED_CKPT", "").strip() or int(
            os.environ.get("SGLANG_LOOPED_NUM_PASSES", "1") or "1"
        ) > 1:
            mods.append("sglang.srt.models.qwen4_exp_looped")
            mods.append("sglang.srt.models.qwen4_exp_looped_kernels")
        if _get_arg_value(argv, ("--speculative-algorithm",)) is not None:
            mods.append("sglang.srt.models.qwen4_exp_mtp")
    return tuple(mods)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("prefork control socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_payload_and_fd(sock: socket.socket) -> Tuple[bytes, int]:
    fds = array.array("i")
    msg, ancdata, _flags, _addr = sock.recvmsg(
        8, socket.CMSG_SPACE(array.array("i").itemsize)
    )
    if not msg:
        raise EOFError("prefork control socket closed")
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            fds.frombytes(
                cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)]
            )
    if len(fds) != 1:
        raise RuntimeError(f"expected 1 pipe fd via SCM_RIGHTS, got {len(fds)}")
    if len(msg) < 8:
        msg += _recv_exact(sock, 8 - len(msg))
    (length,) = struct.unpack("<Q", msg[:8])
    payload = _recv_exact(sock, length)
    return payload, int(fds[0])


def _send_payload_and_fd(sock: socket.socket, payload: bytes, fd: int) -> None:
    header = struct.pack("<Q", len(payload))
    sock.sendmsg(
        [header],
        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))],
    )
    sock.sendall(payload)


def _child_main(child_sock: socket.socket, parent_pid: int, argv: Sequence[str], repo_dir: Path) -> None:
    _set_pdeathsig_sigkill(parent_pid)
    os.environ["SGLANG_PREFORK_CHILD"] = "1"
    os.environ["SGLANG_FRONT_T0"] = repr(time.perf_counter())

    # Match server.py's import-time GC suppression for the scheduler process.
    if os.environ.get("SGLANG_IMPORT_GC_OFF", "0") == "1":
        gc.disable()
        _gc_back = threading.Timer(
            float(os.environ.get("SGLANG_IMPORT_GC_OFF_MAX_S", "300")), gc.enable
        )
        _gc_back.daemon = True
        _gc_back.start()

    # Standard safe runtime defaults before importing CUDA/torch modules.
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    if os.environ.get("TRTLLM_ENABLE_PDL", "1") != "0":
        os.environ.setdefault("TRTLLM_ENABLE_PDL", "1")
    os.environ.setdefault("CUTE_DSL_LOG_LEVEL", "30")
    os.environ.setdefault("CUTE_DSL_LOG_TO_CONSOLE", "1")

    _install_compat_hooks(repo_dir)

    # Pre-import scheduler (and target model module) in parallel with parent launcher!
    import sglang.srt.managers.scheduler as _sched_mod

    for mod_name in _detect_preimport_models(argv):
        try:
            __import__(mod_name)
        except Exception:
            pass

    if os.environ.get("SGLANG_FRONT_TIMING") == "1":
        try:
            from sglang._front_timing import front_phase

            front_phase("prefork_imports_done")
        except Exception:
            pass

    # Start in-process anon-mmap PLE early reader right after prefork imports finish
    # (~1.85s, before parent finishes server_args ~2.55s) so 16-thread page-cache
    # preadv (~1.7s warm) finishes before model init with zero import-time contention.
    if (
        os.environ.get("SGLANG_FAST_FRONT") == "1"
        and os.environ.get("SGLANG_PLE_EARLY_READ") == "1"
        and os.environ.get("SGLANG_PLE_INPROC_EARLY", "1").strip().lower()
        not in ("0", "false", "no", "off")
        and os.environ.get("SGLANG_PLE_Q4", "0").strip().lower()
        not in ("1", "true", "yes", "on")
        and "SGLANG_PLE_EARLY_DIR" not in os.environ
    ):
        try:
            _ple_path = repo_dir / "python/sglang/srt/model_loader/ple_early_reader.py"
            if _ple_path.is_file():
                _ple_spec = importlib.util.spec_from_file_location(
                    "_sglang_inproc_ple", _ple_path
                )
                _ple_mod = importlib.util.module_from_spec(_ple_spec)
                sys.modules["_sglang_inproc_ple"] = _ple_mod
                _ple_spec.loader.exec_module(_ple_mod)
                _ple_mod.start_inproc_from_prefork(argv, os.environ)
        except Exception as _ple_exc:
            print(
                f"[ple-early] in-proc reader start failed: {type(_ple_exc).__name__}",
                file=sys.stderr,
            )

    # Wait for parent to hand over resolved ServerArgs, PortArgs, and pipe_writer fd.
    try:
        raw_payload, pipe_fd = _recv_payload_and_fd(child_sock)
    except EOFError:
        child_sock.close()
        os._exit(0)
    finally:
        try:
            child_sock.close()
        except OSError:
            pass

    env_updates, args_tuple = pickle.loads(raw_payload)
    for k, v in env_updates.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    # Apply gc_threshold and ulimit if configured by parent.
    server_args = args_tuple[0]
    gc_threshold = getattr(server_args, "gc_threshold", None)
    if gc_threshold:
        try:
            gc.set_threshold(*gc_threshold)
        except Exception:
            pass

    from multiprocessing.connection import Connection

    pipe_writer = Connection(pipe_fd, readable=False, writable=True)
    _sched_mod.run_scheduler_process(*args_tuple, pipe_writer)
    sys.exit(0)


class _PreforkProcessHandle:
    """Duck-type compatible with multiprocessing.Process for Engine & SubprocessWatchdog."""

    def __init__(self, pid: int):
        self.pid: int = pid
        self.name: str = f"PreforkScheduler-{pid}"
        self._exitcode: Optional[int] = None

    def _poll(self) -> Optional[int]:
        if self._exitcode is not None:
            return self._exitcode
        try:
            wpid, status = os.waitpid(self.pid, os.WNOHANG)
        except ChildProcessError:
            self._exitcode = 0
            return self._exitcode
        if wpid == 0:
            return None
        if os.WIFEXITED(status):
            self._exitcode = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            self._exitcode = -os.WTERMSIG(status)
        else:
            self._exitcode = -1
        return self._exitcode

    @property
    def exitcode(self) -> Optional[int]:
        return self._poll()

    def is_alive(self) -> bool:
        return self._poll() is None

    def terminate(self) -> None:
        if self.is_alive():
            try:
                os.kill(self.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def kill(self) -> None:
        if self.is_alive():
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def join(self, timeout: Optional[float] = None) -> None:
        if self._poll() is not None:
            return
        deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
        while True:
            if self._poll() is not None:
                return
            if deadline is not None and time.monotonic() >= deadline:
                return
            time.sleep(0.01)


def _cleanup_unclaimed() -> None:
    global _STATE
    st = _STATE
    if st is None or st.get("claimed"):
        return
    _STATE = None
    sock = st.get("sock")
    pid = st.get("pid")
    if sock is not None:
        try:
            sock.close()
        except OSError:
            pass
    if pid is not None:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass


def maybe_prefork(argv: Sequence[str], repo_dir: str) -> bool:
    """Fork a clean single-threaded scheduler worker before torch/threads exist."""
    global _STATE
    if _STATE is not None:
        return False
    if os.environ.get("SGLANG_FAST_FRONT") != "1":
        return False
    if os.environ.get("SGLANG_PREFORK_SCHEDULER", "1") == "0":
        return False
    if os.environ.get("SGLANG_PREFORK_CHILD") == "1":
        return False
    if threading.active_count() != 1:
        return False
    if not _eligible_argv(argv):
        return False

    parent_pid = os.getpid()
    env_snapshot = dict(os.environ)
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        pid = os.fork()
    except OSError:
        parent_sock.close()
        child_sock.close()
        return False

    if pid == 0:
        parent_sock.close()
        try:
            _child_main(child_sock, parent_pid, list(argv), Path(repo_dir))
        except BaseException:
            import traceback

            traceback.print_exc(file=sys.stderr)
            os._exit(1)
        os._exit(0)

    child_sock.close()
    _STATE = {
        "pid": pid,
        "sock": parent_sock,
        "env_snapshot": env_snapshot,
        "claimed": False,
    }
    atexit.register(_cleanup_unclaimed)
    if os.environ.get("SGLANG_FRONT_TIMING") == "1":
        print(f"[prefork-sched] pre-forked scheduler pid={pid}", file=sys.stderr, flush=True)
    return True


def is_available() -> bool:
    st = _STATE
    if st is None or st.get("claimed"):
        return False
    pid = st["pid"]
    try:
        wpid, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        _cleanup_unclaimed()
        return False
    if wpid != 0:
        _cleanup_unclaimed()
        return False
    return True


def discard_preforked_scheduler() -> None:
    _cleanup_unclaimed()


def claim_preforked_scheduler(
    args_tuple: Tuple[Any, ...],
    pipe_writer: Any,
) -> Optional[_PreforkProcessHandle]:
    """Hand over resolved scheduler args and pipe_writer fd to the preforked worker."""
    global _STATE
    if not is_available():
        return None
    st = _STATE
    st["claimed"] = True
    _STATE = None
    sock: socket.socket = st["sock"]
    pid: int = st["pid"]
    snap: Dict[str, str] = st["env_snapshot"]

    # Forward all env vars added, changed, or deleted in parent since fork.
    env_updates: Dict[str, Optional[str]] = {}
    for k, v in os.environ.items():
        if snap.get(k) != v:
            env_updates[k] = v
    for k in snap:
        if k not in os.environ:
            env_updates[k] = None

    try:
        payload = pickle.dumps((env_updates, args_tuple), protocol=pickle.HIGHEST_PROTOCOL)
        _send_payload_and_fd(sock, payload, pipe_writer.fileno())
    except Exception:
        try:
            sock.close()
        except OSError:
            pass
        try:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        except OSError:
            pass
        return None
    finally:
        try:
            sock.close()
        except OSError:
            pass

    # Parent closes its copy of the write end so reader observes EOF if child dies.
    try:
        pipe_writer.close()
    except Exception:
        pass
    return _PreforkProcessHandle(pid)
