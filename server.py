# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Serve from this source tree, including compatibility in spawned schedulers."""
import importlib.util
import os
from pathlib import Path
import sys


def _take_admin_key(argv, environ):
    key = environ.pop("FLASH_NEXT_ADMIN_API_KEY", None)
    if key is None:
        return
    if not key:
        print("[server] FLASH_NEXT_ADMIN_API_KEY must not be empty", file=sys.stderr)
        sys.exit(2)
    argv.append("--admin-api-key=" + key)


if __name__ == "__main__":
    _take_admin_key(sys.argv, os.environ)


_prefork_started = False
if (
    __name__ == "__main__"
    and os.environ.get("SGLANG_FAST_FRONT") == "1"
    and os.environ.get("SGLANG_PREFORK_SCHEDULER", "1") != "0"
):
    try:  # Pre-fork single-threaded scheduler worker BEFORE torch/threads exist.
        _pf_spec = importlib.util.spec_from_file_location(
            "_sglang_prefork_scheduler",
            Path(__file__).resolve().parent
            / "python/sglang/srt/entrypoints/_prefork_scheduler.py",
        )
        _pf_mod = importlib.util.module_from_spec(_pf_spec)
        sys.modules["_sglang_prefork_scheduler"] = _pf_mod
        _pf_spec.loader.exec_module(_pf_mod)
        _prefork_started = bool(
            _pf_mod.maybe_prefork(sys.argv, str(Path(__file__).resolve().parent))
        )
    except Exception as _pf_exc:
        print(f"[prefork-sched] not started: {type(_pf_exc).__name__}", file=sys.stderr)


_use_inproc_ple = (
    _prefork_started
    and os.environ.get("SGLANG_FAST_FRONT") == "1"
    and os.environ.get("SGLANG_PLE_INPROC_EARLY", "1").strip().lower()
    not in ("0", "false", "no", "off")
)

if (
    __name__ == "__main__"
    and not _use_inproc_ple
    and os.environ.get("SGLANG_PLE_EARLY_READ") == "1"
    and os.environ.get("SGLANG_PLE_Q4", "0").strip().lower() not in ("1", "true", "yes", "on")
):
    try:  # Start the external PLE early reader fallback when in-proc is off
        _pe_spec = importlib.util.spec_from_file_location(
            "sglang_ple_early_reader",
            Path(__file__).resolve().parent / "python/sglang/srt/model_loader/ple_early_reader.py")
        _pe_mod = importlib.util.module_from_spec(_pe_spec)
        _pe_spec.loader.exec_module(_pe_mod)
        _pe_mod.start_from_launcher(sys.argv)
    except Exception as _pe_exc:
        print(f"[ple-early] not started: {type(_pe_exc).__name__}", file=sys.stderr)


# With SGLANG_IMPORT_GC_OFF=1 the cyclic GC stays off while this process imports
# (~2,000 passes, ~1.5 s per process). Back on: the launcher after it spawns the scheduler, the
# scheduler at target load begin (after a freeze), the detokenizer at start, and every process
# after SGLANG_IMPORT_GC_OFF_MAX_S seconds (default 300) whatever happens.
if __name__ in ("__main__", "__mp_main__") and os.environ.get("SGLANG_IMPORT_GC_OFF", "0") == "1":
    import gc
    import threading

    gc.disable()
    _gc_back = threading.Timer(float(os.environ.get("SGLANG_IMPORT_GC_OFF_MAX_S", "300")), gc.enable)
    _gc_back.daemon = True
    _gc_back.start()

# Multiprocessing imports the original entry as __mp_main__ in each scheduler.
# Tokenization and the public API are unchanged; there is no ID-only entry shim.
if __name__ in ("__main__", "__mp_main__") and os.environ.get("SGLANG_TACTIC_ROWS", "0") != "0":
    _spec = importlib.util.spec_from_file_location(
        "_flash_next_tr_compat", Path(__file__).resolve().with_name("tr_compat.py"))
    _compat = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_compat)
    if os.environ.get("SGLANG_FAST_FRONT") == "1" and hasattr(_compat, "install_lazy"):
        _compat.install_lazy()
    else:
        _compat.install()

if __name__ in ("__main__", "__mp_main__") and (
    os.environ.get("SGLANG_SM120_LOWM_MOE", "0").lower() in ("1", "true", "yes", "on")
    or os.environ.get("SGLANG_EXPERT_TIER_MOE_OPT", "0").lower() in ("1", "true", "yes", "on")
):
    _lmspec = importlib.util.spec_from_file_location(
        "_flash_next_lowm_moe_compat", Path(__file__).resolve().with_name("lowm_moe_compat.py"))
    _lmcompat = importlib.util.module_from_spec(_lmspec)
    _lmspec.loader.exec_module(_lmcompat)
    if os.environ.get("SGLANG_FAST_FRONT") == "1":
        _lmcompat.install_lazy()
    else:
        _lmcompat.install()

if __name__ in ("__main__", "__mp_main__") and os.environ.get("SGLANG_SM120_SUB4BIT_MOE", "0").lower() in ("1", "true", "yes", "on"):
    _s4spec = importlib.util.spec_from_file_location(
        "_flash_next_lowbit_moe_compat", Path(__file__).resolve().with_name("lowbit_moe_compat.py"))
    _s4compat = importlib.util.module_from_spec(_s4spec)
    _s4spec.loader.exec_module(_s4compat)
    if os.environ.get("SGLANG_FAST_FRONT") == "1":
        _s4compat.install_lazy()
    else:
        _s4compat.install()

if __name__ in ("__main__", "__mp_main__") and os.environ.get("SGLANG_LOEA_PRESET", "").strip():
    _lspec = importlib.util.spec_from_file_location(
        "_flash_next_loea_compat", Path(__file__).resolve().with_name("loea_compat.py"))
    _lcompat = importlib.util.module_from_spec(_lspec)
    _lspec.loader.exec_module(_lcompat)
    if os.environ.get("SGLANG_FAST_FRONT") == "1":
        _lcompat.install_lazy()
    else:
        _lcompat.install()

if __name__ == "__main__":
    from sglang.cli.main import main
    sys.argv[0] = "sglang"
    sys.exit(main())
