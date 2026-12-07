# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""In-prologue L-OEA + Q14 batch consensus hook (from hb-c1-dynk).

Activated only when SGLANG_LOEA_PRESET is set (e.g. L4_guard_k6_k3_cons).
Requires flashinfer-vtoea with the 03-vtoea-h47-batch-consensus CUDA prologue.
For requests beyond SGLANG_LOEA_MAX_BS (e.g. concurrent c>=2 on CONC=4/8),
delegates transparently to the original oea_prologue.call_kwargs.
"""
from __future__ import annotations

from contextvars import ContextVar
import os
from pathlib import Path
import threading

REPO_ROOT = Path(__file__).resolve().parent


def build_loea_cells_host(
    preset_name: str,
    config_path: str | Path | None = None,
) -> list[list[int]]:
    from sglang.srt.layers.moe import dynk_router as dr

    cfg = Path(config_path) if config_path else (REPO_ROOT / "policies/dynk_schedules.json")
    if preset_name == "prod_p2":
        return [[0, 2] for _ in range(48)]
    if preset_name.startswith("oea_k") and preset_name[5:].isdigit():
        k0 = int(preset_name[5:])
        assert 0 <= k0 <= 9
        return [[k0, 2] for _ in range(48)]

    specs = dr.load_schedule_preset(cfg, preset_name)
    cells: list[list[int]] = []
    for l, sp in enumerate(specs):
        if not sp.enabled:
            cells.append([0, int(sp.min_rows)])
        else:
            if sp.is_moe_skip or sp.causal or sp.renorm or sp.p > 0.0 or sp.k_min != sp.k_max:
                raise ValueError(
                    f"Preset {preset_name!r} layer {l} requires full DynOEA kernel, not in-prologue L-OEA"
                )
            k0 = int(sp.k_min)
            assert 1 <= k0 <= 9
            if sp.theta_shared > 0.0:
                theta_q14 = int(round(sp.theta_shared * 16384.0))
                assert 0 < theta_q14 <= 32767
                word0 = k0 | (theta_q14 << 16)
                word1 = int(sp.min_rows) | (int(sp.min_cnt) << 16)
                cells.append([word0, word1])
            else:
                cells.append([k0, int(sp.min_rows)])
    return cells


def _apply_cell_overrides(
    base_cells: list[list[int]],
    k0_outer_raw: str,
    k0_attn_raw: str,
    k0_inner_raw: str,
    theta_raw: str,
    min_cnt_raw: str,
) -> list[list[int]]:
    if not (k0_outer_raw or k0_attn_raw or k0_inner_raw or theta_raw or min_cnt_raw):
        return base_cells
    k0_outer_ov = int(k0_outer_raw) if k0_outer_raw else None
    k0_attn_ov = int(k0_attn_raw) if k0_attn_raw else None
    k0_inner_ov = int(k0_inner_raw) if k0_inner_raw else None
    theta_override = float(theta_raw) if theta_raw else None
    min_cnt_override = int(min_cnt_raw) if min_cnt_raw else None
    patched_cells: list[list[int]] = []
    for lid, (word0, word1) in enumerate(base_cells):
        k0 = word0 & 0xFFFF
        theta_q14 = (word0 >> 16) & 0xFFFF
        min_rows = word1 & 0xFFFF
        min_cnt = (word1 >> 16) & 0xFFFF
        if theta_q14 > 0:
            if k0_inner_ov is not None:
                assert 1 <= k0_inner_ov <= 9
                k0 = k0_inner_ov
            if theta_override is not None:
                theta_q14 = int(round(theta_override * 16384.0)) if theta_override > 0.0 else 0
                assert 0 <= theta_q14 <= 32767
            if min_cnt_override is not None:
                assert 0 <= min_cnt_override <= 64
                min_cnt = min_cnt_override
        elif lid <= 2 or lid >= 44:
            if k0_outer_ov is not None:
                assert 1 <= k0_outer_ov <= 9
                k0 = k0_outer_ov
        else:
            if k0_attn_ov is not None:
                assert 1 <= k0_attn_ov <= 9
                k0 = k0_attn_ov
        new_w0 = k0 | (theta_q14 << 16) if theta_q14 > 0 else k0
        new_w1 = min_rows | (min_cnt << 16) if theta_q14 > 0 else min_rows
        patched_cells.append([new_w0, new_w1])
    return patched_cells


_GET_CELL_FN = None


def get_loea_k0(num_rows: int, device=None):
    """Return per-layer int32[2] Q14 L-OEA cell tensor for the active layer/batch, or None."""
    fn = _GET_CELL_FN
    if fn is None:
        return None
    return fn(num_rows, device=device)


def install() -> None:
    global _GET_CELL_FN
    preset = os.environ.get("SGLANG_LOEA_PRESET", "").strip()
    if not preset:
        return

    import torch
    from sglang.srt.layers.moe import oea_prologue
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc_mod
    from sglang.srt.models import qwen4_exp as q4_mod

    if getattr(oea_prologue, "_hb_loea_installed", False):
        return

    # Guarantee lowm_moe_compat wraps _run_flashinfer_cutlass INSIDE loea_compat's outer wrapper
    # regardless of lazy-import order so _LAYER_ID is always set before oea_prologue.call_kwargs().
    _want_lowm = (
        os.environ.get("SGLANG_SM120_LOWM_MOE", "0").lower() in ("1", "true", "yes", "on")
        or os.environ.get("SGLANG_EXPERT_TIER_MOE_OPT", "0").lower() in ("1", "true", "yes", "on")
    )
    if _want_lowm and not getattr(fc_mod, "_hb_lowm_moe_installed", False):
        import importlib.util

        _lm_path = REPO_ROOT / "lowm_moe_compat.py"
        if _lm_path.is_file():
            _lmspec = importlib.util.spec_from_file_location("_flash_next_lowm_moe_compat", _lm_path)
            _lmmod = importlib.util.module_from_spec(_lmspec)
            _lmspec.loader.exec_module(_lmmod)
            _lmmod.install()

    if (
        os.environ.get("SGLANG_SM120_SUB4BIT_MOE", "0").lower() in ("1", "true", "yes", "on")
        and not getattr(fc_mod, "_hb_sub4bit_moe_installed", False)
    ):
        import importlib.util

        _s4_path = REPO_ROOT / "lowbit_moe_compat.py"
        if _s4_path.is_file():
            _s4spec = importlib.util.spec_from_file_location("_flash_next_lowbit_moe_compat", _s4_path)
            _s4mod = importlib.util.module_from_spec(_s4spec)
            _s4spec.loader.exec_module(_s4mod)
            _s4mod.install()

    config_path = os.environ.get("SGLANG_LOEA_CONFIG", str(REPO_ROOT / "policies/dynk_schedules.json"))
    allowed_widths = frozenset(
        int(x) for x in os.environ.get("SGLANG_LOEA_WIDTHS", "8,16").split(",") if x.strip()
    )
    max_bs = int(os.environ.get("SGLANG_LOEA_MAX_BS", "1"))
    batch_min_bs = max(2, int(os.environ.get("SGLANG_LOEA_BATCH_MIN_BS", "2") or "2"))
    batch_min_rows = int(os.environ.get("SGLANG_LOEA_BATCH_MIN_ROWS", "8"))
    batch_max_rows = int(os.environ.get("SGLANG_LOEA_BATCH_MAX_ROWS", "32"))
    batch_preset = os.environ.get("SGLANG_LOEA_BATCH_PRESET", "").strip()
    batch_k0_outer_raw = os.environ.get("SGLANG_LOEA_BATCH_K0_OUTER", "").strip()
    batch_k0_attn_raw = os.environ.get("SGLANG_LOEA_BATCH_K0_ATTN", "").strip()
    batch_k0_inner_raw = os.environ.get("SGLANG_LOEA_BATCH_K0_INNER", "").strip()
    batch_theta_raw = os.environ.get("SGLANG_LOEA_BATCH_THETA", "").strip()
    batch_min_cnt_raw = os.environ.get("SGLANG_LOEA_BATCH_MIN_CNT", "").strip()

    hi_min_rows = int(os.environ.get("SGLANG_LOEA_HI_MIN_ROWS", "0") or "0")
    hi_preset = os.environ.get("SGLANG_LOEA_HI_PRESET", "").strip()
    hi_k0_outer_raw = os.environ.get("SGLANG_LOEA_HI_K0_OUTER", "").strip()
    hi_k0_attn_raw = os.environ.get("SGLANG_LOEA_HI_K0_ATTN", "").strip()
    hi_k0_inner_raw = os.environ.get("SGLANG_LOEA_HI_K0_INNER", "").strip()
    hi_theta_raw = os.environ.get("SGLANG_LOEA_HI_THETA", "").strip()
    hi_min_cnt_raw = os.environ.get("SGLANG_LOEA_HI_MIN_CNT", "").strip()

    tier_active = int(os.environ.get("SGLANG_EXPERT_TIER_K", "0") or "0") > 0

    init_cells = build_loea_cells_host(preset, config_path)
    init_batch_cells = _apply_cell_overrides(
        build_loea_cells_host(batch_preset or preset, config_path),
        batch_k0_outer_raw,
        batch_k0_attn_raw,
        batch_k0_inner_raw,
        batch_theta_raw,
        batch_min_cnt_raw,
    )
    if hi_min_rows > 0:
        init_hi_cells = _apply_cell_overrides(
            build_loea_cells_host(hi_preset or batch_preset or preset, config_path),
            hi_k0_outer_raw,
            hi_k0_attn_raw,
            hi_k0_inner_raw,
            hi_theta_raw,
            hi_min_cnt_raw,
        )
    else:
        init_hi_cells = None

    print(
        f"[hb-loea-h47] installing in-prologue L-OEA hook: preset={preset} "
        f"widths={sorted(allowed_widths)} max_bs={max_bs} "
        f"batch_min_bs={batch_min_bs} batch_rows=[{batch_min_rows},{batch_max_rows}] "
        f"batch_preset={batch_preset or preset} "
        f"batch_overrides=(outer={batch_k0_outer_raw or '-'},attn={batch_k0_attn_raw or '-'},"
        f"inner={batch_k0_inner_raw or '-'},theta={batch_theta_raw or '-'},min_cnt={batch_min_cnt_raw or '-'}) "
        f"hi_min_rows={hi_min_rows} hi_overrides=(outer={hi_k0_outer_raw or '-'},attn={hi_k0_attn_raw or '-'},"
        f"inner={hi_k0_inner_raw or '-'},theta={hi_theta_raw or '-'},min_cnt={hi_min_cnt_raw or '-'}) "
        f"tier_active={int(tier_active)}",
        flush=True,
    )

    _CTX: ContextVar = ContextVar("hb_loea_ctx", default=None)
    _LAYER_ID: ContextVar = ContextVar("hb_loea_layer", default=None)
    _STATE: dict = {}
    _LOCK = threading.RLock()
    _LOGGED_SHAPES: set = set()

    def _get_state(device: torch.device):
        dev = torch.device(device)
        st = _STATE.get(dev)
        if st is not None:
            return st
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("hb-loea-h47 cells not pre-allocated before CUDA graph capture")
        with _LOCK:
            if dev not in _STATE:
                cells = torch.tensor(init_cells, dtype=torch.int32, device=dev).contiguous()
                batch_cells = torch.tensor(init_batch_cells, dtype=torch.int32, device=dev).contiguous()
                hi_cells = (
                    torch.tensor(init_hi_cells, dtype=torch.int32, device=dev).contiguous()
                    if init_hi_cells is not None
                    else None
                )
                _STATE[dev] = dict(cells=cells, batch_cells=batch_cells, hi_cells=hi_cells, preset=preset)
        return _STATE[dev]

    orig_q4_forward = q4_mod.Qwen4ExpForConditionalGeneration.forward

    def _wrapped_q4_forward(self, *args, **kwargs):
        forward_batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
        if forward_batch is None:
            return orig_q4_forward(self, *args, **kwargs)
        is_verify = forward_batch.forward_mode.is_target_verify()
        width = forward_batch.spec_info.draft_token_num if (is_verify and forward_batch.spec_info is not None) else 0
        tok = _CTX.set((is_verify, width, forward_batch.batch_size))
        try:
            return orig_q4_forward(self, *args, **kwargs)
        finally:
            _CTX.reset(tok)

    q4_mod.Qwen4ExpForConditionalGeneration.forward = _wrapped_q4_forward

    orig_run_fc = fc_mod._run_flashinfer_cutlass

    def _wrapped_run_fc(
        *,
        dispatch_output,
        quant_info,
        runner_config,
        output=None,
        enable_alltoall=False,
    ):
        topk_ids = dispatch_output.topk_output.topk_ids
        if not _STATE and topk_ids.is_cuda and not torch.cuda.is_current_stream_capturing():
            _get_state(topk_ids.device)
        lid = getattr(runner_config, "layer_id", None)
        tok = _LAYER_ID.set(lid)
        try:
            return orig_run_fc(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )
        finally:
            _LAYER_ID.reset(tok)

    fc_mod._run_flashinfer_cutlass = _wrapped_run_fc

    def _resolve_cell(num_rows: int, *, device=None):
        ctx = _CTX.get()
        lid = _LAYER_ID.get()
        if ctx is not None and lid is not None and 0 <= lid < 48:
            is_verify, width, bs = ctx
            if is_verify and bs <= max_bs and num_rows >= 2:
                bs1_ok = (bs == 1 and width in allowed_widths)
                batch_ok = (bs >= batch_min_bs and batch_min_rows <= num_rows <= batch_max_rows)
                bs_low_fallback = (
                    not tier_active
                    and 2 <= bs < batch_min_bs
                    and batch_min_rows <= num_rows <= batch_max_rows
                )
                if bs1_ok or batch_ok or bs_low_fallback:
                    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
                    st = _get_state(dev)
                    use_hi = (bs >= batch_min_bs and hi_min_rows > 0 and num_rows >= hi_min_rows and st["hi_cells"] is not None)
                    if bs == 1 or bs_low_fallback:
                        cell_tbl = st["cells"]
                        cell_host = init_cells[lid]
                        bucket_tag = "bs1" if bs == 1 else "lowbs_base"
                    elif use_hi:
                        cell_tbl = st["hi_cells"]
                        cell_host = init_hi_cells[lid]
                        bucket_tag = "hi"
                    else:
                        cell_tbl = st["batch_cells"]
                        cell_host = init_batch_cells[lid]
                        bucket_tag = "batch"
                    capturing = torch.cuda.is_current_stream_capturing() if dev.type == "cuda" else False
                    shape_key = (bs, width, num_rows, capturing, bucket_tag)
                    if lid == 4 and shape_key not in _LOGGED_SHAPES:
                        _LOGGED_SHAPES.add(shape_key)
                        print(
                            f"[hb-loea-h47] active: preset={st['preset']} bucket={bucket_tag} bs={bs} width={width} "
                            f"M={num_rows} capturing={capturing} layer={lid} cell={cell_host}",
                            flush=True,
                        )
                    return cell_tbl[lid]
        return None

    _GET_CELL_FN = _resolve_cell

    orig_call_kwargs = oea_prologue.call_kwargs

    def _wrapped_call_kwargs(num_rows, *, device=None):
        if tier_active:
            # Expert-tier path applies Q14 L-OEA via lowm_moe_compat -> route_only before decide();
            # never forward oea_k0 to flashinfer-vt cutlass_fused_moe.
            return {}
        cell = _resolve_cell(num_rows, device=device)
        if cell is not None:
            return {"oea_k0": cell}
        return orig_call_kwargs(num_rows, device=device)

    oea_prologue.call_kwargs = _wrapped_call_kwargs
    oea_prologue._hb_loea_installed = True
    oea_prologue._hb_loea_get_cell = _resolve_cell


def install_lazy() -> None:
    """Validate L-OEA env eagerly; defer torch/sglang hook until qwen4_exp imports."""
    preset = os.environ.get("SGLANG_LOEA_PRESET", "").strip()
    if not preset:
        return
    import sys

    config_path = os.environ.get("SGLANG_LOEA_CONFIG", str(REPO_ROOT / "policies/dynk_schedules.json"))
    _ = [int(x) for x in os.environ.get("SGLANG_LOEA_WIDTHS", "8,16").split(",") if x.strip()]
    _ = int(os.environ.get("SGLANG_LOEA_MAX_BS", "1"))
    if not (preset == "prod_p2" or (preset.startswith("oea_k") and preset[5:].isdigit())):
        if not Path(config_path).is_file():
            raise FileNotFoundError(f"SGLANG_LOEA_CONFIG not found: {config_path}")

    if "sglang.srt.models.qwen4_exp" in sys.modules:
        install()
        return

    if any(getattr(f, "_flash_next_loea_hook", False) for f in sys.meta_path):
        return

    class _LoeaCompatLoader:
        def __init__(self, orig_loader):
            self._orig = orig_loader

        def create_module(self, spec):
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module):
            self._orig.exec_module(module)
            install()

        def __getattr__(self, name):
            return getattr(self._orig, name)

    class _LoeaCompatFinder:
        _flash_next_loea_hook = True

        def find_spec(self, fullname, path, target=None):
            if fullname != "sglang.srt.models.qwen4_exp":
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1:]:
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _LoeaCompatLoader(spec.loader)
                        return spec
            return None

    sys.meta_path.insert(0, _LoeaCompatFinder())
