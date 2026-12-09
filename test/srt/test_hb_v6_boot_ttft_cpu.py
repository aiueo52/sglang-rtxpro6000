# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""100% CPU unit tests for Hyperburst v6 faster boot, TTFT, and PLE-Q4 AVX-512.

Covers all three tracks with zero GPU usage:
  - Track 1: In-proc 2 MiB THP PLE reader, plan cache, zero-copy dense cache mmap,
             HiCache THP populate, and lazy imports.
  - Track 2: Early prefill Token 0 copy & flush invariants, zero-sync HybridLinear
             SSM track metadata, VLM text-only roundtrip skip, O(1) ContextTokenSlots.
  - Track 3: Zen 5 AVX-512 ple_q4_cpu.so bit-exactness, THP advise, and packing parity.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    body = bytearray()
    offset = 0
    for name, (dtype, shape, payload) in tensors.items():
        end = offset + len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        body.extend(payload)
        offset = end
    raw_hdr = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(raw_hdr)))
        fh.write(raw_hdr)
        fh.write(body)


# ---------------------------------------------------------------------------
# Track 1: In-proc PLE THP reader, plan cache, zero-copy cache, lazy imports
# ---------------------------------------------------------------------------


def test_ple_inproc_reader_and_plan_cache_byte_exact(tmp_path: Path, monkeypatch):
    from sglang.srt.model_loader import ple_early, ple_early_reader

    model_dir = tmp_path / "model"
    cache_dir = tmp_path / "plan_cache"
    model_dir.mkdir()

    # 3 shards, dim=160, FP8 (1 byte/elem), last shard smaller than first two.
    dim = 160
    shard_rows = [128, 128, 77]
    prefix = "model.language_model.layers.1.ple.ple_embedding"
    weight_map = {"model.embed_tokens.weight": "other.safetensors"}
    expected_bytes = bytearray()

    file_tensors = {"ple-0.safetensors": {}, "ple-1.safetensors": {}}
    for idx, rows in enumerate(shard_rows):
        fname = "ple-0.safetensors" if idx < 2 else "ple-1.safetensors"
        key = f"{prefix}.ngram_embedding.shard_{idx}.weight"
        weight_map[key] = fname
        payload = bytes((idx * 37 + i) & 0xFF for i in range(rows * dim))
        file_tensors[fname][key] = ("F8_E4M3", [rows, dim], payload)
        expected_bytes.extend(payload)

    for fname, tmap in file_tensors.items():
        _write_safetensors(model_dir / fname, tmap)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    monkeypatch.setenv("SGLANG_PLE_EARLY_PLAN_CACHE", "1")
    monkeypatch.setenv("SGLANG_PLE_EARLY_PLAN_CACHE_DIR", str(cache_dir))

    # Cold plan -> populates cache, second call -> hits cache identically.
    plan1, shards1 = ple_early_reader._plan(model_dir)
    assert list(cache_dir.glob("ple_plan_*.json")), "plan cache file not created"
    plan2, shards2 = ple_early_reader._plan(model_dir)
    assert plan1 == plan2
    assert shards1 == shards2

    # Invalidate cache if shard file changes.
    st_path = model_dir / "ple-1.safetensors"
    new_payload = bytes((200 + i) & 0xFF for i in range(77 * dim))
    _write_safetensors(
        st_path, {f"{prefix}.ngram_embedding.shard_2.weight": ("F8_E4M3", [77, dim], new_payload)}
    )
    os.utime(st_path, ns=(st_path.stat().st_atime_ns, st_path.stat().st_mtime_ns + 1_000_000))
    expected_bytes[2 * 128 * dim :] = new_payload
    plan3, _ = ple_early_reader._plan(model_dir)
    assert plan3["rows"] == sum(shard_rows)

    # Test InprocPleReader in BOTH page_cache=1 (direct preadv) and page_cache=0 (fallback).
    for pc_flag in ("1", "0"):
        env = {
            "SGLANG_FAST_FRONT": "1",
            "SGLANG_PLE_EARLY_READ": "1",
            "SGLANG_PLE_EARLY_PAGE_CACHE": pc_flag,
            "SGLANG_PAGE_CACHE_FORCE": "1" if pc_flag == "1" else "0",
            "SGLANG_PLE_EARLY_DIRECT": "0",
            "SGLANG_PLE_EARLY_PLAN_CACHE_DIR": str(cache_dir),
            "SGLANG_PLE_INPROC_THREADS": "2",
        }
        reader = ple_early_reader.InprocPleReader(model_dir, environ=env)
        pinfo = reader.wait_plan(timeout_s=5.0)
        assert pinfo is not None and pinfo["ok"] is True
        assert pinfo["shards"] == 3 and pinfo["rows"] == sum(shard_rows)
        mm, info = reader.claim(timeout_s=10.0)
        try:
            assert mm is not None and info["ok"] is True
            assert bytes(mm[: len(expected_bytes)]) == bytes(expected_bytes)
        finally:
            if mm is not None:
                mm.close()

    # Release-before-claim cleans up cleanly without leaking mmap.
    reader_rel = ple_early_reader.InprocPleReader(model_dir, environ={"SGLANG_PLE_EARLY_DIRECT": "0"})
    reader_rel.release("unit test cancel")
    mm_rel, _ = reader_rel.claim(timeout_s=5.0)
    assert mm_rel is None


def test_nvfp4_dense_zerocopy_mmap_and_torch_load_fast(tmp_path: Path, monkeypatch):
    from sglang.srt.layers.quantization.nvfp4_dense import (
        _read_file_to_mmap,
        _torch_load_fast,
    )

    payload = bytes((i * 13 + 7) & 0xFF for i in range(65536 + 123))
    bin_path = tmp_path / "cache.safetensors"
    bin_path.write_bytes(payload)

    monkeypatch.setenv("SGLANG_FAST_FRONT", "1")
    monkeypatch.setenv("SGLANG_DENSE_CACHE_PAGE_CACHE", "1")
    monkeypatch.setenv("SGLANG_PAGE_CACHE_FORCE", "1")

    monkeypatch.setenv("SGLANG_DENSE_CACHE_ZEROCOPY_MMAP", "1")
    mm_zc, sz_zc, direct_zc = _read_file_to_mmap(str(bin_path))
    try:
        assert sz_zc == len(payload) and direct_zc is False
        assert bytes(mm_zc[:sz_zc]) == payload
    finally:
        mm_zc.close()

    monkeypatch.setenv("SGLANG_DENSE_CACHE_ZEROCOPY_MMAP", "0")
    mm_cp, sz_cp, _ = _read_file_to_mmap(str(bin_path))
    try:
        assert sz_cp == len(payload)
        assert bytes(mm_cp[:sz_cp]) == payload
    finally:
        mm_cp.close()

    # _torch_load_fast parity
    pt_path = tmp_path / "weights.pt"
    orig = {
        "wq": torch.randint(0, 255, (64, 32), dtype=torch.uint8),
        "gscale": torch.tensor([0.25], dtype=torch.float32),
        "meta": "ok",
    }
    torch.save(orig, pt_path)
    monkeypatch.setenv("SGLANG_DENSE_CACHE_ZEROCOPY_MMAP", "1")
    loaded = _torch_load_fast(str(pt_path), "cpu")
    assert torch.equal(loaded["wq"], orig["wq"])
    assert torch.equal(loaded["gscale"], orig["gscale"])
    assert loaded["meta"] == "ok"


def test_alloc_mmap_private_thp_and_paced_populate(monkeypatch):
    from sglang.srt.mem_cache.storage.mmap.mmap_allocator import alloc_mmap

    monkeypatch.setenv("SGLANG_HICACHE_PACED_POPULATE", "1")
    monkeypatch.setenv("SGLANG_HICACHE_POPULATE_TOUCH", "1")
    t = alloc_mmap((4 * 1024 * 1024,), torch.uint8, private=True, thp=True, release_gil=True)
    assert t.shape == (4 * 1024 * 1024,)
    assert int(t[0].item()) == 0 and int(t[-1].item()) == 0


def test_lazy_imports_detokenizer_and_flashinfer():
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "SGLANG_FAST_FRONT": "1",
    }
    code = (
        "import sys\n"
        "import sglang.srt.managers.detokenizer_manager\n"
        "assert 'sglang.srt.managers.tokenizer_manager' not in sys.modules\n"
        "assert 'sglang.srt.managers.multimodal_processor' not in sys.modules\n"
        "from sglang.srt.managers.multi_tokenizer_mixin import TokenizerWorker\n"
        "from sglang.srt.managers.tokenizer_manager import TokenizerManager\n"
        "assert issubclass(TokenizerWorker, TokenizerManager)\n"
        "from pathlib import Path\n"
        "overlay = Path(__file__).resolve().parents[2] / 'flashinfer-overlays/vtoea/flashinfer/cute_dsl/__init__.py' if '__file__' in globals() else None\n"
        "import flashinfer.cute_dsl as cd\n"
        "assert hasattr(cd, 'is_cute_dsl_available')\n"
        "if hasattr(cd, '_LAZY_EXPORTS'):\n"
        "    assert 'flashinfer.cute_dsl.blockscaled_gemm' not in sys.modules\n"
        "print('LAZY_OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "LAZY_OK" in res.stdout


# ---------------------------------------------------------------------------
# Track 2: Zero-sync SSM track, ContextTokenSlots O(1), Early prefill Token 0,
#          VLM text-only roundtrip skip
# ---------------------------------------------------------------------------


def test_hybrid_linear_init_track_ssm_indices_parity(monkeypatch):
    import sglang.srt.layers.attention.hybrid_linear_attn_backend as hlab
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        Mamba2AttnBackend,
        MambaAttnBackendBase,
    )

    chunk_size = 64
    monkeypatch.setattr(hlab, "mamba_cache_chunk_size", lambda: chunk_size)

    def ref_init(mamba_cache_indices, mask, ext_seq, track_idx, track_seq, prefix, is_mamba2=False):
        if is_mamba2:
            num_h = ext_seq // chunk_size
        else:
            num_h = (ext_seq - 1) // chunk_size + 1
        off = torch.zeros_like(num_h)
        off[1:] = torch.cumsum(num_h[:-1], dim=0)
        lens = track_seq - prefix
        lens_m = lens[mask]
        off_m = off[mask]
        dst_m = track_idx[mask]
        aligned = (lens_m % chunk_size) == 0
        f_src = mamba_cache_indices[mask][aligned]
        f_dst = dst_m[aligned]
        h_src = off_m[~aligned] + (lens_m[~aligned] // chunk_size)
        h_dst = dst_m[~aligned]
        return h_src, h_dst, f_src, f_dst

    cases = [
        # Mixed aligned + unaligned + masked-out + non-zero prefix
        ([True, False, True, True, True], [128, 37, 95, 192, 64], [10, 11, 12, 13, 14], [128, 37, 128, 256, 64], [0, 0, 64, 64, 0], [100, 101, 102, 103, 104]),
        # All False mask
        ([False, False, False], [64, 128, 17], [1, 2, 3], [64, 128, 17], [0, 0, 0], [5, 6, 7]),
        # All aligned
        ([True, True], [64, 128], [20, 21], [64, 192], [0, 64], [30, 31]),
        # All unaligned
        ([True, True], [15, 70], [20, 21], [15, 70], [0, 0], [30, 31]),
    ]
    for cls, is_m2 in ((MambaAttnBackendBase, False), (Mamba2AttnBackend, True)):
        backend = object.__new__(cls)
        backend.device = torch.device("cpu")
        for mask_l, ext_l, tidx_l, tseq_l, pref_l, cache_l in cases:
            mamba_cache = torch.tensor(cache_l, dtype=torch.int32)
            fb = SimpleNamespace(
                mamba_track_mask=torch.tensor(mask_l, dtype=torch.bool),
                extend_seq_lens=torch.tensor(ext_l, dtype=torch.int32),
                mamba_track_indices=torch.tensor(tidx_l, dtype=torch.int64),
                mamba_track_seqlens=torch.tensor(tseq_l, dtype=torch.int64),
                extend_prefix_lens=torch.tensor(pref_l, dtype=torch.int32),
                mamba_track_mask_cpu=list(mask_l),
                extend_seq_lens_cpu=list(ext_l),
                mamba_track_seqlens_cpu=list(tseq_l),
                extend_prefix_lens_cpu=list(pref_l),
            )
            got = backend._init_track_ssm_indices(mamba_cache, fb)
            exp = ref_init(
                mamba_cache,
                fb.mamba_track_mask,
                fb.extend_seq_lens.to(torch.int64),
                fb.mamba_track_indices,
                fb.mamba_track_seqlens,
                fb.extend_prefix_lens.to(torch.int64),
                is_mamba2=is_m2,
            )
            for g, e in zip(got, exp):
                assert torch.equal(g, e), f"mismatch ({cls.__name__}): {g} vs {e}"


def test_context_token_slots_o1_parity():
    from sglang.srt.speculative.draft_context_vocab import ContextTokenSlots

    hot_ids = list(range(0, 64))
    cap = 16
    vocab = 500
    slots = ContextTokenSlots(hot_ids, cap, vocab)

    # Pure reference using linear list scan
    ref_hot = frozenset(hot_ids)
    ref_res = [-1] * cap
    ref_map = list(hot_ids) + [hot_ids[0]] * cap
    ref_cur = 0

    g = torch.Generator().manual_seed(2026)
    for _ in range(200):
        batch = torch.randint(0, vocab, (40,), generator=g).tolist()
        slots.update_prefill(batch)
        ref_dirty = [False] * cap
        for tok in batch:
            if tok in ref_hot or tok in ref_res:
                continue
            ref_res[ref_cur] = tok
            ref_map[len(hot_ids) + ref_cur] = tok
            ref_dirty[ref_cur] = True
            ref_cur = (ref_cur + 1) % cap
        assert slots.resident_tokens == ref_res
        assert slots.hot_token_id == ref_map
        assert slots.dirty == ref_dirty
        assert slots.cursor == ref_cur


def test_early_prefill_token0_copy_and_flush_invariants():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult

    # 1. GenerationBatchResult early copy gating & non-mutation of GPU next_token_ids
    tok = torch.tensor([12345], dtype=torch.int64)
    res = GenerationBatchResult(next_token_ids=tok)
    assert res.can_early_copy_next_token_ids(return_logprob=False, return_hidden_states=False)
    assert not res.can_early_copy_next_token_ids(return_logprob=True, return_hidden_states=False)
    assert not res.can_early_copy_next_token_ids(return_logprob=False, return_hidden_states=True)
    ev = MagicMock()
    res.copy_next_token_ids_early(ev)
    ev.record.assert_called_once()
    assert res._early_copy_done is ev
    assert torch.equal(res._early_next_token_ids_cpu, tok)
    assert res.next_token_ids is tok  # untouched for draft_extend!

    # 2. Scheduler.is_disable_overlap_for_batch prefill_first_token_flush matrix
    sched = object.__new__(Scheduler)
    sched.require_mlp_sync = False
    sched._prefill_first_token_flush = True
    sched.result_queue = [("dummy_b", "dummy_r")]

    def _mk_batch(is_ext: bool):
        return SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: is_ext, is_decode=lambda: not is_ext),
            is_extend_in_batch=is_ext,
            spec_algorithm=SimpleNamespace(is_none=lambda: False),
            grammar_needs_sync=lambda: False,
        )

    ext_b = _mk_batch(True)
    dec_b = _mk_batch(False)

    assert sched.is_disable_overlap_for_batch(dec_b, last_batch=ext_b) is True
    assert sched.is_disable_overlap_for_batch(dec_b, last_batch=dec_b) is False
    assert sched.is_disable_overlap_for_batch(None, last_batch=ext_b) is False

    sched._prefill_first_token_flush = False
    assert sched.is_disable_overlap_for_batch(dec_b, last_batch=ext_b) is False

    sched._prefill_first_token_flush = True
    sched.require_mlp_sync = True
    assert sched.is_disable_overlap_for_batch(dec_b, last_batch=ext_b) is False


def test_serving_chat_skips_vlm_text_roundtrip():
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

    # Minimal mock tokenizer with deterministic encode/decode + call tracking
    decode_calls = []

    class _FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, tools=None, return_dict=False, **kw):
            return "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"

        def encode(self, text, **kw):
            return [ord(c) for c in text]

        def decode(self, ids, **kw):
            decode_calls.append(list(ids))
            return "".join(chr(i) for i in ids)

    def _make_serving(skip_roundtrip: bool, arch: str = "Qwen4ExpForConditionalGeneration"):
        s = object.__new__(OpenAIServingChat)
        s.chat_encoding_spec = None
        s._is_mossvl = arch == "MossVLForConditionalGeneration"
        s._skip_vlm_text_roundtrip = skip_roundtrip
        s._tokenizer_auto_adds_specials = True
        s.template_manager = SimpleNamespace(
            jinja_template_content_format="string",
            chat_template_name=None,
            reasoning_config=None,
        )
        s.tokenizer_manager = SimpleNamespace(
            tokenizer=_FakeTokenizer(),
            served_model_name="qwen3.8",
            model_config=SimpleNamespace(is_multimodal=True),
        )
        return s

    req = ChatCompletionRequest(
        model="qwen3.8",
        messages=[{"role": "user", "content": "Hello world"}],
        stream=True,
    )

    decode_calls.clear()
    s_opt = _make_serving(skip_roundtrip=True)
    res_opt = s_opt._apply_jinja_template(req, tools=None, is_multimodal=True)
    assert len(decode_calls) == 0, "Text-only VLM request must not call tokenizer.decode()"
    assert res_opt.prompt_ids == [ord(c) for c in "user:Hello world|assistant:"]

    decode_calls.clear()
    s_base = _make_serving(skip_roundtrip=False)
    res_base = s_base._apply_jinja_template(req, tools=None, is_multimodal=True)
    assert len(decode_calls) == 1
    assert res_opt.prompt_ids == res_base.prompt_ids

    # MossVL must still decode
    decode_calls.clear()
    s_moss = _make_serving(skip_roundtrip=True, arch="MossVLForConditionalGeneration")
    s_moss._apply_jinja_template(req, tools=None, is_multimodal=True)
    assert len(decode_calls) == 1


# ---------------------------------------------------------------------------
# Track 3: ple_q4_cpu.so AVX-512 bit-exactness & THP advise
# ---------------------------------------------------------------------------


def test_ple_q4_cpu_avx512_bit_exact_and_advise():
    from sglang.srt.models.ple_q4 import (
        advise_ple_table,
        dequant_ple_q4_torch,
        gather_ple_fp8_cpu,
        gather_ple_q4_cpu,
        load_cpu_ext,
        pack_ple_fp8_to_q4,
    )

    ext = load_cpu_ext()
    assert ext is not None and hasattr(ext, "advise_table_cpu")

    # Test Q4 gather bit-exactness against PyTorch reference across dim=160 and dim=130
    for dim in (160, 130):
        pw = dim // 2
        n_rows = 512
        tbl = torch.randint(0, 256, (n_rows, pw + 2), dtype=torch.uint8)
        # Ensure valid finite FP16 scales (normals + subnormals + 0 + negatives)
        scales = torch.cat([
            torch.linspace(-2.5, 2.5, 400, dtype=torch.float16),
            torch.tensor([0.0, -0.0, 6e-5, -6e-5, 1e-4, 65000.0], dtype=torch.float16),
            torch.randn(n_rows - 406, dtype=torch.float16) * 0.5,
        ])
        tbl[:, pw:] = scales.view(torch.uint8).reshape(n_rows, 2)
        assert advise_ple_table(tbl, hugepage=True, willneed=False) == 0

        ids = torch.cat([torch.tensor([-1, n_rows], dtype=torch.int64), torch.arange(n_rows, dtype=torch.int64)])
        for ws in (1.0, 0.03125, -0.5, 0.0):
            got = gather_ple_q4_cpu(tbl, ids, weight_scale=ws, num_threads=4)
            ref_rows = tbl[ids.clamp(0, n_rows - 1)]
            ref = dequant_ple_q4_torch(ref_rows, weight_scale=ws).to(torch.bfloat16)
            in_range = (ids >= 0) & (ids < n_rows)
            ref = torch.where(in_range.unsqueeze(-1), ref, torch.zeros_like(ref))
            assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16)), f"Q4 bit mismatch dim={dim} ws={ws}"

    # Test FP8 gather bit-exactness across all 256 FP8 byte values
    tbl_fp8 = ((torch.arange(64).unsqueeze(1) * 17 + torch.arange(160)) & 0xFF).to(torch.uint8)
    ids_fp8 = torch.cat([torch.tensor([-2, 64], dtype=torch.int64), torch.arange(64, dtype=torch.int64)])
    got_fp8 = gather_ple_fp8_cpu(tbl_fp8, ids_fp8, weight_scale=0.125, num_threads=4)
    # Build exact reference via LUT (NaN bytes 0x7F/0xFF -> 0.0)
    lut = torch.zeros(256, dtype=torch.float32)
    for b in range(256):
        s, e, m = (b >> 7) & 1, (b >> 3) & 0xF, b & 0x7
        if e == 15 and m == 7:
            v = 0.0
        elif e == 0:
            v = (m / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[b] = -v if s else v
    ref_fp8 = (lut[tbl_fp8[ids_fp8.clamp(0, 63)].long()] * 0.125).to(torch.bfloat16)
    in_r = (ids_fp8 >= 0) & (ids_fp8 < 64)
    ref_fp8 = torch.where(in_r.unsqueeze(-1), ref_fp8, torch.zeros_like(ref_fp8))
    assert torch.equal(got_fp8.view(torch.uint16), ref_fp8.view(torch.uint16))

    # Test pack_ple_fp8_to_q4 accuracy on Gaussian FP8 rows
    g = torch.Generator().manual_seed(7)
    x_fp8 = (torch.randn(1024, 160, generator=g) * 0.25).to(torch.float8_e4m3fn)
    packed = pack_ple_fp8_to_q4(x_fp8, n_iter=3, num_threads=4)
    deq = gather_ple_q4_cpu(packed, torch.arange(1024, dtype=torch.int64), weight_scale=1.0, num_threads=4).float()
    orig = x_fp8.float()
    rel_l2 = (deq - orig).norm() / orig.norm()
    cos = torch.nn.functional.cosine_similarity(deq.flatten(), orig.flatten(), dim=0)
    assert rel_l2 < 0.12 and cos > 0.99


def test_ple_odirect_default_and_zerocopy_preload_separation(tmp_path, monkeypatch):
    from sglang.srt.layers.quantization.nvfp4_dense import _read_file_to_mmap
    from sglang.srt.model_loader import ple_early, ple_early_reader

    # Default PLE early page_cache is False (O_DIRECT -> anon avoids +51 GB page cache bloat)
    assert ple_early_reader._should_use_ple_page_cache({"SGLANG_FAST_FRONT": "1"}) is False
    assert ple_early_reader._should_use_ple_page_cache(
        {"SGLANG_FAST_FRONT": "1", "SGLANG_PLE_EARLY_PAGE_CACHE": "1", "SGLANG_PAGE_CACHE_FORCE": "1"}
    ) is True

    # ple_early.is_registration_pending() defaults False and clears cleanly
    assert isinstance(ple_early.is_registration_pending(), bool)
    ple_early._mark_reg_done()
    assert ple_early.is_registration_pending() is False

    # _read_file_to_mmap respects allow_zerocopy=False (used by background MTP preloads)
    f = tmp_path / "cache.bin"
    payload = bytes(range(256)) * 64  # 16 KiB
    f.write_bytes(payload)
    monkeypatch.setenv("SGLANG_FAST_FRONT", "1")
    monkeypatch.setenv("SGLANG_DENSE_CACHE_ZEROCOPY_MMAP", "1")
    monkeypatch.setenv("SGLANG_PAGE_CACHE_FORCE", "1")
    mm_zc, sz_zc, direct_zc = _read_file_to_mmap(str(f), allow_zerocopy=True)
    mm_bg, sz_bg, direct_bg = _read_file_to_mmap(str(f), allow_zerocopy=False)
    try:
        assert sz_zc == len(payload) and sz_bg == len(payload)
        assert not direct_zc and not direct_bg
        assert bytes(mm_zc[: len(payload)]) == payload
        assert bytes(mm_bg[: len(payload)]) == payload
        # Background-preloaded anon mmap is page-aligned independent buffer
        assert len(mm_bg) >= len(payload)
    finally:
        mm_zc.close()
        mm_bg.close()
