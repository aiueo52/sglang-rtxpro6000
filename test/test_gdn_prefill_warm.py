"""CPU tests for the FlashInfer SM12x GDN prefill warm-up."""

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


SOURCE = (
    Path(__file__).resolve().parents[1]
    / "python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py"
)
CHUNK_SIZE = 128


class RadixLinearAttention:
    def __init__(self, heads, dims=(128, 128, 128)):
        self.num_q_heads, self.num_k_heads, self.num_v_heads = heads
        self.head_q_dim, self.head_k_dim, self.head_v_dim = dims


@pytest.fixture
def warm(monkeypatch):
    monkeypatch.delenv("SGLANG_GDN_PREFILL_WARM", raising=False)
    cp_host = Mock(return_value=True)
    gdn_prefill = SimpleNamespace(
        cp_delta_rule_dsl_sm120=object(),
        should_use_cp_host=cp_host,
    )
    chunk_size = Mock(return_value=CHUNK_SIZE)
    for name, attributes in (
        ("flashinfer", {"gdn_prefill": gdn_prefill}),
        (
            "sglang.srt.layers.attention.linear.kernels.kernel_backend",
            {"LinearAttnKernelBase": object},
        ),
        (
            "sglang.srt.runtime_context",
            {"get_exec": Mock(), "mamba_cache_chunk_size": chunk_size},
        ),
        ("sglang.srt.utils", {"is_cuda": lambda: False}),
        (
            "sglang.srt.layers.radix_linear_attention",
            {"RadixLinearAttention": RadixLinearAttention},
        ),
        ("sglang.kernels.ops.attention.fla.l2norm", {"l2norm_fwd": lambda x: x}),
    ):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("gdn_flashinfer_under_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    props = SimpleNamespace(major=12, multi_processor_count=100, name="test device")
    stream = SimpleNamespace(synchronize=Mock())
    monkeypatch.setattr(torch.cuda, "get_device_properties", Mock(return_value=props))
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=stream))

    calls = []

    def record(**kwargs):
        calls.append(kwargs)
        return torch.empty_like(kwargs["v"]), kwargs["output_state"].zero_()

    kernel = object.__new__(module.FlashInferGDNKernel)
    kernel._prefill_needs_fp32_state = True
    kernel.use_state_pool = True
    kernel._prefill_fn = record
    heads = ((2, 2, 4), (4, 2, 2))
    layers = [
        RadixLinearAttention(heads[0]),
        RadixLinearAttention(heads[0]),
        RadixLinearAttention((8, 8, 8), dims=(128, 128, 64)),
        SimpleNamespace(),
        RadixLinearAttention(heads[1]),
    ]
    runner = SimpleNamespace(
        device="cpu",
        dtype=torch.bfloat16,
        model=SimpleNamespace(modules=lambda: iter(layers)),
    )
    return SimpleNamespace(
        kernel=kernel,
        runner=runner,
        calls=calls,
        heads=heads,
        chunk_size=chunk_size,
        gdn_prefill=gdn_prefill,
        cp_host=cp_host,
        synchronize=stream.synchronize,
        props=props,
    )


CP_ARGUMENTS = {
    "q",
    "k",
    "v",
    "g",
    "beta",
    "initial_state",
    "output_state",
    "output_final_state",
    "cu_seqlens",
    "use_qk_l2norm_in_kernel",
    "use_cp",
}
FUSED_ARGUMENTS = CP_ARGUMENTS | {
    "scale",
    "state_checkpoints",
    "checkpoint_cu_starts",
    "checkpoint_every_n_tokens",
}


def assert_warm_tensors(call, heads, tokens, dtype):
    for name, count in zip(("q", "k", "v"), heads):
        value = call[name]
        assert value.shape == (tokens, count, 128)
        assert value.dtype == dtype
        assert torch.count_nonzero(value) == 0

    state_heads = max(heads[0], heads[2])
    for name in ("g", "beta"):
        value = call[name]
        assert value.shape == (tokens, state_heads)
        assert value.dtype == torch.float32
        assert torch.all(value == 1)
    for name in ("initial_state", "output_state"):
        value = call[name]
        assert value.shape == (1, state_heads, 128, 128)
        assert value.dtype == torch.float32
    assert torch.count_nonzero(call["initial_state"]) == 0
    assert call["cu_seqlens"].dtype == torch.int64
    assert call["cu_seqlens"].tolist() == [0, tokens]
    assert call["output_final_state"] is True
    assert call["use_qk_l2norm_in_kernel"] is False


def assert_cp_calls(warm, calls):
    assert len(calls) == len(warm.heads)
    for call, heads in zip(calls, warm.heads):
        assert call.keys() == CP_ARGUMENTS
        assert call["use_cp"] is True
        assert_warm_tensors(call, heads, 64, warm.runner.dtype)


def assert_fused_calls(warm, calls, intervals=(0, CHUNK_SIZE)):
    assert len(calls) == len(warm.heads) * len(intervals)
    for index, heads in enumerate(warm.heads):
        for offset, interval in enumerate(intervals):
            call = calls[index * len(intervals) + offset]
            assert call.keys() == FUSED_ARGUMENTS
            assert call["use_cp"] is False
            assert call["scale"] is None
            assert call["checkpoint_every_n_tokens"] == interval
            tokens = 2 * interval if interval else 64
            assert_warm_tensors(call, heads, tokens, warm.runner.dtype)
            if interval:
                state_heads = max(heads[0], heads[2])
                assert call["state_checkpoints"].shape == (2, state_heads, 128, 128)
                assert call["state_checkpoints"].dtype == torch.float32
                assert call["checkpoint_cu_starts"].tolist() == [0, 2]
                assert call["checkpoint_cu_starts"].dtype == torch.int64
            else:
                assert call["state_checkpoints"] is None
                assert call["checkpoint_cu_starts"] is None


@pytest.mark.parametrize("setting", [None, "1"])
def test_warms_cp_and_both_fused_variants(warm, setting, monkeypatch, caplog):
    if setting is not None:
        monkeypatch.setenv("SGLANG_GDN_PREFILL_WARM", setting)
    with caplog.at_level(logging.INFO):
        warm.kernel.warmup_prefill(warm.runner)

    assert_cp_calls(warm, warm.calls[:2])
    assert_fused_calls(warm, warm.calls[2:])
    assert warm.cp_host.call_count == 2
    assert warm.synchronize.call_count == 2
    assert len(caplog.messages) == 2
    assert "context-parallel" in caplog.messages[0]
    assert "fused prefill (with and without checkpoints)" in caplog.messages[1]
    assert caplog.messages[1].endswith("s")


def test_switch_off_keeps_cp_warm(warm, monkeypatch):
    monkeypatch.setenv("SGLANG_GDN_PREFILL_WARM", "0")
    warm.kernel.warmup_prefill(warm.runner)

    assert_cp_calls(warm, warm.calls)
    warm.synchronize.assert_called_once()
    warm.chunk_size.assert_not_called()


@pytest.mark.parametrize(
    "cp", ["heuristic false", "missing kernel", "missing heuristic"]
)
def test_fused_warm_does_not_require_cp(warm, cp):
    if cp == "heuristic false":
        warm.cp_host.return_value = False
    elif cp == "missing kernel":
        del warm.gdn_prefill.cp_delta_rule_dsl_sm120
    else:
        del warm.gdn_prefill.should_use_cp_host

    warm.kernel.warmup_prefill(warm.runner)

    assert_fused_calls(warm, warm.calls)
    warm.synchronize.assert_called_once()


@pytest.mark.parametrize("gate", ["arch", "state", "prefill fn", "dtype"])
def test_outer_gates_apply_to_both_paths(warm, gate):
    if gate == "arch":
        warm.props.major = 10
    elif gate == "state":
        warm.kernel._prefill_needs_fp32_state = False
    elif gate == "prefill fn":
        warm.kernel._prefill_fn = None
    else:
        warm.runner.dtype = torch.float32

    warm.kernel.warmup_prefill(warm.runner)

    assert not warm.calls
    warm.synchronize.assert_not_called()
    warm.chunk_size.assert_not_called()


@pytest.mark.parametrize(
    "chunk_size", [0, -1, 64.0, True, RuntimeError("config unavailable")]
)
def test_bad_checkpoint_interval_skips_checkpoint_warm(warm, caplog, chunk_size):
    warm.cp_host.return_value = False
    if isinstance(chunk_size, Exception):
        warm.chunk_size.side_effect = chunk_size
    else:
        warm.chunk_size.return_value = chunk_size

    warm.kernel.warmup_prefill(warm.runner)

    assert_fused_calls(warm, warm.calls, intervals=(0,))
    warm.synchronize.assert_called_once()
    assert "Skipping FlashInfer SM12x GDN checkpoint warm-up" in caplog.text


def test_fused_warm_failure_warns_and_returns(warm, caplog):
    record = warm.kernel._prefill_fn

    def fail_fused(**kwargs):
        if not kwargs["use_cp"]:
            raise RuntimeError("compile failed")
        return record(**kwargs)

    warm.kernel._prefill_fn = fail_fused
    warm.kernel.warmup_prefill(warm.runner)

    assert_cp_calls(warm, warm.calls)
    warm.synchronize.assert_called_once()
    assert "fused prefill warm-up failed" in caplog.text
    assert "compile failed" in caplog.text


def argument_signature(call):
    return {
        name: (
            value.dtype if isinstance(value, torch.Tensor) else type(value),
            value is None,
        )
        for name, value in call.items()
        if name != "use_cp"
    }


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_warm_dtypes_and_optional_arguments_match_extend(warm, dtype):
    warm.runner.dtype = dtype
    warm.cp_host.return_value = False
    warm.kernel.warmup_prefill(warm.runner)
    plain_warm, checkpoint_warm, *_ = warm.calls

    heads = warm.heads[0]
    total = CHUNK_SIZE + 3
    q, k, v = (torch.zeros((1, total, h, 128), dtype=dtype) for h in heads)
    gates = torch.ones((1, total, max(heads[0], heads[2])), dtype=dtype)
    for prefill_warm, interval in [(plain_warm, 0), (checkpoint_warm, CHUNK_SIZE)]:
        checkpoint_starts = torch.tensor([0, 1], dtype=torch.int64) if interval else None
        warm.kernel.extend(
            q,
            k,
            v,
            gates,
            gates,
            ssm_states=torch.zeros((2, heads[2], 128, 128), dtype=torch.bfloat16),
            cache_indices=torch.tensor([1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, total], dtype=torch.int32),
            state_checkpoint_cu_starts=checkpoint_starts,
            num_state_checkpoints=int(bool(interval)),
            state_checkpoint_every_n_tokens=interval,
        )
        assert argument_signature(prefill_warm) == argument_signature(warm.calls[-1])
