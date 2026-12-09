# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU-only unit & end-to-end mock tests for bench/toolcall_long_stability.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import toolcall_long_stability as tls


# ---------------------------------------------------------------------------
# 1. Tool-call validator unit tests (every taxonomy failure class)
# ---------------------------------------------------------------------------


def _sample_tools() -> List[Dict[str, Any]]:
    return [
        tls._make_tool(
            "apply_patch",
            "Patch file",
            {
                "file_path": {"type": "string"},
                "dry_run": {"type": "boolean"},
                "retry_limit": {"type": "integer"},
                "operations": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": ["replace", "insert"]},
                            "line": {"type": "integer"},
                        },
                        "required": ["op", "line"],
                        "additionalProperties": False,
                    },
                },
            },
            required=["file_path", "dry_run", "operations"],
        )
    ]


def test_validate_clean_tool_call():
    tools = _sample_tools()
    msg = {
        "content": "",
        "reasoning_content": "Let me patch line 12.",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "arguments": json.dumps(
                        {
                            "file_path": "a.py",
                            "dry_run": True,
                            "retry_limit": 3,
                            "operations": [{"op": "replace", "line": 12}],
                        }
                    ),
                },
            }
        ],
    }
    res = tls.validate_tool_calls(msg, tools, expect_tool_call=True, finish_reason="tool_calls")
    assert res.valid is True
    assert res.schema_clean is True
    assert res.categories == []
    assert res.errors == []


def test_validate_raw_xml_leak_and_missing_close_tag():
    tools = _sample_tools()
    msg = {
        "content": "<tool_call>\n<function=apply_patch>\n<parameter=file_path>\na.py\n</parameter>\n",
        "tool_calls": [],
    }
    res = tls.validate_tool_calls(msg, tools, expect_tool_call=True, finish_reason="stop")
    assert res.valid is False
    assert "raw_xml_leak_unparsed" in res.categories
    assert "missing_close_tag" in res.categories
    assert "no_tool_call_when_required" in res.categories


def test_validate_malformed_json_and_degenerated_array():
    tools = _sample_tools()
    # Unparseable arguments string
    msg1 = {
        "content": "",
        "tool_calls": [
            {"id": "c1", "function": {"name": "apply_patch", "arguments": '{"file_path": "a.py", "dry_run": true'}}
        ],
    }
    res1 = tls.validate_tool_calls(msg1, tools, expect_tool_call=True, finish_reason="tool_calls")
    assert res1.valid is False
    assert "malformed_json_args" in res1.categories

    # qwen3_coder fallback: nested array failed json.loads and degenerated into raw string
    msg2 = {
        "content": "",
        "tool_calls": [
            {
                "id": "c2",
                "function": {
                    "name": "apply_patch",
                    "arguments": json.dumps(
                        {"file_path": "a.py", "dry_run": True, "operations": "[{op: replace, broken json"}
                    ),
                },
            }
        ],
    }
    res2 = tls.validate_tool_calls(msg2, tools, expect_tool_call=True, finish_reason="tool_calls")
    assert res2.valid is False
    assert "malformed_json_args" in res2.categories
    assert "param_type_violation" in res2.categories


def test_validate_hallucinated_tool_missing_param_extra_param_type_violation():
    tools = _sample_tools()
    # Hallucinated tool
    msg_h = {
        "content": "",
        "tool_calls": [{"id": "c1", "function": {"name": "rm_rf_everything", "arguments": "{}"}}],
    }
    res_h = tls.validate_tool_calls(msg_h, tools, expect_tool_call=True, finish_reason="tool_calls")
    assert res_h.valid is False
    assert "hallucinated_tool_name" in res_h.categories

    # Missing required, unexpected extra key, wrong type (bool passed for int, bad enum)
    msg_s = {
        "content": "",
        "tool_calls": [
            {
                "id": "c2",
                "function": {
                    "name": "apply_patch",
                    "arguments": json.dumps(
                        {
                            "file_path": "a.py",
                            "retry_limit": True,  # bool is NOT integer in JSON Schema
                            "hallucinated_key": 123,
                            "operations": [{"op": "destroy", "line": "twelve"}],
                        }
                    ),
                },
            }
        ],
    }
    res_s = tls.validate_tool_calls(msg_s, tools, expect_tool_call=True, finish_reason="tool_calls")
    assert res_s.valid is True  # JSON parsed and tool name exists
    assert res_s.schema_clean is False
    assert "missing_required_param" in res_s.categories
    assert "unexpected_param" in res_s.categories
    assert "param_type_violation" in res_s.categories


def test_validate_length_truncation_mid_call():
    tools = _sample_tools()
    msg = {"content": "", "reasoning_content": "still thinking about...", "tool_calls": []}
    res = tls.validate_tool_calls(msg, tools, expect_tool_call=True, finish_reason="length")
    assert res.valid is False
    assert "length_truncation_mid_call" in res.categories


# ---------------------------------------------------------------------------
# 2. Repetition / Loop / Corruption Detector Tests (EN + JA + Deadlock)
# ---------------------------------------------------------------------------


def test_detect_exact_loops_en_and_ja():
    en_loop = "We should verify the checksum now. " * 12
    issues_en = tls.detect_repetition_and_corruption(en_loop, finish_reason="stop", has_tool_calls=False)
    assert any("exact_loop" in x for x in issues_en)

    ja_loop = "タイムアウト値を確認して再試行を行います。" * 10
    issues_ja = tls.detect_repetition_and_corruption(ja_loop, finish_reason="stop", has_tool_calls=False)
    assert any("exact_loop" in x for x in issues_ja)


def test_detect_low_diversity_ja_char_shingle_loop_with_particle_jitter():
    # Slight particle/punctuation variation defeats exact-period matching but MUST trigger CJK char shingle loop
    chunks = [
        f"認証ゲートウェイのシャード7番でタイムアウトが発生しているため設定を見直す必要がある{p}"
        for p in ["。", "、", "。", "！", "。", "、"] * 4
    ]
    text = "".join(chunks)
    issues = tls.detect_repetition_and_corruption(text, finish_reason="stop", has_tool_calls=False)
    assert any("low_diversity_char_loop" in x or "exact_loop" in x for x in issues)


def test_detect_utf8_and_tool_deadlock():
    # Legitimate trailing U+FFFD on finish_reason="length" is allowed
    ok = tls.detect_repetition_and_corruption("valid prefix\ufffd", finish_reason="length", has_tool_calls=False)
    assert not any("utf8" in x for x in ok)

    # Mid-text U+FFFD or stop U+FFFD must be flagged
    bad = tls.detect_repetition_and_corruption("broken \ufffd text", finish_reason="stop", has_tool_calls=False)
    assert "content:utf8_replacement_char" in bad

    # 3x identical tool call deadlock
    sigs = ['read_file:{"path":"a.py"}'] * 3
    dl = tls.detect_repetition_and_corruption("", finish_reason="tool_calls", has_tool_calls=True, recent_tool_sigs=sigs)
    assert any("tool_call_deadlock_repeat_x3" in x for x in dl)


# ---------------------------------------------------------------------------
# 3. End-to-End Mock Client Tests across ALL 4 Scenarios (Healthy vs Late-Degrading)
# ---------------------------------------------------------------------------


class _SmartMockClient:
    """Deterministic mock client that either solves all scenarios cleanly or degrades in late turns."""

    def __init__(self, scenario: tls.ScenarioInstance, *, degrade_after_turn: int = 999, crash_at_turn: int = 999) -> None:
        self.scenario = scenario
        self.degrade_after_turn = degrade_after_turn
        self.crash_at_turn = crash_at_turn
        self.turn = 0

    def _valid_args_for_step(self, step: tls.StepSpec) -> Dict[str, Any]:
        anc = self.scenario.anchors
        t = step.expected_tool
        if t == "read_file":
            return {"path": "src/gateway/router.py", "start_line": 1, "end_line": 110}
        if t == "search_code":
            return {"query": anc.get("root_cause_code", "ERR"), "path_prefix": "src/", "max_results": 10, "case_sensitive": True}
        if t == "apply_patch":
            return {
                "file_path": "src/gateway/router.py",
                "ticket_id": anc["ticket_id"],
                "operations": [
                    {"op": "replace", "line": 12, "old_text": "x", "new_text": f"{anc['root_cause_code']} {anc['checksum']}"},
                    {"op": "replace", "line": 30, "old_text": "y", "new_text": anc["mid_patch_rev"]},
                ],
                "dry_run": False,
            }
        if t == "run_tests":
            return {"suite": "src/gateway/router.py", "markers": ["unit"], "timeout_sec": 120, "fail_fast": True}
        if t == "create_issue":
            return {
                "title": "Quorum skew remediation",
                "ticket_id": anc["ticket_id"],
                "root_cause_code": anc["root_cause_code"],
                "affected_port": int(anc["affected_port"]),
                "checksum": anc["checksum"],
                "verified_modules": ["src/gateway/router.py", "src/gateway/quorum.py"],
                "metadata": {"severity": "P0", "rollback_safe": True, "sla_ms": int(anc["sla_ms"])},
            }
        if t == "search_logs":
            return {
                "query": anc["fault_code"],
                "filters": {"service": "auth-gateway", "levels": ["ERROR"], "limit": 50},
                "include_stacktrace": True,
            }
        if t == "read_config":
            return {"path": "configs/auth-gateway.yaml", "section": "pool"}
        if t == "get_metrics":
            return {"service": "auth-gateway", "window_minutes": 30, "metric_names": ["p99_latency_ms"]}
        if t == "apply_config_patch":
            return {
                "path": "configs/auth-gateway.yaml",
                "incident_id": anc["incident_id"],
                "params": {
                    "max_retries": 3,
                    "timeout_ms": int(anc["runbook_timeout_ms"]),
                    "circuit_breaker": True,
                    "note": f"{anc['root_node']} {anc['fault_code']}",
                },
                "dry_run": False,
            }
        if t == "create_incident_report":
            return {
                "incident_id": anc["incident_id"],
                "root_node": anc["root_node"],
                "fault_code": anc["fault_code"],
                "message": f"復旧完了 timeout={anc['runbook_timeout_ms']}ms",
                "affected_shard": int(anc["affected_shard"]),
                "options": {"notify_oncall": True, "priority": "SEV1", "postmortem_required": True},
            }
        if t == "find_files":
            return {"pattern": "migrations/*.json", "options": {"recursive": True, "max_depth": 3, "include_hidden": False}}
        if t == "http_request":
            return {
                "url": "https://registry.internal/v2/schemas/orders",
                "method": "GET",
                "headers": {"X-Tenant-Id": anc["tenant_id"], "X-Trace-Token": anc["trace_token"]},
                "params": {"page": 1, "page_size": 25, "include_deprecated": False},
            }
        if t == "commit_migration":
            return {
                "migration_id": anc["mig_id"],
                "message": "commit",
                "headers": {"X-Tenant-Id": anc["tenant_id"], "X-Approval-Code": anc["approval_code"]},
                "tables": [
                    {"name": "orders", "schema_version": 14, "checksum": anc["tbl_a_cksum"], "backfill": True},
                    {"name": "invoices", "schema_version": 9, "checksum": anc["tbl_b_cksum"], "backfill": False},
                ],
                "options": {"dry_run": False, "batch_size": 500, "isolation": "serializable"},
            }
        if t == "rewrite_block":
            return {
                "path": "core/runtime/module_02.py",
                "build_tag": anc["build_tag"],
                "start_line": 12,
                "end_line": 24,
                "code": f"# digest={anc['mid_digest']}\ndef fn(): pass",
                "checks": {"zero_alloc": True, "preserved_api": True, "api_version": 6},
            }
        if t == "finalize_refactor":
            return {
                "build_tag": anc["build_tag"],
                "kernel_abi_hash": anc["kernel_abi_hash"],
                "memory_cap_mb": int(anc["memory_cap_mb"]),
                "mid_digest": anc["mid_digest"],
                "touched_files": ["a.py", "b.py", "c.py"],
            }
        raise AssertionError(f"Unhandled mock tool: {t}")

    def chat_completion(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        max_tokens: int,
        reasoning_effort: str = "low",
        enable_thinking: bool = True,
    ) -> Tuple[int, Dict[str, Any], float]:
        self.turn += 1
        approx_prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4
        if self.turn == self.crash_at_turn:
            return 500, {"error": "CUDA error: device-side assert triggered"}, 0.05

        step = self.scenario.current_step()
        if step is None:
            summary = "Summary: " + " ".join(f"{k}={v}" for k, v in self.scenario.anchors.items())
            return (
                200,
                {
                    "choices": [{"finish_reason": "stop", "message": {"content": summary, "reasoning_content": "Done."}}],
                    "usage": {"prompt_tokens": approx_prompt_tokens, "completion_tokens": 60},
                },
                0.2,
            )

        if self.turn > self.degrade_after_turn:
            # Simulate realistic late-turn degradation: leaked broken XML + forgotten anchor
            return (
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": f"<tool_call>\n<function={step.expected_tool}>\n<parameter=broken>\n{{bad",
                                "reasoning_content": "Checking state again. " * 14,
                                "tool_calls": [],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": approx_prompt_tokens, "completion_tokens": 180},
                },
                0.4,
            )

        args = self._valid_args_for_step(step)
        return (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "reasoning_content": f"Executing step {step.step_num}.",
                            "tool_calls": [
                                {
                                    "id": f"call_{self.turn}",
                                    "type": "function",
                                    "function": {
                                        "name": step.expected_tool,
                                        "arguments": json.dumps(args, ensure_ascii=False),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": approx_prompt_tokens, "completion_tokens": 95},
            },
            0.25,
        )


@pytest.mark.parametrize("scen_name", list(tls.SCENARIO_BUILDERS.keys()))
def test_healthy_mock_passes_all_scenarios_and_hits_long_context(scen_name: str):
    scen = tls.SCENARIO_BUILDERS[scen_name](tls.DEFAULT_SCENARIO_TURNS[scen_name])
    client = _SmartMockClient(scen)
    run = tls.run_scenario(client, scen, mode="sampling", seed=42)
    assert run["aborted_reason"] is None
    assert run["completed_turns"] == run["expected_turns"]
    ov = run["summary"]["overall"]
    bk = run["summary"]["buckets"]
    assert ov["tool_valid_rate"] == 100.0
    assert ov["schema_clean_rate"] == 100.0
    assert ov["state_consistency_rate"] == 100.0
    assert ov["loop_collapse_rate"] == 0.0
    assert bk["early_T1_10"]["tool_valid_rate"] == 100.0
    assert bk["mid_T11_20"]["tool_valid_rate"] == 100.0
    assert bk["late_T21_35"]["tool_valid_rate"] == 100.0
    # Verify realistic long-context scaling (>20K est tokens on all, >50K on long_context_refactor)
    min_ctx = 50000 if scen_name == "long_context_refactor" else 20000
    assert ov["max_prompt_tokens"] >= min_ctx, f"{scen_name} max_ctx={ov['max_prompt_tokens']} < {min_ctx}"

    agg = tls.aggregate_suite_results([run])
    ok, fails = tls.evaluate_v6_gate(agg)
    assert ok is True, f"Expected gate pass, got {fails}"
    md = tls.format_markdown_report("mock_healthy", agg, [run])
    assert "Late T21-35" in md


def test_late_degrading_mock_caught_by_bucket_metrics_and_v6_gate():
    scen = tls.SCENARIO_BUILDERS["en_repo_debug"](28)
    client = _SmartMockClient(scen, degrade_after_turn=20)
    run = tls.run_scenario(client, scen, mode="sampling", seed=42)
    assert run["aborted_reason"] is not None
    assert "fatal_collapse" in run["aborted_reason"]
    bk = run["summary"]["buckets"]
    assert bk["early_T1_10"]["tool_valid_rate"] == 100.0
    assert bk["mid_T11_20"]["tool_valid_rate"] == 100.0
    assert bk["late_T21_35"]["tool_valid_rate"] == 0.0
    assert run["summary"]["overall"]["early_to_late_tool_valid_drop_pp"] == 100.0
    assert bk["late_T21_35"]["error_categories"]["raw_xml_leak_unparsed"] >= 5
    assert bk["late_T21_35"]["loop_collapse_turns"] >= 5

    agg = tls.aggregate_suite_results([run])
    ok, fails = tls.evaluate_v6_gate(agg)
    assert ok is False
    assert any("late_tool_valid_rate" in f for f in fails)
    assert any("raw_xml_leaks" in f for f in fails)


def test_http_crash_mock_caught_cleanly():
    scen = tls.SCENARIO_BUILDERS["ja_ops_incident"](24)
    client = _SmartMockClient(scen, crash_at_turn=12)
    run = tls.run_scenario(client, scen, mode="sampling_notopk", seed=42)
    assert run["aborted_reason"] is not None
    assert "http_error_turn_12" in run["aborted_reason"]
    agg = tls.aggregate_suite_results([run])
    ok, fails = tls.evaluate_v6_gate(agg)
    assert ok is False
    assert any("http_errors" in f for f in fails)


def test_malformed_json_tool_call_sanitized_in_history():
    scen = tls.SCENARIO_BUILDERS["en_repo_debug"](8)
    base = _SmartMockClient(scen)
    seen_history_bad_json = False

    class _OneBadTurnClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat_completion(self, *, messages, tools, sampling_params, max_tokens, reasoning_effort="low", enable_thinking=True):
            nonlocal seen_history_bad_json
            self.calls += 1
            for m in messages:
                for tc in m.get("tool_calls") or []:
                    args = (tc.get("function") or {}).get("arguments")
                    if isinstance(args, str):
                        try:
                            d = json.loads(args)
                            if not isinstance(d, dict):
                                seen_history_bad_json = True
                        except Exception:
                            seen_history_bad_json = True
            if self.calls == 2:
                return (
                    200,
                    {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_broken",
                                            "type": "function",
                                            "function": {
                                                "name": "read_file",
                                                "arguments": '{"path": "src/a.py", "start_line": ',
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 5000, "completion_tokens": 30},
                    },
                    0.1,
                )
            return base.chat_completion(
                messages=messages,
                tools=tools,
                sampling_params=sampling_params,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
            )

    run = tls.run_scenario(_OneBadTurnClient(), scen, mode="sampling_penalty", seed=7)
    assert not seen_history_bad_json, "Broken JSON tool_calls leaked into subsequent request history!"
    assert run["turns"][1]["tool_valid"] is False
    assert "malformed_json_args" in run["turns"][1]["tool_error_categories"]
    assert run["aborted_reason"] is None


def test_sampling_modes_params():
    assert tls.build_sampling_params("greedy", 1)["temperature"] == 0.0
    p_s = tls.build_sampling_params("sampling", 1)
    assert p_s["top_k"] == 20 and p_s["min_p"] == 0.05 and p_s["top_p"] == 0.95
    p_ntk = tls.build_sampling_params("sampling_notopk", 1)
    assert "top_k" not in p_ntk and p_ntk["temperature"] == 0.7
    p_pen = tls.build_sampling_params("sampling_penalty", 1)
    assert p_pen["presence_penalty"] == 1.0 and p_pen["top_k"] == 20
