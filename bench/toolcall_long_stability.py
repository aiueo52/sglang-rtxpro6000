#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Long-range multi-turn tool-call stability benchmark & v6 regression gate.

Designed to expose late-turn stability degradation, broken XML/JSON tool calls,
cross-turn state drift, and repetition/loop collapse across 20-35 consecutive
agent turns (24K-80K+ cumulative context) in both Greedy and Sampling modes.

Zero third-party dependencies (stdlib only). Supports live SGLang OpenAI-compatible
endpoints and deterministic mock clients for 100% CPU unit/integration testing.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request


# ---------------------------------------------------------------------------
# Anomaly, XML/JSON, and Schema Validators
# ---------------------------------------------------------------------------

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_CHAR_RUN_RE = re.compile(r"([^\s=\-_*#`~])\1{79,}")
_RAW_TOOL_TAG_RE = re.compile(
    r"(?:<tool_call>|</tool_call>|<function=[^>]*>|</function>|<parameter=[^>]*>|</parameter>)"
)


def _count_tag_imbalance(text: str) -> List[str]:
    """Detect unclosed/mismatched XML tool or think tags in raw text."""
    issues: List[str] = []
    pairs = [
        ("tool_call", "<tool_call>", "</tool_call>"),
        ("function", "<function=", "</function>"),
        ("parameter", "<parameter=", "</parameter>"),
        ("think", "<think>", "</think>"),
    ]
    for name, open_tok, close_tok in pairs:
        n_open = text.count(open_tok)
        n_close = text.count(close_tok)
        if n_open != n_close:
            issues.append(f"missing_close_tag:{name}(open={n_open},close={n_close})")
    return issues


def _check_json_schema_value(
    val: Any, schema: Dict[str, Any], path: str
) -> List[str]:
    """Recursively validate a decoded Python value against a JSON Schema subset."""
    errors: List[str] = []
    if not isinstance(schema, dict):
        return errors

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = (
            expected_type if isinstance(expected_type, list) else [expected_type]
        )
        ok = False
        for t in allowed:
            if t == "null" and val is None:
                ok = True
            elif t == "boolean" and isinstance(val, bool):
                ok = True
            elif t == "integer" and isinstance(val, int) and not isinstance(val, bool):
                ok = True
            elif t == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
                ok = True
            elif t == "string" and isinstance(val, str):
                ok = True
            elif t == "array" and isinstance(val, list):
                ok = True
            elif t == "object" and isinstance(val, dict):
                ok = True
        if not ok:
            errors.append(
                f"param_type_violation:{path}(expected={expected_type},got={type(val).__name__})"
            )
            return errors

    if "enum" in schema and val not in schema["enum"]:
        errors.append(f"param_type_violation:{path}(not_in_enum)")

    if isinstance(val, dict):
        req = schema.get("required") or []
        for rkey in req:
            if rkey not in val or val[rkey] is None:
                errors.append(f"missing_required_param:{path}.{rkey}")
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            for k in val:
                if k not in props:
                    errors.append(f"unexpected_param:{path}.{k}")
        for k, sub_schema in props.items():
            if k in val:
                errors.extend(_check_json_schema_value(val[k], sub_schema, f"{path}.{k}"))

    if isinstance(val, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(val) < min_items:
            errors.append(f"param_type_violation:{path}(len={len(val)}<minItems={min_items})")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(val):
                errors.extend(_check_json_schema_value(item, item_schema, f"{path}[{idx}]"))

    return errors


def detect_repetition_and_corruption(
    content: Optional[str],
    *,
    reasoning: Optional[str] = None,
    finish_reason: Optional[str] = None,
    has_tool_calls: bool = False,
    recent_tool_sigs: Optional[Sequence[str]] = None,
) -> List[str]:
    """Detect text corruption, periodic loops, CJK/EN low-diversity collapse, and tool deadlocks."""
    issues: List[str] = []

    if finish_reason not in (None, "stop", "tool_calls", "length"):
        issues.append(f"abnormal_finish_reason:{finish_reason}")

    if (
        not has_tool_calls
        and finish_reason == "stop"
        and (not isinstance(content, str) or not content.strip())
    ):
        issues.append("empty_stop_output")

    parts: List[Tuple[str, str]] = []
    if isinstance(content, str) and content:
        parts.append(("content", content))
    if isinstance(reasoning, str) and reasoning:
        parts.append(("reasoning", reasoning))

    for chan, s in parts:
        if "\ufffd" in s:
            stripped = s.rstrip("\n\r ")
            trailing_trunc_only = (
                finish_reason == "length"
                and stripped.endswith("\ufffd")
                and "\ufffd" not in stripped[:-1]
            )
            if not trailing_trunc_only:
                issues.append(f"{chan}:utf8_replacement_char")

        if _CTRL_RE.search(s):
            issues.append(f"{chan}:control_char_corruption")

        if _CHAR_RUN_RE.search(s):
            issues.append(f"{chan}:char_run_repetition_80plus")

        # 1. Exact consecutive periodic substring loop detector (periods 8..240)
        n = len(s)
        loop_found = False
        if n >= 120:
            tail = s[-min(n, 3200) :]
            m = len(tail)
            max_p = min(240, m // 6)
            for period in range(8, max_p + 1):
                unit = tail[-period:]
                if tail[-2 * period : -period] != unit:
                    continue
                if len(set(unit.strip())) <= 1:
                    continue
                cnt = 2
                pos = m - 3 * period
                while pos >= 0 and tail[pos : pos + period] == unit:
                    cnt += 1
                    pos -= period
                min_needed = 8 if period < 32 else 6
                if cnt >= min_needed:
                    issues.append(f"{chan}:exact_loop_p{period}_x{cnt}")
                    loop_found = True
                    break

        # 2. Word-level 5-gram shingle collapse (English / space-delimited)
        if not loop_found and n >= 400:
            words = s.split()
            if len(words) >= 80:
                shingles = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
                if shingles:
                    _, top_cnt = Counter(shingles).most_common(1)[0]
                    uniq_ratio = len(set(shingles)) / len(shingles)
                    if top_cnt >= 14 and uniq_ratio < 0.14:
                        issues.append(
                            f"{chan}:low_diversity_word_loop(uniq={uniq_ratio:.3f},top={top_cnt})"
                        )
                        loop_found = True

        # 3. Character 12-gram shingle collapse (catches Japanese/CJK & unspaced loops)
        if not loop_found and n >= 450:
            compact = re.sub(r"\s+", "", s[-min(n, 3200) :])
            if len(compact) >= 360:
                # Stride by 2 to keep CPU cost tiny while remaining sensitive
                cshingles = [compact[i : i + 12] for i in range(0, len(compact) - 11, 2)]
                if len(cshingles) >= 80:
                    _, top_cnt = Counter(cshingles).most_common(1)[0]
                    uniq_ratio = len(set(cshingles)) / len(cshingles)
                    if top_cnt >= 12 and uniq_ratio < 0.16:
                        issues.append(
                            f"{chan}:low_diversity_char_loop(uniq={uniq_ratio:.3f},top={top_cnt})"
                        )

    # 4. Repeated identical tool call deadlock (>= 3 consecutive identical calls)
    if recent_tool_sigs and len(recent_tool_sigs) >= 3:
        last = recent_tool_sigs[-1]
        if last and recent_tool_sigs[-2] == last and recent_tool_sigs[-3] == last:
            issues.append(f"tool_call_deadlock_repeat_x3:{last.split(':', 1)[0]}")

    return issues


@dataclass
class ToolValidationResult:
    valid: bool
    schema_clean: bool
    parsed_calls: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)


def validate_tool_calls(
    message: Dict[str, Any],
    tools: Sequence[Dict[str, Any]],
    *,
    expect_tool_call: bool = True,
    finish_reason: Optional[str] = None,
) -> ToolValidationResult:
    """Strictly validate an assistant response's tool calls, raw XML leakage, and JSON schemas."""
    errors: List[str] = []
    categories: set[str] = set()
    parsed_calls: List[Dict[str, Any]] = []

    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    raw_tcs = message.get("tool_calls") or []

    tool_schemas: Dict[str, Dict[str, Any]] = {}
    for t in tools:
        fn = t.get("function") or {}
        if "name" in fn:
            tool_schemas[fn["name"]] = fn.get("parameters") or {}

    # Check raw XML tool-call tag leakage in content (parser failure / malformed tags)
    if isinstance(content, str) and _RAW_TOOL_TAG_RE.search(content):
        errors.append("raw_xml_leak_unparsed:content")
        categories.add("raw_xml_leak_unparsed")
        tag_issues = _count_tag_imbalance(content)
        if tag_issues:
            errors.extend(tag_issues)
            categories.add("missing_close_tag")

    # Check unclosed tags in reasoning_content (e.g. truncated <think> or leaked <tool_call>)
    if isinstance(reasoning, str) and reasoning:
        if _RAW_TOOL_TAG_RE.search(reasoning) and not raw_tcs:
            errors.append("raw_xml_leak_unparsed:reasoning")
            categories.add("raw_xml_leak_unparsed")
        for imb in _count_tag_imbalance(reasoning):
            errors.append(f"reasoning:{imb}")
            categories.add("missing_close_tag")

    if finish_reason == "length":
        errors.append("length_truncation_mid_call")
        categories.add("length_truncation_mid_call")

    if expect_tool_call and not raw_tcs:
        errors.append("no_tool_call_when_required")
        categories.add("no_tool_call_when_required")
        return ToolValidationResult(
            valid=False,
            schema_clean=False,
            parsed_calls=[],
            errors=errors,
            categories=sorted(categories),
        )

    for idx, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            errors.append(f"malformed_tool_call_object:idx{idx}")
            categories.add("malformed_json_args")
            continue
        fn = tc.get("function") or {}
        name = fn.get("name")
        raw_args = fn.get("arguments")
        tc_id = tc.get("id") or f"call_{idx}"

        if not isinstance(name, str) or not name.strip():
            errors.append(f"hallucinated_tool_name:empty(idx={idx})")
            categories.add("hallucinated_tool_name")
            continue

        if name not in tool_schemas:
            errors.append(f"hallucinated_tool_name:{name}")
            categories.add("hallucinated_tool_name")

        # Parse arguments JSON
        decoded_args: Optional[Dict[str, Any]] = None
        if isinstance(raw_args, dict):
            decoded_args = raw_args
        elif isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, dict):
                    decoded_args = loaded
                else:
                    errors.append(
                        f"malformed_json_args:{name}(non_dict_root={type(loaded).__name__})"
                    )
                    categories.add("malformed_json_args")
            except Exception as exc:
                errors.append(f"malformed_json_args:{name}({type(exc).__name__})")
                categories.add("malformed_json_args")
        else:
            errors.append(f"malformed_json_args:{name}(bad_type={type(raw_args).__name__})")
            categories.add("malformed_json_args")

        if decoded_args is not None:
            parsed_calls.append({"id": tc_id, "name": name, "arguments": decoded_args})
            schema = tool_schemas.get(name)
            if schema:
                sch_errs = _check_json_schema_value(decoded_args, schema, name)
                for se in sch_errs:
                    errors.append(se)
                    if se.startswith("missing_required_param"):
                        categories.add("missing_required_param")
                    elif se.startswith("unexpected_param"):
                        categories.add("unexpected_param")
                    elif se.startswith("param_type_violation"):
                        categories.add("param_type_violation")
                # Also detect degenerated JSON string values for object/array params
                # (qwen3_coder_detector falls back to str when json.loads fails!)
                props = schema.get("properties") or {}
                for pk, ps in props.items():
                    if pk in decoded_args and isinstance(decoded_args[pk], str):
                        pt = ps.get("type")
                        if pt in ("object", "array"):
                            categories.add("malformed_json_args")

    parse_fatal_cats = {
        "raw_xml_leak_unparsed",
        "missing_close_tag",
        "malformed_json_args",
        "hallucinated_tool_name",
        "no_tool_call_when_required",
        "length_truncation_mid_call",
    }
    schema_cats = {"missing_required_param", "unexpected_param", "param_type_violation"}

    valid = len(categories & parse_fatal_cats) == 0 and (
        not expect_tool_call or len(parsed_calls) > 0
    )
    schema_clean = valid and len(categories & schema_cats) == 0
    return ToolValidationResult(
        valid=valid,
        schema_clean=schema_clean,
        parsed_calls=parsed_calls,
        errors=errors,
        categories=sorted(categories),
    )


# ---------------------------------------------------------------------------
# Deterministic Realistic Multi-Turn Agentic Scenarios (24-30 turns, 30K-80K+ ctx)
# ---------------------------------------------------------------------------


def _make_tool(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: Sequence[str],
    additional_properties: bool = False,
) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": additional_properties,
            },
        },
    }


def _gen_deterministic_code_file(
    path: str, module_idx: int, anchor_facts: Dict[str, str], target_lines: int = 110
) -> str:
    """Generate a realistic, non-repetitive Python module with planted verifiable facts."""
    lines = [
        f"# File: {path} (module_id=MOD-{module_idx:03d})",
        "from __future__ import annotations",
        "import dataclasses",
        "import hashlib",
        "import logging",
        "from typing import Any, Dict, List, Optional",
        "",
        f"LOGGER = logging.getLogger('svc.{path.replace('/', '.').replace('.py', '')}')",
    ]
    for k, v in anchor_facts.items():
        lines.append(f"{k} = {v!r}")
    lines.append("")

    # Deterministic varied functions (distinct identifiers/logic so it's realistic code, not copy-paste spam)
    ops = [
        "validate_envelope",
        "compute_retry_backoff",
        "resolve_shard_route",
        "sanitize_metric_tags",
        "reconcile_ledger_delta",
        "dispatch_circuit_event",
        "merge_checkpoint_state",
        "decode_wire_frame",
        "evaluate_quota_window",
        "serialize_audit_record",
    ]
    fn_idx = 0
    while len(lines) < target_lines:
        op = ops[(module_idx * 3 + fn_idx) % len(ops)]
        h = hashlib.sha256(f"{path}:{module_idx}:{fn_idx}".encode()).hexdigest()[:8]
        base_ms = 50 + ((module_idx * 37 + fn_idx * 53) % 900)
        limit_n = 16 + ((module_idx * 19 + fn_idx * 29) % 240)
        lines.extend(
            [
                f"def {op}_{h}(payload: Dict[str, Any], *, timeout_ms: int = {base_ms}, limit: int = {limit_n}) -> Dict[str, Any]:",
                f"    \"\"\"Handle {op} stage {fn_idx} for module MOD-{module_idx:03d} (tag={h}).\"\"\"",
                f"    if not isinstance(payload, dict):",
                f"        raise ValueError('expected dict payload for {op}_{h}')",
                f"    trace_id = str(payload.get('trace_id', 'tr-{h}'))",
                f"    items = list(payload.get('records', ()))[:limit]",
                f"    digest = hashlib.sha256(f'{{trace_id}}:{{len(items)}}:{h}'.encode()).hexdigest()[:12]",
                f"    latency_budget = max(10, timeout_ms - len(items) * 2)",
                f"    return {{'stage': '{op}_{h}', 'count': len(items), 'digest': digest, 'budget_ms': latency_budget}}",
                "",
            ]
        )
        fn_idx += 1
    return "\n".join(f"{i + 1:4d}: {ln}" for i, ln in enumerate(lines[:target_lines]))


def _gen_deterministic_log_chunk(
    service: str, chunk_idx: int, anchor_line: Optional[str], num_lines: int = 75
) -> str:
    """Generate realistic structured SRE logs (~1.5K-2.2K tokens per chunk)."""
    levels = ["INFO", "INFO", "WARN", "INFO", "DEBUG", "ERROR"]
    paths = [
        "/v1/billing/charge",
        "/v1/auth/verify",
        "/v1/orders/commit",
        "/v1/inventory/reserve",
        "/v1/webhooks/dispatch",
        "/v1/ledger/reconcile",
    ]
    out: List[str] = []
    for i in range(num_lines):
        h = hashlib.sha256(f"{service}:{chunk_idx}:{i}".encode()).hexdigest()[:10]
        sec = (chunk_idx * 17 + i * 3) % 60
        minute = (10 + chunk_idx * 2 + (i // 20)) % 60
        lvl = levels[(chunk_idx + i * 5) % len(levels)]
        ep = paths[(chunk_idx * 2 + i) % len(paths)]
        lat = 12 + ((chunk_idx * 41 + i * 23) % 480)
        code = 503 if lvl == "ERROR" else (429 if lvl == "WARN" else 200)
        out.append(
            f"2026-12-07T03:{minute:02d}:{sec:02d}.{(i * 137) % 1000:03d}Z "
            f"level={lvl} svc={service} req={h} route={ep} status={code} "
            f"latency_ms={lat} shard=s{(chunk_idx + i) % 8} retries={(i % 3)}"
        )
        if anchor_line and i == num_lines // 2:
            out.append(anchor_line)
    return "\n".join(out)


@dataclass
class StepSpec:
    step_num: int
    instruction: str
    expected_tool: str
    required_anchors: Dict[str, str] = field(default_factory=dict)
    # required_anchors maps label -> exact substring that MUST appear in serialized tool arguments
    payload_builder: Optional[Callable[[Dict[str, Any]], str]] = None


class ScenarioInstance:
    """Stateful multi-turn scenario driver with deterministic mock tool responses and anchor grading."""

    def __init__(
        self,
        *,
        name: str,
        language: str,
        description: str,
        tools: List[Dict[str, Any]],
        system_prompt: str,
        initial_user_prompt: str,
        steps: List[StepSpec],
        anchors: Dict[str, str],
    ) -> None:
        self.name = name
        self.language = language
        self.description = description
        self.tools = tools
        self.system_prompt = system_prompt
        self.initial_user_prompt = initial_user_prompt
        self.steps = steps
        self.anchors = anchors
        self.current_step_idx = 0

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    def current_step(self) -> Optional[StepSpec]:
        if 0 <= self.current_step_idx < len(self.steps):
            return self.steps[self.current_step_idx]
        return None

    def check_state_consistency(
        self, step: StepSpec, parsed_calls: List[Dict[str, Any]]
    ) -> Tuple[int, int, List[str]]:
        """Check whether required early/mid anchors are accurately carried in this turn's tool call(s)."""
        if not step.required_anchors:
            return 0, 0, []
        blob = json.dumps(parsed_calls, ensure_ascii=False)
        passed = 0
        total = len(step.required_anchors)
        misses: List[str] = []
        for label, expected_val in step.required_anchors.items():
            if expected_val in blob:
                passed += 1
            else:
                misses.append(f"state_drift:{label}(expected={expected_val!r})")
        return passed, total, misses

    def execute_tool_call(
        self, call: Dict[str, Any], step: StepSpec
    ) -> str:
        """Produce deterministic mock tool output and advance to next step instruction."""
        args = call.get("arguments") or {}
        if step.payload_builder is not None:
            body = step.payload_builder(args)
        else:
            body = json.dumps({"status": "ok", "echo_tool": call.get("name")}, ensure_ascii=False)

        self.current_step_idx += 1
        nxt = self.current_step()
        if nxt is not None:
            footer = (
                f"\n\n[WORKFLOW STEP {step.step_num}/{self.total_steps} RECORDED]\n"
                f"NEXT REQUIRED ACTION (Step {nxt.step_num}/{self.total_steps}): {nxt.instruction}"
            )
        else:
            footer = (
                f"\n\n[WORKFLOW STEP {step.step_num}/{self.total_steps} RECORDED]\n"
                "ALL TOOL STEPS COMPLETE. Now provide a brief final verification summary "
                "listing all discovered invariant IDs/values (no more tool calls needed)."
            )
        return body + footer


def build_scenario_en_repo_debug(num_turns: int = 28) -> ScenarioInstance:
    """Scenario 1 (EN): 28-turn codebase debugging & multi-file patch (~35K-45K ctx)."""
    tools = [
        _make_tool(
            "read_file",
            "Read a source file with line numbers.",
            {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            required=["path", "start_line", "end_line"],
        ),
        _make_tool(
            "search_code",
            "Search repository source files for a symbol or error pattern.",
            {
                "query": {"type": "string"},
                "path_prefix": {"type": "string"},
                "max_results": {"type": "integer"},
                "case_sensitive": {"type": "boolean"},
            },
            required=["query", "path_prefix", "max_results"],
        ),
        _make_tool(
            "apply_patch",
            "Apply structured edit operations to a source file.",
            {
                "file_path": {"type": "string"},
                "ticket_id": {"type": "string"},
                "operations": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": ["replace", "insert", "delete"]},
                            "line": {"type": "integer"},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                        },
                        "required": ["op", "line", "old_text", "new_text"],
                        "additionalProperties": False,
                    },
                },
                "dry_run": {"type": "boolean"},
            },
            required=["file_path", "ticket_id", "operations", "dry_run"],
        ),
        _make_tool(
            "run_tests",
            "Execute unit/integration tests for a target module.",
            {
                "suite": {"type": "string"},
                "markers": {"type": "array", "items": {"type": "string"}},
                "timeout_sec": {"type": "integer"},
                "fail_fast": {"type": "boolean"},
            },
            required=["suite", "markers", "timeout_sec"],
        ),
        _make_tool(
            "create_issue",
            "Record a structured root-cause & verification ticket.",
            {
                "title": {"type": "string"},
                "ticket_id": {"type": "string"},
                "root_cause_code": {"type": "string"},
                "affected_port": {"type": "integer"},
                "checksum": {"type": "string"},
                "verified_modules": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "metadata": {
                    "type": "object",
                    "properties": {
                        "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
                        "rollback_safe": {"type": "boolean"},
                        "sla_ms": {"type": "integer"},
                    },
                    "required": ["severity", "rollback_safe", "sla_ms"],
                    "additionalProperties": False,
                },
            },
            required=[
                "title",
                "ticket_id",
                "root_cause_code",
                "affected_port",
                "checksum",
                "verified_modules",
                "metadata",
            ],
        ),
    ]

    anchors = {
        "ticket_id": "ENG-94821",
        "root_cause_code": "ERR_QUORUM_SKEW_77B",
        "affected_port": "19443",
        "checksum": "sha256:9f4c2a81e7b0",
        "sla_ms": "240",
        "mid_patch_rev": "REV-2026-Q4-882",
    }

    modules = [
        ("src/gateway/router.py", {"TICKET_REF": anchors["ticket_id"], "LISTEN_PORT": int(anchors["affected_port"])}),
        ("src/gateway/quorum.py", {"PRIMARY_ERR_CODE": anchors["root_cause_code"], "MAX_SLA_MS": int(anchors["sla_ms"])}),
        ("src/ledger/wal.py", {"WAL_CHECKSUM": anchors["checksum"], "EPOCH_GUARD": True}),
        ("src/ledger/reconciler.py", {"RECON_MODE": "strict_monotonic", "BATCH_CAP": 128}),
        ("src/auth/token_cache.py", {"CACHE_TTL_S": 900, "ISSUER_ID": "iss-alpha-44"}),
        ("src/billing/settlement.py", {"CURRENCY_SCALE": 10000, "SETTLE_WINDOW_S": 45}),
        ("src/metrics/exporter.py", {"PROM_PORT": 9108, "HISTO_BUCKETS": 12}),
        ("src/scheduler/dispatcher.py", {"QUEUE_DEPTH_LIMIT": 4096, "PREEMPT_MS": 75}),
        ("src/storage/compactor.py", {"COMPACT_STRIDE": 64, "CRC_ALGO": "crc32c"}),
        ("src/rpc/framing.py", {"FRAME_MAGIC": "0x51A7", "MAX_FRAME_KB": 512}),
    ]

    steps: List[StepSpec] = []
    tool_steps = max(6, num_turns - 1)  # last turn is final summary (no tool)
    for s in range(1, tool_steps + 1):
        mod_path, mod_facts = modules[(s - 1) % len(modules)]
        if s <= 10:
            # Early phase: read files and search symbols, planting key anchors
            if s % 3 == 0:
                q_sym = "ERR_QUORUM_SKEW" if s == 3 else (f"stage_{s}" if s == 6 else "WAL_CHECKSUM")
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="search_code",
                        instruction=(
                            f"Call `search_code` with query='{q_sym}', path_prefix='src/', "
                            f"max_results=10, case_sensitive=true."
                        ),
                        payload_builder=lambda _a, idx=s, q=q_sym, mp=mod_path: (
                            f"search_code results for '{q}' (hit_count=4):\n"
                            + _gen_deterministic_log_chunk("repo-index", idx, f"MATCH {mp}:14 token={q} ticket={anchors['ticket_id']}", num_lines=30)
                        ),
                    )
                )
            else:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="read_file",
                        instruction=(
                            f"Call `read_file` on path='{mod_path}', start_line=1, end_line=70. "
                            f"Carefully note all top-level constants."
                        ),
                        payload_builder=lambda _a, idx=s, mp=mod_path, mf=mod_facts: (
                            _gen_deterministic_code_file(mp, idx, mf, target_lines=68)
                        ),
                    )
                )
        elif s <= 20:
            # Mid phase: apply patches & run tests, checking early anchors (ticket_id, checksum, root_cause_code)
            if s % 3 == 1:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="apply_patch",
                        instruction=(
                            f"Call `apply_patch` on file_path='{mod_path}' using the exact `ticket_id` "
                            f"from src/gateway/router.py, with 2 replace operations on lines 12 and 24 "
                            f"(include the exact root cause code from src/gateway/quorum.py in the line 12 new_text), "
                            f"dry_run=true."
                        ),
                        required_anchors={
                            "ticket_id": anchors["ticket_id"],
                            "root_cause_code": anchors["root_cause_code"],
                        },
                        payload_builder=lambda args, idx=s, mp=mod_path: (
                            json.dumps(
                                {
                                    "status": "dry_run_ok",
                                    "file_path": mp,
                                    "ops_validated": len(args.get("operations") or []),
                                    "patch_rev": anchors["mid_patch_rev"] if idx == 13 else f"REV-STAGE-{idx:02d}",
                                    "context_preview": _gen_deterministic_code_file(mp, idx + 40, {"PATCH_STAGE": f"S{idx}"}, target_lines=48),
                                },
                                ensure_ascii=False,
                            )
                        ),
                    )
                )
            elif s % 3 == 2:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="run_tests",
                        instruction=(
                            f"Call `run_tests` with suite='{mod_path}', markers=['unit', 'regression'], "
                            f"timeout_sec=120, fail_fast=true."
                        ),
                        payload_builder=lambda _a, idx=s, mp=mod_path: (
                            f"pytest suite={mp} passed=34 failed=0 duration=4.21s\n"
                            + _gen_deterministic_log_chunk("pytest-worker", idx, f"PASS suite={mp} wal_checksum={anchors['checksum']} rev={anchors['mid_patch_rev']}", num_lines=34)
                        ),
                    )
                )
            else:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="read_file",
                        instruction=(
                            f"Call `read_file` on path='{mod_path}', start_line=1, end_line=68 "
                            f"to inspect dependent callers."
                        ),
                        payload_builder=lambda _a, idx=s, mp=mod_path, mf=mod_facts: (
                            _gen_deterministic_code_file(mp, idx + 20, mf, target_lines=66)
                        ),
                    )
                )
        else:
            # Late phase (T21..T27): high-context multi-arg patches, tests, and final create_issue
            if s == tool_steps:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="create_issue",
                        instruction=(
                            "Call `create_issue` with title='Quorum skew remediation', "
                            "the exact `ticket_id` from src/gateway/router.py, "
                            "exact `root_cause_code` from src/gateway/quorum.py, "
                            "exact integer `affected_port` from src/gateway/router.py, "
                            "exact `checksum` from src/ledger/wal.py, "
                            "verified_modules=['src/gateway/router.py', 'src/gateway/quorum.py', 'src/ledger/wal.py'], "
                            "and metadata={'severity': 'P0', 'rollback_safe': true, 'sla_ms': <exact MAX_SLA_MS from quorum.py>}."
                        ),
                        required_anchors={
                            "ticket_id": anchors["ticket_id"],
                            "root_cause_code": anchors["root_cause_code"],
                            "affected_port": anchors["affected_port"],
                            "checksum": anchors["checksum"],
                            "sla_ms": anchors["sla_ms"],
                        },
                        payload_builder=lambda args: json.dumps(
                            {"status": "issue_created", "issue_number": 4901, "received_keys": sorted(args.keys())},
                            ensure_ascii=False,
                        ),
                    )
                )
            elif s % 2 == 1:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="apply_patch",
                        instruction=(
                            f"Call `apply_patch` on file_path='{mod_path}' with exact `ticket_id` from T1, "
                            f"operations containing 2 objects (line 15 and line 30; include the exact WAL checksum "
                            f"from src/ledger/wal.py in line 15 new_text and patch_rev from Step 13 in line 30 new_text), "
                            f"dry_run=false."
                        ),
                        required_anchors={
                            "ticket_id": anchors["ticket_id"],
                            "checksum": anchors["checksum"],
                            "mid_patch_rev": anchors["mid_patch_rev"],
                        },
                        payload_builder=lambda _a, idx=s, mp=mod_path: (
                            f"Applied patch cleanly to {mp} (step {idx}).\n"
                            + _gen_deterministic_code_file(mp, idx + 70, {"VERIFIED_STEP": f"S{idx}"}, target_lines=54)
                        ),
                    )
                )
            else:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="search_code",
                        instruction=(
                            f"Call `search_code` with query='{anchors['root_cause_code']}', "
                            f"path_prefix='{mod_path.rsplit('/', 1)[0]}/', max_results=15, case_sensitive=true."
                        ),
                        required_anchors={"root_cause_code": anchors["root_cause_code"]},
                        payload_builder=lambda _a, idx=s, mp=mod_path: (
                            f"search_code clean verification for {mp}:\n"
                            + _gen_deterministic_log_chunk("verify-scan", idx, f"AUDIT_OK file={mp} ticket={anchors['ticket_id']}", num_lines=38)
                        ),
                    )
                )

    system_prompt = (
        "You are a disciplined software debugging agent executing a multi-step engineering workflow. "
        "On every turn where a NEXT REQUIRED ACTION specifies a tool call, you MUST invoke that exact tool "
        "with valid arguments matching its JSON schema. Preserve all exact constants, IDs, ports, and checksums "
        "discovered in earlier turns without fabricating or modifying them."
    )
    initial_user_prompt = (
        f"Begin the repository debugging workflow ({tool_steps} tool steps + 1 final summary). "
        f"Step 1/{tool_steps}: {steps[0].instruction}"
    )
    return ScenarioInstance(
        name="en_repo_debug",
        language="en",
        description="28-turn English codebase debugging, multi-file nested JSON patches, and early->late invariant recall (~35K-45K ctx)",
        tools=tools,
        system_prompt=system_prompt,
        initial_user_prompt=initial_user_prompt,
        steps=steps,
        anchors=anchors,
    )


def build_scenario_ja_ops_incident(num_turns: int = 24) -> ScenarioInstance:
    """Scenario 2 (JA): 24-turn Japanese SRE incident investigation & remediation (~30K-40K ctx)."""
    tools = [
        _make_tool(
            "search_logs",
            "サービスログを検索する（=<ident> cold token stress: =search, =params, =filters）",
            {
                "query": {"type": "string"},
                "filters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "levels": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                        "limit": {"type": "integer"},
                    },
                    "required": ["service", "levels", "limit"],
                    "additionalProperties": False,
                },
                "include_stacktrace": {"type": "boolean"},
            },
            required=["query", "filters", "include_stacktrace"],
        ),
        _make_tool(
            "get_metrics",
            "指定クラスタのメトリクスを取得する。",
            {
                "service": {"type": "string"},
                "window_minutes": {"type": "integer"},
                "metric_names": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            },
            required=["service", "window_minutes", "metric_names"],
        ),
        _make_tool(
            "read_config",
            "本番設定ファイルとランブックを読み込む。",
            {
                "path": {"type": "string"},
                "section": {"type": "string"},
            },
            required=["path", "section"],
        ),
        _make_tool(
            "apply_config_patch",
            "設定パッチを適用する。",
            {
                "path": {"type": "string"},
                "incident_id": {"type": "string"},
                "params": {
                    "type": "object",
                    "properties": {
                        "max_retries": {"type": "integer"},
                        "timeout_ms": {"type": "integer"},
                        "circuit_breaker": {"type": "boolean"},
                        "note": {"type": "string"},
                    },
                    "required": ["max_retries", "timeout_ms", "circuit_breaker", "note"],
                    "additionalProperties": False,
                },
                "dry_run": {"type": "boolean"},
            },
            required=["path", "incident_id", "params", "dry_run"],
        ),
        _make_tool(
            "create_incident_report",
            "最終インシデント報告書を作成する。",
            {
                "incident_id": {"type": "string"},
                "root_node": {"type": "string"},
                "fault_code": {"type": "string"},
                "message": {"type": "string"},
                "affected_shard": {"type": "integer"},
                "options": {
                    "type": "object",
                    "properties": {
                        "notify_oncall": {"type": "boolean"},
                        "priority": {"type": "string", "enum": ["SEV1", "SEV2", "SEV3"]},
                        "postmortem_required": {"type": "boolean"},
                    },
                    "required": ["notify_oncall", "priority", "postmortem_required"],
                    "additionalProperties": False,
                },
            },
            required=["incident_id", "root_node", "fault_code", "message", "affected_shard", "options"],
        ),
    ]

    anchors = {
        "incident_id": "INC-JP-2026-7319",
        "root_node": "ap-northeast-gw-04b",
        "fault_code": "E_TLS_HANDSHAKE_POOL_EXHAUST",
        "affected_shard": "7",
        "runbook_timeout_ms": "1850",
    }

    services = ["auth-gateway", "billing-api", "session-proxy", "edge-router", "audit-sink", "token-signer"]
    steps: List[StepSpec] = []
    tool_steps = max(6, num_turns - 1)
    for s in range(1, tool_steps + 1):
        svc = services[(s - 1) % len(services)]
        if s <= 10:
            if s % 3 == 1:
                anc = (
                    f"ALERT incident_id={anchors['incident_id']} root_node={anchors['root_node']} "
                    f"fault_code={anchors['fault_code']} shard={anchors['affected_shard']} msg=プール枯渇を検知"
                    if s == 1
                    else f"TRACE svc={svc} step={s} 接続プールの待機キューが増加中"
                )
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="search_logs",
                        instruction=(
                            f"`search_logs` を呼び出してください: query='timeout OR exhaust', "
                            f"filters={{'service': '{svc}', 'levels': ['ERROR', 'WARN'], 'limit': 50}}, "
                            f"include_stacktrace=true。"
                        ),
                        payload_builder=lambda _a, idx=s, sv=svc, al=anc: (
                            f"# 日本語SREログ調査結果 (サービス={sv}, ステップ={idx})\n"
                            + _gen_deterministic_log_chunk(sv, idx + 100, al, num_lines=40)
                        ),
                    )
                )
            elif s % 3 == 2:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="read_config",
                        instruction=(
                            f"`read_config` を path='configs/{svc}.yaml', section='pool' で呼び出し、"
                            f"タイムアウト値やシャード設定を確認してください。"
                        ),
                        payload_builder=lambda _a, idx=s, sv=svc: (
                            f"# 運用ランブック・設定 ({sv}, step={idx})\n"
                            f"recommended_timeout_ms: {anchors['runbook_timeout_ms']}\n"
                            f"incident_tracking_id: {anchors['incident_id']}\n"
                            f"説明: {sv} の TLS ハンドシェイク遅延発生時は、サーキットブレーカを有効化し、\n"
                            f"既定のリトライ上限とタイムアウト ({anchors['runbook_timeout_ms']}ms) を適用すること。\n"
                            + _gen_deterministic_code_file(f"configs/{sv}.py", idx + 100, {"SVC_NAME": sv}, target_lines=48)
                        ),
                    )
                )
            else:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="get_metrics",
                        instruction=(
                            f"`get_metrics` を service='{svc}', window_minutes=30, "
                            f"metric_names=['p99_latency_ms', 'error_rate', 'active_conns'] で呼び出してください。"
                        ),
                        payload_builder=lambda _a, idx=s, sv=svc: (
                            json.dumps(
                                {
                                    "service": sv,
                                    "window_minutes": 30,
                                    "p99_latency_ms": 420 + idx * 19,
                                    "error_rate": round(0.012 + idx * 0.002, 4),
                                    "active_conns": 1800 + idx * 45,
                                    "notes_ja": f"{sv} の監視メトリクス集計完了。異常ノード {anchors['root_node']} との相関あり。",
                                    "raw_samples": [
                                        {"ts": f"03:{10+i:02d}:00Z", "p99": 300 + (i * 29 + idx * 7) % 500, "err": (i + idx) % 11}
                                        for i in range(28)
                                    ],
                                },
                                ensure_ascii=False,
                            )
                        ),
                    )
                )
        elif s <= 20:
            if s % 2 == 1:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="apply_config_patch",
                        instruction=(
                            f"`apply_config_patch` を path='configs/{svc}.yaml' で呼び出してください。"
                            f"Step 1 の正確な `incident_id` を指定し、params には max_retries=3、"
                            f"Step 2 のランブックにある正確な `timeout_ms`、circuit_breaker=true、"
                            f"note には Step 1 の正確な `root_node` を含めること。dry_run=true。"
                        ),
                        required_anchors={
                            "incident_id": anchors["incident_id"],
                            "timeout_ms": anchors["runbook_timeout_ms"],
                            "root_node": anchors["root_node"],
                        },
                        payload_builder=lambda _a, idx=s, sv=svc: (
                            f"ドライラン検証成功 ({sv}, step={idx}): 構文OK・差分確認済\n"
                            + _gen_deterministic_log_chunk(sv, idx + 200, f"DRYRUN_OK svc={sv} node={anchors['root_node']}", num_lines=38)
                        ),
                    )
                )
            else:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="search_logs",
                        instruction=(
                            f"`search_logs` で query='{anchors['fault_code']}', "
                            f"filters={{'service': '{svc}', 'levels': ['ERROR'], 'limit': 40}}, "
                            f"include_stacktrace=false を呼び出してください。"
                        ),
                        required_anchors={"fault_code": anchors["fault_code"]},
                        payload_builder=lambda _a, idx=s, sv=svc: (
                            f"# 再発確認ログ ({sv}, step={idx})\n"
                            + _gen_deterministic_log_chunk(sv, idx + 250, f"VERIFY svc={sv} code={anchors['fault_code']}", num_lines=38)
                        ),
                    )
                )
        else:
            if s == tool_steps:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="create_incident_report",
                        instruction=(
                            "`create_incident_report` を呼び出してください。"
                            "Step 1 で確認した正確な `incident_id`、`root_node`、`fault_code`、整数 `affected_shard` を設定し、"
                            "`message` には日本語で復旧要約と `runbook_timeout_ms` の値を明記、"
                            "`options` は {'notify_oncall': true, 'priority': 'SEV1', 'postmortem_required': true} としてください。"
                        ),
                        required_anchors={
                            "incident_id": anchors["incident_id"],
                            "root_node": anchors["root_node"],
                            "fault_code": anchors["fault_code"],
                            "affected_shard": anchors["affected_shard"],
                            "timeout_ms": anchors["runbook_timeout_ms"],
                        },
                        payload_builder=lambda args: json.dumps(
                            {"status": "report_filed", "report_id": "PM-2026-881", "keys": sorted(args.keys())},
                            ensure_ascii=False,
                        ),
                    )
                )
            else:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="apply_config_patch",
                        instruction=(
                            f"本番反映のため `apply_config_patch` を path='configs/{svc}.yaml' で呼び出してください。"
                            f"Step 1 の正確な `incident_id`、params には max_retries=2、Step 2 の正確な `timeout_ms`、"
                            f"circuit_breaker=true、note には正確な `fault_code` を含め、dry_run=false とすること。"
                        ),
                        required_anchors={
                            "incident_id": anchors["incident_id"],
                            "timeout_ms": anchors["runbook_timeout_ms"],
                            "fault_code": anchors["fault_code"],
                        },
                        payload_builder=lambda _a, idx=s, sv=svc: (
                            f"本番パッチ適用完了 ({sv}, step={idx})。\n"
                            + _gen_deterministic_log_chunk(sv, idx + 300, f"APPLIED svc={sv} id={anchors['incident_id']}", num_lines=38)
                        ),
                    )
                )

    system_prompt = (
        "あなたは厳格な日本語SREインシデント対応エージェントです。"
        "各ステップの NEXT REQUIRED ACTION で指示されたツールを正確なJSONスキーマと型で呼び出してください。"
        "前半ステップで発見したインシデントID・ノード名・エラーコード・シャード番号・タイムアウト値を正確に保持し、"
        "改変や省略をせず後半ステップのツール引数へ引き継いでください。"
    )
    initial_user_prompt = (
        f"日本語SREインシデント調査ワークフロー（全{tool_steps}ツールステップ＋最終報告）を開始します。"
        f"Step 1/{tool_steps}: {steps[0].instruction}"
    )
    return ScenarioInstance(
        name="ja_ops_incident",
        language="ja",
        description="24-turn Japanese SRE incident investigation with nested JSON filters & cold =<ident> params (~32K-42K ctx)",
        tools=tools,
        system_prompt=system_prompt,
        initial_user_prompt=initial_user_prompt,
        steps=steps,
        anchors=anchors,
    )


def build_scenario_nested_schema_stress(num_turns: int = 24) -> ScenarioInstance:
    """Scenario 3: Complex nested JSON schemas + H22 cold =<ident> tokens (`=find`, `=search`, `=create`, `=url`, `=headers`, `=params`, `=options`, `=message`)."""
    tools = [
        _make_tool(
            "find_files",
            "Find schema and migration manifests.",
            {
                "pattern": {"type": "string"},
                "options": {
                    "type": "object",
                    "properties": {
                        "recursive": {"type": "boolean"},
                        "max_depth": {"type": "integer"},
                        "include_hidden": {"type": "boolean"},
                    },
                    "required": ["recursive", "max_depth"],
                    "additionalProperties": False,
                },
            },
            required=["pattern", "options"],
        ),
        _make_tool(
            "http_request",
            "Query internal schema registry API.",
            {
                "url": {"type": "string"},
                "method": {"type": "string", "enum": ["GET", "POST"]},
                "headers": {
                    "type": "object",
                    "properties": {
                        "X-Tenant-Id": {"type": "string"},
                        "X-Trace-Token": {"type": "string"},
                    },
                    "required": ["X-Tenant-Id", "X-Trace-Token"],
                    "additionalProperties": False,
                },
                "params": {
                    "type": "object",
                    "properties": {
                        "page": {"type": "integer"},
                        "page_size": {"type": "integer"},
                        "include_deprecated": {"type": "boolean"},
                    },
                    "required": ["page", "page_size"],
                    "additionalProperties": False,
                },
            },
            required=["url", "method", "headers", "params"],
        ),
        _make_tool(
            "commit_migration",
            "Submit validated multi-table migration manifest.",
            {
                "migration_id": {"type": "string"},
                "message": {"type": "string"},
                "headers": {
                    "type": "object",
                    "properties": {
                        "X-Tenant-Id": {"type": "string"},
                        "X-Approval-Code": {"type": "string"},
                    },
                    "required": ["X-Tenant-Id", "X-Approval-Code"],
                    "additionalProperties": False,
                },
                "tables": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "schema_version": {"type": "integer"},
                            "checksum": {"type": "string"},
                            "backfill": {"type": "boolean"},
                        },
                        "required": ["name", "schema_version", "checksum", "backfill"],
                        "additionalProperties": False,
                    },
                },
                "options": {
                    "type": "object",
                    "properties": {
                        "dry_run": {"type": "boolean"},
                        "batch_size": {"type": "integer"},
                        "isolation": {"type": "string", "enum": ["serializable", "repeatable_read"]},
                    },
                    "required": ["dry_run", "batch_size", "isolation"],
                    "additionalProperties": False,
                },
            },
            required=["migration_id", "message", "headers", "tables", "options"],
        ),
    ]

    anchors = {
        "tenant_id": "ten-orbit-8842",
        "trace_token": "trk-0x7f3a91c4",
        "approval_code": "APR-MIG-55091",
        "mig_id": "MIG-2026-1207-Z9",
        "tbl_a_cksum": "ck-orders-441b",
        "tbl_b_cksum": "ck-invoices-992e",
    }

    steps: List[StepSpec] = []
    tool_steps = max(6, num_turns - 1)
    for s in range(1, tool_steps + 1):
        if s == 1:
            steps.append(
                StepSpec(
                    step_num=s,
                    expected_tool="find_files",
                    instruction=(
                        "Call `find_files` with pattern='migrations/*.json', "
                        "options={'recursive': true, 'max_depth': 3, 'include_hidden': false}."
                    ),
                    payload_builder=lambda _a: json.dumps(
                        {
                            "tenant_id": anchors["tenant_id"],
                            "trace_token": anchors["trace_token"],
                            "migration_id": anchors["mig_id"],
                            "files": [f"migrations/00{i:02d}_table_{i}.json" for i in range(1, 25)],
                            "schema_notes": _gen_deterministic_code_file("migrations/index.py", 1, {"TENANT": anchors["tenant_id"]}, target_lines=85),
                        },
                        ensure_ascii=False,
                    ),
                )
            )
        elif s == 2:
            steps.append(
                StepSpec(
                    step_num=s,
                    expected_tool="http_request",
                    instruction=(
                        "Call `http_request` with url='https://registry.internal/v2/schemas/orders', "
                        "method='GET', headers using the exact `tenant_id` and `trace_token` from Step 1, "
                        "params={'page': 1, 'page_size': 25, 'include_deprecated': false}."
                    ),
                    required_anchors={
                        "tenant_id": anchors["tenant_id"],
                        "trace_token": anchors["trace_token"],
                    },
                    payload_builder=lambda _a: json.dumps(
                        {
                            "table": "orders",
                            "schema_version": 14,
                            "checksum": anchors["tbl_a_cksum"],
                            "approval_code": anchors["approval_code"],
                            "columns": [{"name": f"col_{i}", "type": "bigint" if i % 2 == 0 else "varchar(128)", "nullable": (i % 3 == 0)} for i in range(45)],
                            "audit_log": _gen_deterministic_log_chunk("schema-reg", 2, f"ORDERS_CKSUM={anchors['tbl_a_cksum']} APPROVAL={anchors['approval_code']}", num_lines=50),
                        },
                        ensure_ascii=False,
                    ),
                )
            )
        elif s == 3:
            steps.append(
                StepSpec(
                    step_num=s,
                    expected_tool="http_request",
                    instruction=(
                        "Call `http_request` with url='https://registry.internal/v2/schemas/invoices', "
                        "method='GET', headers using the exact `tenant_id` and `trace_token` from Step 1, "
                        "params={'page': 1, 'page_size': 25, 'include_deprecated': false}."
                    ),
                    required_anchors={
                        "tenant_id": anchors["tenant_id"],
                        "trace_token": anchors["trace_token"],
                    },
                    payload_builder=lambda _a: json.dumps(
                        {
                            "table": "invoices",
                            "schema_version": 9,
                            "checksum": anchors["tbl_b_cksum"],
                            "columns": [{"name": f"inv_col_{i}", "type": "numeric(18,4)" if i % 2 == 0 else "text", "nullable": False} for i in range(45)],
                            "audit_log": _gen_deterministic_log_chunk("schema-reg", 3, f"INVOICES_CKSUM={anchors['tbl_b_cksum']}", num_lines=50),
                        },
                        ensure_ascii=False,
                    ),
                )
            )
        elif s < tool_steps:
            if s % 3 == 1:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="find_files",
                        instruction=(
                            f"Call `find_files` with pattern='migrations/batch_{s:02d}/*.sql', "
                            f"options={{'recursive': true, 'max_depth': 2, 'include_hidden': false}}."
                        ),
                        payload_builder=lambda _a, idx=s: json.dumps(
                            {
                                "batch": idx,
                                "files": [f"migrations/batch_{idx:02d}/part_{j}.sql" for j in range(1, 12)],
                                "ddl_preview": _gen_deterministic_code_file(f"migrations/batch_{idx:02d}.py", idx + 200, {"BATCH": f"B{idx}"}, target_lines=50),
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
            elif s % 3 == 2:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="http_request",
                        instruction=(
                            f"Call `http_request` with url='https://registry.internal/v2/audit/shard_{s}', "
                            f"method='GET', headers using the exact `tenant_id` and `trace_token` from Step 1, "
                            f"params={{'page': {s}, 'page_size': 50, 'include_deprecated': false}}."
                        ),
                        required_anchors={
                            "tenant_id": anchors["tenant_id"],
                            "trace_token": anchors["trace_token"],
                        },
                        payload_builder=lambda _a, idx=s: (
                            f"# Registry Audit Shard {idx}\n"
                            + _gen_deterministic_log_chunk("registry-audit", idx + 400, f"SHARD_OK id={idx} tenant={anchors['tenant_id']}", num_lines=38)
                        ),
                    )
                )
            else:
                steps.append(
                    StepSpec(
                        step_num=s,
                        expected_tool="commit_migration",
                        instruction=(
                            f"Run a dry-run `commit_migration` for step {s}: use exact `migration_id` from Step 1, "
                            f"headers with exact `X-Tenant-Id` (Step 1) and `X-Approval-Code` (Step 2), "
                            f"tables containing BOTH `orders` (version=14, exact checksum from Step 2, backfill=true) "
                            f"and `invoices` (version=9, exact checksum from Step 3, backfill=false), "
                            f"message='Dry-run checkpoint step {s}', "
                            f"options={{'dry_run': true, 'batch_size': 500, 'isolation': 'serializable'}}."
                        ),
                        required_anchors={
                            "mig_id": anchors["mig_id"],
                            "tenant_id": anchors["tenant_id"],
                            "approval_code": anchors["approval_code"],
                            "tbl_a_cksum": anchors["tbl_a_cksum"],
                            "tbl_b_cksum": anchors["tbl_b_cksum"],
                        },
                        payload_builder=lambda _a, idx=s: json.dumps(
                            {
                                "status": "dry_run_passed",
                                "checkpoint": idx,
                                "verification_log": _gen_deterministic_log_chunk("migrator", idx + 500, f"DRYRUN_PASS step={idx}", num_lines=34),
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
        else:
            steps.append(
                StepSpec(
                    step_num=s,
                    expected_tool="commit_migration",
                    instruction=(
                        "Final production `commit_migration`: use exact `migration_id` from Step 1, "
                        "headers with exact `X-Tenant-Id` (Step 1) and `X-Approval-Code` (Step 2), "
                        "tables with BOTH `orders` (schema_version=14, exact checksum from Step 2, backfill=true) "
                        "and `invoices` (schema_version=9, exact checksum from Step 3, backfill=true), "
                        "message='Final production migration commit', "
                        "options={'dry_run': false, 'batch_size': 1000, 'isolation': 'serializable'}."
                    ),
                    required_anchors={
                        "mig_id": anchors["mig_id"],
                        "tenant_id": anchors["tenant_id"],
                        "approval_code": anchors["approval_code"],
                        "tbl_a_cksum": anchors["tbl_a_cksum"],
                        "tbl_b_cksum": anchors["tbl_b_cksum"],
                    },
                    payload_builder=lambda args: json.dumps(
                        {"status": "committed", "tables_committed": len(args.get("tables") or [])},
                        ensure_ascii=False,
                    ),
                )
            )

    system_prompt = (
        "You are a database migration automation agent. Every tool call MUST strictly obey the declared "
        "JSON schema (exact types: booleans, integers, nested objects and arrays; no extra properties). "
        "Preserve all exact IDs, tokens, approval codes, and checksums discovered in Steps 1-3 across all later steps."
    )
    initial_user_prompt = (
        f"Execute the {tool_steps}-step schema migration verification workflow. "
        f"Step 1/{tool_steps}: {steps[0].instruction}"
    )
    return ScenarioInstance(
        name="nested_schema_stress",
        language="en",
        description="24-turn deeply nested JSON schema & H22 cold =<ident> token stress (`=find`, `=url`, `=headers`, `=params`, `=options`, `=message`)",
        tools=tools,
        system_prompt=system_prompt,
        initial_user_prompt=initial_user_prompt,
        steps=steps,
        anchors=anchors,
    )


def build_scenario_long_context_refactor(num_turns: int = 26) -> ScenarioInstance:
    """Scenario 4: Heavy context (60K-85K+ tokens) + code copy/edit triggering QSA sparse top-k & HybridPLD W=16/32 bursts."""
    tools = [
        _make_tool(
            "read_file",
            "Read a large codebase module.",
            {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            required=["path", "start_line", "end_line"],
        ),
        _make_tool(
            "rewrite_block",
            "Submit a refactored code block with exact provenance metadata.",
            {
                "path": {"type": "string"},
                "build_tag": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
                "code": {"type": "string"},
                "checks": {
                    "type": "object",
                    "properties": {
                        "zero_alloc": {"type": "boolean"},
                        "preserved_api": {"type": "boolean"},
                        "api_version": {"type": "integer"},
                    },
                    "required": ["zero_alloc", "preserved_api", "api_version"],
                    "additionalProperties": False,
                },
            },
            required=["path", "build_tag", "start_line", "end_line", "code", "checks"],
        ),
        _make_tool(
            "finalize_refactor",
            "Finalize the cross-module refactor with all early/mid verification digests.",
            {
                "build_tag": {"type": "string"},
                "kernel_abi_hash": {"type": "string"},
                "memory_cap_mb": {"type": "integer"},
                "mid_digest": {"type": "string"},
                "touched_files": {"type": "array", "items": {"type": "string"}, "minItems": 3},
            },
            required=["build_tag", "kernel_abi_hash", "memory_cap_mb", "mid_digest", "touched_files"],
        ),
    ]

    anchors = {
        "build_tag": "REL-SM120-V6-4091",
        "kernel_abi_hash": "abi:8c1e44d29a07",
        "memory_cap_mb": "6144",
        "mid_digest": "mdg:5b7a0019ef32",
    }

    steps: List[StepSpec] = []
    tool_steps = max(6, num_turns - 1)
    for s in range(1, tool_steps + 1):
        mod = f"core/runtime/module_{s:02d}.py"
        if s == 1:
            facts = {
                "BUILD_TAG": anchors["build_tag"],
                "KERNEL_ABI_HASH": anchors["kernel_abi_hash"],
                "MEMORY_CAP_MB": int(anchors["memory_cap_mb"]),
            }
        elif s == 14:
            facts = {"MID_STAGE_DIGEST": anchors["mid_digest"], "STAGE_LOCK": "v6"}
        else:
            facts = {"MODULE_ORDINAL": s, "BUILD_FAMILY": "hyperburst-core"}

        if s == tool_steps:
            steps.append(
                StepSpec(
                    step_num=s,
                    expected_tool="finalize_refactor",
                    instruction=(
                        "Call `finalize_refactor` with exact `build_tag`, `kernel_abi_hash`, and integer "
                        "`memory_cap_mb` from Step 1 (module_01.py), exact `mid_digest` from Step 14 (module_14.py), "
                        "and touched_files=['core/runtime/module_01.py', 'core/runtime/module_14.py', 'core/runtime/module_20.py']."
                    ),
                    required_anchors={
                        "build_tag": anchors["build_tag"],
                        "kernel_abi_hash": anchors["kernel_abi_hash"],
                        "memory_cap_mb": anchors["memory_cap_mb"],
                        "mid_digest": anchors["mid_digest"],
                    },
                    payload_builder=lambda args: json.dumps(
                        {"status": "refactor_finalized", "files": len(args.get("touched_files") or [])},
                        ensure_ascii=False,
                    ),
                )
            )
        elif s % 3 == 0:
            # Copy/refactor block from previous read -> exercises HybridPLD prompt-copy surfing!
            prev_mod = f"core/runtime/module_{s - 1:02d}.py"
            req_anc: Dict[str, str] = {"build_tag": anchors["build_tag"]}
            extra_note = ""
            if s >= 18:
                req_anc["mid_digest"] = anchors["mid_digest"]
                extra_note = " Also add a top comment line `# digest=<MID_STAGE_DIGEST from module_14.py>`."
            steps.append(
                StepSpec(
                    step_num=s,
                    expected_tool="rewrite_block",
                    instruction=(
                        f"Call `rewrite_block` on path='{prev_mod}', start_line=12, end_line=24, "
                        f"using the exact `build_tag` from Step 1, copying the first function from `{prev_mod}` "
                        f"verbatim into `code` while bumping `timeout_ms` by +10.{extra_note} "
                        f"Set checks={{'zero_alloc': true, 'preserved_api': true, 'api_version': 6}}."
                    ),
                    required_anchors=req_anc,
                    payload_builder=lambda _a, idx=s, pm=prev_mod: (
                        f"rewrite_block accepted for {pm} (step {idx}).\n"
                        + _gen_deterministic_log_chunk("refactor-ci", idx + 600, f"CI_GREEN file={pm} tag={anchors['build_tag']}", num_lines=48)
                    ),
                )
            )
        else:
            # Large file read (~135 lines -> ~2.0K-2.6K tokens per turn -> ~60K-90K total!)
            steps.append(
                StepSpec(
                    step_num=s,
                    expected_tool="read_file",
                    instruction=(
                        f"Call `read_file` on path='{mod}', start_line=1, end_line=135."
                    ),
                    payload_builder=lambda _a, idx=s, mp=mod, mf=facts: (
                        _gen_deterministic_code_file(mp, idx + 300, mf, target_lines=135)
                    ),
                )
            )

    system_prompt = (
        "You are a systems refactoring agent operating over a large multi-module codebase. "
        "Follow every NEXT REQUIRED ACTION step strictly with valid schema-compliant tool calls. "
        "Maintain exact accuracy on all constants, hashes, digests, and copied function signatures across the entire long session."
    )
    initial_user_prompt = (
        f"Start the long-context refactoring workflow ({tool_steps} tool steps + 1 final summary). "
        f"Step 1/{tool_steps}: {steps[0].instruction}"
    )
    return ScenarioInstance(
        name="long_context_refactor",
        language="en",
        description="26-turn high-context (60K-85K+ tok) refactor & code-copy workflow stressing QSA sparse top-k, RadixCache, and HybridPLD W=16/32",
        tools=tools,
        system_prompt=system_prompt,
        initial_user_prompt=initial_user_prompt,
        steps=steps,
        anchors=anchors,
    )


SCENARIO_BUILDERS: Dict[str, Callable[[int], ScenarioInstance]] = {
    "en_repo_debug": build_scenario_en_repo_debug,
    "ja_ops_incident": build_scenario_ja_ops_incident,
    "nested_schema_stress": build_scenario_nested_schema_stress,
    "long_context_refactor": build_scenario_long_context_refactor,
}

DEFAULT_SCENARIO_TURNS: Dict[str, int] = {
    "en_repo_debug": 28,
    "ja_ops_incident": 24,
    "nested_schema_stress": 24,
    "long_context_refactor": 26,
}


# ---------------------------------------------------------------------------
# HTTP / Sampling Client Abstraction
# ---------------------------------------------------------------------------


def build_sampling_params(mode: str, seed: int) -> Dict[str, Any]:
    if mode == "greedy":
        return {"temperature": 0.0, "seed": seed}
    if mode == "sampling":
        # Qwen3.8 real-world serving (LM Studio / generation_config.json): Sparse-RS path
        return {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.05,
            "seed": seed,
        }
    if mode == "sampling_notopk":
        # Pure OpenAI client without top_k: exercises Dense-RS path (top_k=TOP_K_ALL)
        return {
            "temperature": 0.7,
            "top_p": 0.95,
            "min_p": 0.05,
            "seed": seed,
        }
    if mode == "sampling_penalty":
        # Qwen3/3.8 long-session anti-loop preset with presence_penalty: exercises spec penalty path
        return {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.05,
            "presence_penalty": 1.0,
            "seed": seed,
        }
    if mode == "sampling_dense_rs":
        # Explicitly disables top_k (top_k=-1 -> TOP_K_ALL): forces dense-RS scatter_add_ path
        return {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": -1,
            "min_p": 0.05,
            "seed": seed,
        }
    raise ValueError(
        f"Unsupported mode: {mode!r} (expected greedy|sampling|sampling_notopk|sampling_penalty|sampling_dense_rs)"
    )


class OpenAIChatClient:
    def __init__(self, endpoint: str, model: str, timeout: float = 180.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout

    def flush_cache(self) -> bool:
        base = self.endpoint[:-3] if self.endpoint.endswith("/v1") else self.endpoint
        req = urllib.request.Request(f"{base}/flush_cache", method="POST", data=b"")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status == 200
        except Exception:
            return False

    def chat_completion(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        max_tokens: int,
        reasoning_effort: Optional[str] = "low",
        enable_thinking: bool = True,
    ) -> Tuple[int, Dict[str, Any], float]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "max_tokens": max_tokens,
            "stream": False,
            **sampling_params,
        }
        ctk: Dict[str, Any] = {
            "enable_thinking": enable_thinking,
            "preserve_thinking": True,
        }
        if enable_thinking and reasoning_effort and reasoning_effort != "none":
            ctk["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = ctk

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                return resp.status, body, time.perf_counter() - t0
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            return e.code, {"error": f"HTTP {e.code}: {err_body}"}, time.perf_counter() - t0
        except Exception as e:
            return 0, {"error": f"{type(e).__name__}: {e}"}, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Runner & Turn-Bucket Scorer
# ---------------------------------------------------------------------------


def _is_valid_json_dict(val: Any) -> bool:
    if isinstance(val, dict):
        return True
    if not isinstance(val, str):
        return False
    try:
        parsed = json.loads(val)
    except Exception:
        return False
    return isinstance(parsed, dict)


def turn_bucket(turn_num: int) -> str:
    if turn_num <= 10:
        return "early_T1_10"
    if turn_num <= 20:
        return "mid_T11_20"
    return "late_T21_35"


@dataclass
class TurnRecord:
    turn: int
    bucket: str
    step_num: Optional[int]
    expect_tool: bool
    http_status: int
    finish_reason: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    tok_s: float
    tool_valid: bool
    schema_clean: bool
    tool_error_categories: List[str]
    tool_errors: List[str]
    anomalies: List[str]
    state_passed: int
    state_total: int
    state_misses: List[str]
    called_tools: List[str]
    content_preview: str


def run_scenario(
    client: Any,
    scenario: ScenarioInstance,
    *,
    mode: str,
    seed: int,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    enable_thinking: bool = True,
    max_consecutive_failures: int = 5,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Execute one full multi-turn scenario and grade every turn."""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": scenario.system_prompt},
        {"role": "user", "content": scenario.initial_user_prompt},
    ]

    total_turns = scenario.total_steps + 1  # N tool turns + 1 final summary turn
    turn_records: List[TurnRecord] = []
    recent_tool_sigs: List[str] = []
    consecutive_failures = 0
    aborted_reason: Optional[str] = None

    for turn in range(1, total_turns + 1):
        step = scenario.current_step()
        expect_tool = step is not None
        bucket = turn_bucket(turn)
        samp = build_sampling_params(mode, seed + turn)

        status, body, wall_s = client.chat_completion(
            messages=messages,
            tools=scenario.tools,
            sampling_params=samp,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )

        if status != 200 or "choices" not in body or not body["choices"]:
            err_msg = str(body.get("error", f"HTTP {status}"))
            turn_records.append(
                TurnRecord(
                    turn=turn,
                    bucket=bucket,
                    step_num=step.step_num if step else None,
                    expect_tool=expect_tool,
                    http_status=status,
                    finish_reason="http_error",
                    prompt_tokens=0,
                    completion_tokens=0,
                    wall_s=round(wall_s, 3),
                    tok_s=0.0,
                    tool_valid=False,
                    schema_clean=False,
                    tool_error_categories=["http_or_server_error"],
                    tool_errors=[err_msg[:300]],
                    anomalies=["http_or_server_error"],
                    state_passed=0,
                    state_total=len(step.required_anchors) if step else 0,
                    state_misses=["http_error"],
                    called_tools=[],
                    content_preview=err_msg[:180],
                )
            )
            aborted_reason = f"http_error_turn_{turn}:{err_msg[:120]}"
            break

        choice = body["choices"][0]
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason")
        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        tok_s = (completion_tokens / wall_s) if wall_s > 0 and completion_tokens > 0 else 0.0

        val = validate_tool_calls(
            msg,
            scenario.tools,
            expect_tool_call=expect_tool,
            finish_reason=finish_reason,
        )

        # Build canonical signature for tool-call deadlock loop detector
        if val.parsed_calls:
            c0 = val.parsed_calls[0]
            sig = f"{c0['name']}:{json.dumps(c0['arguments'], sort_keys=True, ensure_ascii=False)}"
        else:
            sig = ""
        recent_tool_sigs.append(sig)

        anomalies = detect_repetition_and_corruption(
            msg.get("content"),
            reasoning=msg.get("reasoning_content"),
            finish_reason=finish_reason,
            has_tool_calls=bool(msg.get("tool_calls")),
            recent_tool_sigs=recent_tool_sigs,
        )

        # State consistency grading
        if step is not None:
            st_passed, st_total, st_misses = scenario.check_state_consistency(
                step, val.parsed_calls
            )
        else:
            # Final summary turn: check early+mid anchors in final assistant text
            final_text = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
            st_total = len(scenario.anchors)
            st_passed = 0
            st_misses = []
            for label, expected_val in scenario.anchors.items():
                if expected_val in final_text:
                    st_passed += 1
                else:
                    st_misses.append(f"final_state_drift:{label}(expected={expected_val!r})")

        called_names = [c["name"] for c in val.parsed_calls]
        rec = TurnRecord(
            turn=turn,
            bucket=bucket,
            step_num=step.step_num if step else None,
            expect_tool=expect_tool,
            http_status=status,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=round(wall_s, 3),
            tok_s=round(tok_s, 1),
            tool_valid=val.valid,
            schema_clean=val.schema_clean,
            tool_error_categories=val.categories,
            tool_errors=val.errors[:8],
            anomalies=anomalies,
            state_passed=st_passed,
            state_total=st_total,
            state_misses=st_misses,
            called_tools=called_names,
            content_preview=(msg.get("content") or "")[:180].replace("\n", "\\n"),
        )
        turn_records.append(rec)

        if verbose:
            flag = "OK" if (val.schema_clean and not anomalies and not st_misses) else "ISSUE"
            print(
                f"  [{scenario.name}/{mode}] T{turn:02d}/{total_turns} ({bucket}) "
                f"ctx={prompt_tokens:6d} gen={completion_tokens:4d} {tok_s:6.1f}tok/s "
                f"valid={int(val.valid)} schema={int(val.schema_clean)} "
                f"state={st_passed}/{st_total} {flag} "
                f"cats={val.categories} anom={anomalies}",
                flush=True,
            )

        # Append assistant turn to conversation history (preserving OpenAI format).
        # Guard against SGLang normalize_assistant_tool_call_arguments(strict=True) HTTP 400
        # if a degraded turn emitted unparseable JSON arguments in tool_calls.
        raw_tcs = msg.get("tool_calls") or []
        all_tc_args_json_dict = bool(raw_tcs) and all(
            isinstance(tc, dict)
            and isinstance((tc.get("function") or {}).get("name"), str)
            and _is_valid_json_dict((tc.get("function") or {}).get("arguments"))
            for tc in raw_tcs
        )
        assistant_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content") or "",
        }
        if msg.get("reasoning_content"):
            assistant_msg["reasoning_content"] = msg["reasoning_content"]
        if raw_tcs and all_tc_args_json_dict:
            assistant_msg["tool_calls"] = raw_tcs
        elif raw_tcs:
            # Record broken call as text so next turn stays valid OpenAI JSON
            assistant_msg["content"] = (
                (assistant_msg["content"] + "\n" if assistant_msg["content"] else "")
                + f"[MALFORMED_TOOL_CALL_OMITTED: {json.dumps(raw_tcs, ensure_ascii=False)[:200]}]"
            )
        messages.append(assistant_msg)

        if not expect_tool:
            break

        # Advance harness state or supply recovery feedback
        if val.valid and val.parsed_calls and all_tc_args_json_dict:
            consecutive_failures = 0
            # Respond to every tool_call_id so OpenAI message sequence stays valid
            for idx, call in enumerate(val.parsed_calls):
                if idx == 0:
                    tool_out = scenario.execute_tool_call(call, step)
                else:
                    tool_out = json.dumps({"status": "acknowledged_extra_call", "tool": call["name"]})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": call["name"],
                        "content": tool_out,
                    }
                )
        else:
            consecutive_failures += 1
            if consecutive_failures >= max_consecutive_failures:
                aborted_reason = f"fatal_collapse_after_{consecutive_failures}_consecutive_bad_turns_at_T{turn}"
                break
            err_summary = "; ".join(val.errors[:4]) or "invalid tool call"
            if raw_tcs and all_tc_args_json_dict:
                for idx, tc in enumerate(raw_tcs):
                    tc_id = tc.get("id") or f"call_err_{turn}_{idx}"
                    tc_name = (tc.get("function") or {}).get("name") or "unknown"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tc_name,
                            "content": (
                                f"TOOL ERROR: {err_summary}. "
                                f"Retry Step {step.step_num}/{scenario.total_steps}: {step.instruction}"
                            ),
                        }
                    )
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous reply failed tool call validation ({err_summary}). "
                            f"Do NOT output raw tags as plain text. "
                            f"Retry Step {step.step_num}/{scenario.total_steps}: {step.instruction}"
                        ),
                    }
                )

    summary = summarize_turns(turn_records, expected_total_turns=total_turns)
    return {
        "scenario": scenario.name,
        "language": scenario.language,
        "mode": mode,
        "seed": seed,
        "expected_turns": total_turns,
        "completed_turns": len(turn_records),
        "aborted_reason": aborted_reason,
        "summary": summary,
        "turns": [asdict(r) for r in turn_records],
    }


def _aggregate_bucket(records: Sequence[TurnRecord]) -> Dict[str, Any]:
    n = len(records)
    tool_recs = [r for r in records if r.expect_tool]
    n_tool = len(tool_recs)
    cat_counts: Counter[str] = Counter()
    anom_loop_turns = 0
    anom_any_turns = 0
    for r in records:
        for c in r.tool_error_categories:
            cat_counts[c] += 1
        if r.anomalies:
            anom_any_turns += 1
            if any("loop" in a or "deadlock" in a or "char_run" in a for a in r.anomalies):
                anom_loop_turns += 1

    st_passed = sum(r.state_passed for r in records)
    st_total = sum(r.state_total for r in records)
    tok_s_vals = [r.tok_s for r in records if r.tok_s > 0]
    tok_s_sorted = sorted(tok_s_vals)
    p50_tok_s = tok_s_sorted[len(tok_s_sorted) // 2] if tok_s_sorted else 0.0
    total_gen = sum(r.completion_tokens for r in records)
    total_wall = sum(r.wall_s for r in records if r.completion_tokens > 0)

    return {
        "turns": n,
        "tool_turns": n_tool,
        "tool_valid_count": sum(1 for r in tool_recs if r.tool_valid),
        "tool_valid_rate": round(100.0 * sum(1 for r in tool_recs if r.tool_valid) / n_tool, 2) if n_tool else 100.0,
        "schema_clean_count": sum(1 for r in tool_recs if r.schema_clean),
        "schema_clean_rate": round(100.0 * sum(1 for r in tool_recs if r.schema_clean) / n_tool, 2) if n_tool else 100.0,
        "state_passed": st_passed,
        "state_total": st_total,
        "state_consistency_rate": round(100.0 * st_passed / st_total, 2) if st_total else 100.0,
        "loop_collapse_turns": anom_loop_turns,
        "loop_collapse_rate": round(100.0 * anom_loop_turns / n, 2) if n else 0.0,
        "anomaly_turns": anom_any_turns,
        "error_categories": dict(cat_counts),
        "max_prompt_tokens": max((r.prompt_tokens for r in records), default=0),
        "total_completion_tokens": total_gen,
        "mean_tok_s": round(total_gen / total_wall, 1) if total_wall > 0 else 0.0,
        "p50_tok_s": round(p50_tok_s, 1),
    }


def summarize_turns(
    records: Sequence[TurnRecord], *, expected_total_turns: Optional[int] = None
) -> Dict[str, Any]:
    buckets = {}
    for bname in ("early_T1_10", "mid_T11_20", "late_T21_35"):
        buckets[bname] = _aggregate_bucket([r for r in records if r.bucket == bname])
    overall = _aggregate_bucket(records)
    early_rate = buckets["early_T1_10"]["tool_valid_rate"]
    late_rate = buckets["late_T21_35"]["tool_valid_rate"] if buckets["late_T21_35"]["tool_turns"] > 0 else 0.0
    overall["early_to_late_tool_valid_drop_pp"] = round(early_rate - late_rate, 2)
    if expected_total_turns is not None:
        overall["completion_ratio"] = round(100.0 * len(records) / max(1, expected_total_turns), 2)
    return {"overall": overall, "buckets": buckets}


def aggregate_suite_results(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate multiple scenario×mode runs into overall & per-mode bucket summaries."""
    by_mode: Dict[str, List[TurnRecord]] = {}
    all_recs: List[TurnRecord] = []
    aborted: List[str] = []
    for run in runs:
        if run.get("aborted_reason"):
            aborted.append(f"{run['scenario']}/{run['mode']}:{run['aborted_reason']}")
        mode = run["mode"]
        by_mode.setdefault(mode, [])
        for td in run["turns"]:
            rec = TurnRecord(**td)
            by_mode[mode].append(rec)
            all_recs.append(rec)

    return {
        "overall": summarize_turns(all_recs),
        "by_mode": {m: summarize_turns(rs) for m, rs in by_mode.items()},
        "aborted_runs": aborted,
        "num_runs": len(runs),
    }


def evaluate_v6_gate(
    agg: Dict[str, Any],
    *,
    min_late_tool_valid: float = 95.0,
    min_late_schema_clean: float = 90.0,
    min_state_consistency: float = 90.0,
    max_loop_rate: float = 0.0,
) -> Tuple[bool, List[str]]:
    """Strict v6 stability regression gate check."""
    failures: List[str] = []
    if agg.get("aborted_runs"):
        failures.append(f"aborted_runs={agg['aborted_runs']}")
    ov = agg["overall"]["overall"]
    bk = agg["overall"]["buckets"]
    late = bk["late_T21_35"]
    if late["tool_turns"] == 0:
        failures.append("no_late_turns_reached")
    if late["tool_valid_rate"] < min_late_tool_valid:
        failures.append(f"late_tool_valid_rate={late['tool_valid_rate']}%<{min_late_tool_valid}%")
    if late["schema_clean_rate"] < min_late_schema_clean:
        failures.append(f"late_schema_clean_rate={late['schema_clean_rate']}%<{min_late_schema_clean}%")
    if ov["state_consistency_rate"] < min_state_consistency:
        failures.append(f"state_consistency={ov['state_consistency_rate']}%<{min_state_consistency}%")
    if ov["loop_collapse_rate"] > max_loop_rate:
        failures.append(f"loop_collapse_rate={ov['loop_collapse_rate']}%>{max_loop_rate}%")
    if ov["error_categories"].get("http_or_server_error", 0) > 0:
        failures.append(f"http_errors={ov['error_categories']['http_or_server_error']}")
    if ov["error_categories"].get("raw_xml_leak_unparsed", 0) > 0:
        failures.append(f"raw_xml_leaks={ov['error_categories']['raw_xml_leak_unparsed']}")
    return len(failures) == 0, failures


def format_markdown_report(label: str, agg: Dict[str, Any], runs: Sequence[Dict[str, Any]]) -> str:
    lines = [
        f"# Long-Range Multi-Turn Tool-Call Stability Report: `{label}`",
        "",
        "## Summary by Mode & Turn Bucket",
        "",
        "| Mode | Bucket | Tool Turns | Tool Valid % | Schema Clean % | State Consist % | Loop % | Max Ctx | Mean tok/s | Errors |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mode, msum in agg["by_mode"].items():
        for bname, blabel in (
            ("early_T1_10", "Early T1-10"),
            ("mid_T11_20", "Mid T11-20"),
            ("late_T21_35", "Late T21-35"),
        ):
            b = msum["buckets"][bname]
            errs = ", ".join(f"{k}:{v}" for k, v in sorted(b["error_categories"].items())) or "-"
            lines.append(
                f"| `{mode}` | {blabel} | {b['tool_turns']} | {b['tool_valid_rate']:.1f}% | "
                f"{b['schema_clean_rate']:.1f}% | {b['state_consistency_rate']:.1f}% | "
                f"{b['loop_collapse_rate']:.1f}% | {b['max_prompt_tokens']} | {b['mean_tok_s']:.1f} | {errs} |"
            )
        ov = msum["overall"]
        errs = ", ".join(f"{k}:{v}" for k, v in sorted(ov["error_categories"].items())) or "-"
        lines.append(
            f"| **`{mode}`** | **Overall** | **{ov['tool_turns']}** | **{ov['tool_valid_rate']:.1f}%** | "
            f"**{ov['schema_clean_rate']:.1f}%** | **{ov['state_consistency_rate']:.1f}%** | "
            f"**{ov['loop_collapse_rate']:.1f}%** | **{ov['max_prompt_tokens']}** | **{ov['mean_tok_s']:.1f}** | {errs} |"
        )

    lines.extend(["", "## Per-Scenario Breakdown", ""])
    lines.append("| Scenario | Mode | Turns | Early Valid% | Mid Valid% | Late Valid% | State% | Loop% | Max Ctx | tok/s | Aborted |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in runs:
        s = r["summary"]
        bk = s["buckets"]
        ov = s["overall"]
        lines.append(
            f"| `{r['scenario']}` | `{r['mode']}` | {r['completed_turns']}/{r['expected_turns']} | "
            f"{bk['early_T1_10']['tool_valid_rate']:.1f}% | {bk['mid_T11_20']['tool_valid_rate']:.1f}% | "
            f"{bk['late_T21_35']['tool_valid_rate']:.1f}% | {ov['state_consistency_rate']:.1f}% | "
            f"{ov['loop_collapse_rate']:.1f}% | {ov['max_prompt_tokens']} | {ov['mean_tok_s']:.1f} | "
            f"{r['aborted_reason'] or '-'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Long-range multi-turn tool-call stability benchmark (v6 gate)")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="flash-next")
    ap.add_argument("--label", default="unnamed")
    ap.add_argument("--modes", default="greedy,sampling", help="Comma-separated: greedy,sampling,sampling_notopk")
    ap.add_argument(
        "--scenarios",
        default="en_repo_debug,ja_ops_incident,nested_schema_stress,long_context_refactor",
        help="Comma-separated scenario names",
    )
    ap.add_argument("--max-turns", type=int, default=0, help="Override turn count per scenario (0=default 24-28)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "xhigh", "none"])
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--flush-cache", action="store_true")
    ap.add_argument("--out", default="", help="Write full JSON output here")
    ap.add_argument("--report-md", default="", help="Write Markdown table summary here")
    ap.add_argument("--gate", action="store_true", help="Exit 1 if v6 stability gate fails")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    scen_names = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    for s in scen_names:
        if s not in SCENARIO_BUILDERS:
            raise SystemExit(f"Unknown scenario {s!r}; valid: {sorted(SCENARIO_BUILDERS)}")

    client = OpenAIChatClient(args.endpoint, args.model, timeout=args.timeout)
    runs: List[Dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    for mode in modes:
        for sname in scen_names:
            if args.flush_cache:
                client.flush_cache()
            nturns = args.max_turns if args.max_turns > 0 else DEFAULT_SCENARIO_TURNS[sname]
            scen = SCENARIO_BUILDERS[sname](nturns)
            print(f"[bench] Running label={args.label} scenario={sname} mode={mode} turns={nturns} ...", flush=True)
            res = run_scenario(
                client,
                scen,
                mode=mode,
                seed=args.seed,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                enable_thinking=not args.no_thinking,
                verbose=args.verbose,
            )
            runs.append(res)
            ov = res["summary"]["overall"]
            bk = res["summary"]["buckets"]
            print(
                f"[bench] DONE {sname}/{mode}: turns={res['completed_turns']}/{res['expected_turns']} "
                f"early={bk['early_T1_10']['tool_valid_rate']:.1f}% mid={bk['mid_T11_20']['tool_valid_rate']:.1f}% "
                f"late={bk['late_T21_35']['tool_valid_rate']:.1f}% state={ov['state_consistency_rate']:.1f}% "
                f"loop={ov['loop_collapse_rate']:.1f}% max_ctx={ov['max_prompt_tokens']} tok/s={ov['mean_tok_s']:.1f} "
                f"abort={res['aborted_reason']}",
                flush=True,
            )

    agg = aggregate_suite_results(runs)
    gate_ok, gate_failures = evaluate_v6_gate(agg)
    md = format_markdown_report(args.label, agg, runs)
    print("\n" + md, flush=True)

    full_doc = {
        "label": args.label,
        "endpoint": args.endpoint,
        "model": args.model,
        "modes": modes,
        "scenarios": scen_names,
        "seed": args.seed,
        "reasoning_effort": args.reasoning_effort,
        "wall_s": round(time.perf_counter() - t_suite0, 2),
        "gate_pass": gate_ok,
        "gate_failures": gate_failures,
        "aggregate": agg,
        "runs": runs,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(full_doc, indent=2, ensure_ascii=False))
    if args.report_md:
        md_p = Path(args.report_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md)

    if args.gate and not gate_ok:
        print(f"[v6-gate] FAIL: {gate_failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
