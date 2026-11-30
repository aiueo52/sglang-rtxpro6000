# SPDX-License-Identifier: Apache-2.0
"""Check Bundle 2 defaults through the launcher's print mode."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRAFT_CONF = "SGLANG_OPT_DRAFT_STEP_FUSED_CONF"
MTP_GEMV = "SGLANG_MTP_FC_GEMV"


@pytest.mark.parametrize(
    "edition,overrides,expected",
    [
        pytest.param("hyperpro", {}, {DRAFT_CONF: "1", MTP_GEMV: "1"}, id="hyperpro"),
        pytest.param("normal", {}, {DRAFT_CONF: "1", MTP_GEMV: "1"}, id="normal"),
        pytest.param("hyperpro", {"HB_BUNDLE2": "0"}, {}, id="disabled"),
        pytest.param(
            "hyperpro", {MTP_GEMV: "0"}, {DRAFT_CONF: "1", MTP_GEMV: "0"}, id="override"
        ),
    ],
)
def test_bundle2_defaults(edition, overrides, expected):
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(ROOT),
        "PYTHON": sys.executable,
        "TARGET_MODEL": str(ROOT),
        "TOKEN_MAP": "none",
        "CONC": "8",
        "CUDA_VISIBLE_DEVICES": "",
        "FLASH_NEXT_ADMIN_API_KEY": "cpu-test-placeholder",
        "FLASH_NEXT_EDITION": edition,
    }
    env.update(overrides)
    result = subprocess.run(
        ["bash", str(ROOT / "serve-fast.sh"), "wa", "--print"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    launch_env = json.loads(result.stdout)["env"]
    bundle_env = {key: launch_env[key] for key in (DRAFT_CONF, MTP_GEMV) if key in launch_env}
    assert bundle_env == expected
