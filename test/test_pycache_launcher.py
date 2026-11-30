# SPDX-License-Identifier: Apache-2.0
"""Check Python bytecode settings through the launcher's print mode."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def launch(edition, **overrides):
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
    return json.loads(result.stdout)


@pytest.mark.parametrize("edition", ["normal", "hyperpro"])
def test_pycache_defaults(edition):
    launch_env = launch(edition)["env"]
    assert "PYTHONDONTWRITEBYTECODE" not in launch_env
    assert "PYTHONPYCACHEPREFIX" not in launch_env


@pytest.mark.parametrize("edition", ["normal", "hyperpro"])
def test_dont_write_bytecode_override(edition):
    launch_env = launch(edition, PYTHONDONTWRITEBYTECODE="1")["env"]
    assert launch_env["PYTHONDONTWRITEBYTECODE"] == "1"


@pytest.mark.parametrize("edition", ["normal", "hyperpro"])
def test_server_interpreter_flags(edition):
    argv = launch(edition).get("argv", [])
    for index, arg in enumerate(argv):
        if Path(arg).name == "server.py":
            flags = argv[1:index]
            if flags:
                assert "-B" not in flags
                return
            break
    pytest.skip("Print mode does not show the interpreter flags for server.py")
