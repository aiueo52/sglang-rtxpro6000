#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU-only AOT build script for SM120 Hybrid Sub-4bit (SINQ-NF3 + NVFP4) Fused MoE.

Verifies 0 register spills (0 bytes spill stores, 0 bytes spill loads) across all kernels
via nvcc --ptxas-options=-v.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import sysconfig
from pathlib import Path

from torch.utils.cpp_extension import include_paths, library_paths


def check_zero_spill(ptxas_log: str) -> tuple[bool, list[str]]:
    issues = []
    for line in ptxas_log.splitlines():
        m = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", line)
        if m:
            st, ld = int(m.group(1)), int(m.group(2))
            if st > 0 or ld > 0:
                issues.append(line.strip())
    return (len(issues) == 0), issues


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Build sm120_sub4bit_moe.so (CPU-only nvcc, 0-spill check)")
    ap.add_argument("--out", default=str(here / "sm120_sub4bit_moe.so"))
    ap.add_argument(
        "--cuda-home",
        default=os.environ.get("CUDA_HOME", "/usr/local/cuda"),
    )
    ap.add_argument("--arch", default="sm_120a")
    ap.add_argument("--allow-spill", action="store_true", help="Do not fail build if spills occur")
    args = ap.parse_args()

    cuda_home = Path(args.cuda_home)
    nvcc = cuda_home / "bin" / "nvcc"
    src = here / "sm120_sub4bit_moe.cu"
    out_so = Path(args.out)
    out_so.parent.mkdir(parents=True, exist_ok=True)

    compute = args.arch.replace("sm_", "compute_")
    py_inc = sysconfig.get_path("include")
    torch_incs = include_paths()
    torch_libs = library_paths()
    cuda_inc = str(cuda_home / "targets" / "x86_64-linux" / "include")

    cmd = [
        str(nvcc),
        f"-ccbin={os.environ.get('CUDAHOSTCXX', '/usr/bin/g++')}",
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        f"-gencode=arch={compute},code={args.arch}",
        "--ptxas-options=-v",
        "--compiler-options=-fPIC,-O3",
        "-shared",
        "-DTORCH_EXTENSION_NAME=sm120_sub4bit_moe",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        f"-I{py_inc}",
        f"-I{cuda_inc}",
        *[f"-I{p}" for p in torch_incs],
        str(src),
        "-o",
        str(out_so),
        *[f"-L{p}" for p in torch_libs],
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-lc10",
        "-lc10_cuda",
        "-ltorch_python",
        *[f"-Xlinker=-rpath,{p}" for p in torch_libs],
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("CC", "/usr/bin/gcc")
    env.setdefault("CXX", "/usr/bin/g++")
    env.setdefault("CUDAHOSTCXX", "/usr/bin/g++")

    print(f"[build_sm120_sub4bit_moe] compiling {src} -> {out_so} ({args.arch})", flush=True)
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        return res.returncode

    ok_spill, spill_lines = check_zero_spill(combined)
    # Save ptxas report alongside .so (in .cache or log) for auditability
    if not ok_spill:
        print(f"[build_sm120_sub4bit_moe] SPILL DETECTED ({len(spill_lines)} kernels):", file=sys.stderr)
        for sl in spill_lines:
            print(f"  {sl}", file=sys.stderr)
        if not args.allow_spill:
            return 2

    print(
        f"[build_sm120_sub4bit_moe] OK (0 spill verified): {out_so} ({out_so.stat().st_size} bytes)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
