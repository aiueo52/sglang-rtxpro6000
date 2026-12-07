#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Pure CPU C++17+OpenMP build script for 4-bit N-gram PLE PTQ (arXiv:2610.31646)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

from torch.utils.cpp_extension import include_paths, library_paths


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Build ple_q4_cpu.so (CPU-only g++ + OpenMP)")
    ap.add_argument("--out", default=str(here / "ple_q4_cpu.so"))
    args = ap.parse_args()

    src = here / "ple_q4_cpu.cpp"
    out_so = Path(args.out)
    out_so.parent.mkdir(parents=True, exist_ok=True)

    py_inc = sysconfig.get_path("include")
    torch_incs = include_paths()
    torch_libs = library_paths()

    cmd = [
        os.environ.get("CXX", "/usr/bin/g++"),
        "-O3",
        "-march=native",
        "-fopenmp",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-DTORCH_EXTENSION_NAME=ple_q4_cpu",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        f"-I{py_inc}",
        *[f"-I{p}" for p in torch_incs],
        str(src),
        "-o",
        str(out_so),
        *[f"-L{p}" for p in torch_libs],
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-ltorch_python",
        *[f"-Wl,-rpath,{p}" for p in torch_libs],
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"[build_ple_q4_cpu] compiling {src} -> {out_so}", flush=True)
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        return res.returncode
    print(f"[build_ple_q4_cpu] OK: {out_so} ({out_so.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
