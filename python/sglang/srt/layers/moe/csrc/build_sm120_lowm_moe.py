#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU-only build script for the SM120 Low-M NVFP4 W4A16 Fused MoE CUDA extension."""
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
    ap = argparse.ArgumentParser(description="Build sm120_lowm_moe.so (CPU-only nvcc)")
    ap.add_argument(
        "--out",
        default=str(here / "sm120_lowm_moe.so"),
        help="Output shared object path (default: csrc/sm120_lowm_moe.so so it never shadows sm120_lowm_moe.py)",
    )
    ap.add_argument(
        "--cuda-home",
        default=os.environ.get("CUDA_HOME", "/usr/local/cuda"),
        help="CUDA toolkit root containing bin/nvcc",
    )
    ap.add_argument("--arch", default="sm_120a", help="Target SM arch (default: sm_120a)")
    args = ap.parse_args()

    cuda_home = Path(args.cuda_home)
    nvcc = cuda_home / "bin" / "nvcc"
    src = here / "sm120_lowm_moe.cu"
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
        "-DTORCH_EXTENSION_NAME=sm120_lowm_moe",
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

    print(f"[build_sm120_lowm_moe] compiling {src} -> {out_so} ({args.arch})", flush=True)
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        return res.returncode
    print(f"[build_sm120_lowm_moe] OK: {out_so} ({out_so.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
