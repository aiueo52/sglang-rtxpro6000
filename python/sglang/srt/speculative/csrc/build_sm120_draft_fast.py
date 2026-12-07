#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Build sm120_draft_fast.so AOT on CPU (CUDA 13, sm_120a)."""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import torch.utils.cpp_extension as cpp_ext


def main() -> int:
    csrc_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Build sm120_draft_fast.so (CPU-only nvcc)")
    ap.add_argument(
        "--out",
        default=str(csrc_dir / "sm120_draft_fast.so"),
        help="Output shared object path",
    )
    ap.add_argument(
        "--cuda-home",
        default=os.environ.get("CUDA_HOME", "/usr/local/cuda"),
        help="CUDA toolkit root containing bin/nvcc",
    )
    args = ap.parse_args()

    src = csrc_dir / "sm120_draft_fast.cu"
    out_so = Path(args.out)
    out_so.parent.mkdir(parents=True, exist_ok=True)

    cuda_home = args.cuda_home
    os.environ["CUDA_HOME"] = cuda_home
    os.environ["CUDACXX"] = str(Path(cuda_home) / "bin" / "nvcc")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0+PTX"

    with tempfile.TemporaryDirectory(prefix="build_sm120_draft_fast_") as build_dir:
        mod = cpp_ext.load(
            name="sm120_draft_fast",
            sources=[str(src)],
            build_directory=build_dir,
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                "-gencode=arch=compute_120a,code=sm_120a",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "-Xptxas=-v",
                "-lineinfo",
            ],
            with_cuda=True,
            verbose=True,
            is_python_module=True,
        )
        built = Path(mod.__file__)
        shutil.copy2(built, out_so)
        print(f"Built {out_so} ({out_so.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
