# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Opt-in disk cache for explicit CuTe DSL 4.6.2 host-wrapper compiles."""

import hashlib
import logging
import os
import pickle
import platform
import sys
from contextvars import ContextVar
from functools import lru_cache, wraps

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def enable_cute_dsl_cache() -> None:
    # Environ redirects CUTE_DSL_CACHE_DIR before SGLang imports FlashInfer.
    try:
        import cutlass
    except ImportError:
        logger.warning("Unable to import CuTe DSL for persistence", exc_info=True)
        return

    if cutlass.__version__ != "4.6.2":
        logger.warning("CuTe DSL persistence requires CuTe DSL 4.6.2")
        return

    try:
        os.makedirs(os.environ["CUTE_DSL_CACHE_DIR"], mode=0o700, exist_ok=True)
    except OSError:
        logger.warning("Unable to create the CuTe DSL cache directory", exc_info=True)
        return

    from cutlass.base_dsl.dsl import BaseDSL

    compile_only = ContextVar("cute_dsl_compile_only", default=False)
    original_func = BaseDSL._func
    original_compile = BaseDSL.compile_and_cache

    @wraps(original_func)
    def func(self, func_body, *args, **kwargs):
        # Explicit compiles force no_cache. Leave ordinary @jit calls and the
        # separate _device_func / precompiled-MLIR paths on their native policy.
        token = compile_only.set(kwargs.get("compile_only", False))
        try:
            return original_func(self, func_body, *args, **kwargs)
        finally:
            compile_only.reset(token)

    @wraps(original_compile)
    def compile_and_cache(
        self,
        module,
        module_hash,
        name,
        pipeline,
        sig,
        no_cache,
        no_jit_engine,
        *args,
        **kwargs,
    ):
        options = self.compile_options
        if (
            compile_only.get()
            and no_cache
            and not self.envar.disable_file_caching
            and self.jit_cache.max_elems != 0
            and (
                options.enable_tvm_ffi or self.compiler_provider._post_compile_hook is None
            )
            and not (
                options.full_ptx_path
                or options.full_cubin_path
                or options.dump_sass_path
                or options.collect_compiler_diagnostics
            )
        ):
            abi = b""
            if options.enable_tvm_ffi:
                import tvm_ffi

                # The FFI wrapper is attached after lowering, so its parameter
                # schema (e.g. explicit vs implicit stream) is absent from the
                # original MLIR. Hash the schema, never the runtime tensors.
                params, _, _ = self._tvm_ffi_args_spec_converter(
                    name, sig, kwargs["full_args"], kwargs["full_kwargs"]
                )
                try:
                    abi = pickle.dumps((tvm_ffi.__version__, params), protocol=4)
                except (pickle.PickleError, AttributeError, TypeError):
                    abi = None

            if abi is not None:
                arch = options.gpu_arch or self.envar.arch
                effective_pipeline = self.preprocess_pipeline(
                    self._get_pipeline(pipeline), arch
                )
                key = (
                    "sglang-explicit-cute-v1",
                    self.get_module_hash(module, name),
                    effective_pipeline,
                    (sys.platform, platform.machine()),
                    options.host_target.value,
                    no_jit_engine,
                    abi,
                )
                module_hash = hashlib.sha256(pickle.dumps(key, protocol=4)).hexdigest()
                no_cache = False

        return original_compile(
            self,
            module,
            module_hash,
            name,
            pipeline,
            sig,
            no_cache,
            no_jit_engine,
            *args,
            **kwargs,
        )

    BaseDSL._func = func
    BaseDSL.compile_and_cache = compile_and_cache
