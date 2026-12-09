# Modified upstream files

Apache License 2.0 §4(b) notice: the `flash-next-fast` series, the 2026-10-27 update and the
later changes listed below by aiueo52 and contributors modify the following existing files of
[jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) at
`16e5682aad6e3335f38ec8d5711176278f12a086` (itself derived from SGLang and, for some files,
vLLM, flash-linear-attention, causal-conv1d and others). See `THIRD_PARTY_NOTICES.md` and
`third_party_licenses/flash-next-fast/` for retained notices and license texts.

The first table includes existing base-fork files that still differ in this tree; files added
by the series or update are listed separately where relevant to release maintenance.
The update column includes release maintenance after the 2026-10-27 performance update,
including security, notice, docstring/log/error-text and tooling changes. “yes” compares the
file at the update commit `d21289fb9` with the previous public build, `5105985`; “no” means
that the old-series version is unchanged by the update, and `–` that the file was first
modified after the update. The last column names the later changes (see “Changes after the
2026-10-27 update”). Notice-only changes count as modifications.

Compared with the public base `16e5682`, `python/` has **166 modified, 99 added and
5 deleted files**, all under `python/sglang/`. `test/` has **5 modified, 52 added and 1 removed
file**. Of the **2,065 upstream test files**, 2,059 are unchanged, 5 modified and 1 removed,
for **2,116 files under `test/`**. These are file counts, not test-case counts; all file types
are included, generated Python caches are excluded, and symlinks are compared by type and target.

Old-series patch mappings are retained from the previous table; `–` means no mapping there.
Patch numbers are the 121 series commits in order after `16e5682aad` (0001 = first), excluding
the two header commits, and match `patches/sglang/series/` in the
[companion repository](https://github.com/aiueo52/hyperburst-rtxpro6000). Each patch records
its historical change; the update column records subsequent differences, not new patch numbers.

| file | old series patches | changed by the 2026-10-27 update | changed later |
|---|---|---|---|
| `.gitignore` | – | yes | – |
| `README.md` | – | yes | README text and the counts above |
| `python/sglang/__init__.py` | – | – | start-up path |
| `python/sglang/kernels/jit/csrc/elementwise/hc_combine.cuh` | 0054, 0058 | yes | – |
| `python/sglang/kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py` | 0001 | yes | – |
| `python/sglang/kernels/ops/attention/triton_gdn_fused_proj.py` | 0048, 0070 | yes | – |
| `python/sglang/kernels/ops/elementwise/elementwise.py` | 0055, 0071 | yes | – |
| `python/sglang/kernels/ops/elementwise/hc_combine.py` | 0054, 0058 | yes | – |
| `python/sglang/kernels/ops/mamba/causal_conv1d_triton.py` | 0023, 0045 | yes | – |
| `python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py` | – | yes | decode path |
| `python/sglang/kernels/ops/speculative/__init__.py` | 0114, 0115 | yes | – |
| `python/sglang/kernels/ops/speculative/eagle.py` | – | yes | – |
| `python/sglang/kernels/ops/speculative/reject_sampling.py` | – | yes | – |
| `python/sglang/kernels/ops/speculative/topk1.py` | 0016, 0082, 0114, 0115 | yes | – |
| `python/sglang/launch_server.py` | – | – | start-up path |
| `python/sglang/srt/arg_groups/overrides.py` | – | yes | – |
| `python/sglang/srt/arg_groups/speculative_hook.py` | 0002 | yes | – |
| `python/sglang/srt/disaggregation/decode.py` | – | – | decode path |
| `python/sglang/srt/disaggregation/prefill.py` | – | – | decode path |
| `python/sglang/srt/distributed/bootstrap.py` | – | – | start-up path |
| `python/sglang/srt/entrypoints/engine.py` | – | – | start-up path |
| `python/sglang/srt/entrypoints/http_server.py` | – | yes | – |
| `python/sglang/srt/environ.py` | 0019, 0042, 0054, 0056, 0059, 0075, 0082, 0107, 0108, 0109, 0112, 0113, 0114, 0115, 0116, 0117, 0118, 0119, 0121 | yes | expert tier, start-up path, HiCache load order, decode path, key-split prefill |
| `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` | 0012 | yes | decode path |
| `python/sglang/srt/layers/attention/linear/gdn_backend.py` | 0048 | yes | start-up path |
| `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py` | 0018 | yes | start-up path, GDN prefill warm-up |
| `python/sglang/srt/layers/attention/qsa/graph_metadata.py` | 0005, 0043 | yes | – |
| `python/sglang/srt/layers/attention/qsa/metadata.py` | 0005 | yes | – |
| `python/sglang/srt/layers/attention/qsa/mqa.py` | – | – | relative prefill, decode path, key-split prefill |
| `python/sglang/srt/layers/attention/qsa/qsa_indexer.py` | 0005 | yes | relative prefill |
| `python/sglang/srt/layers/attention/qsa/sparse_attn.py` | – | – | expert tier |
| `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` | 0005, 0015, 0016, 0121 | yes | expert tier |
| `python/sglang/srt/layers/hc_mix_triton.py` | 0010 | yes | – |
| `python/sglang/srt/layers/hyperconnection.py` | 0003, 0010, 0017, 0025, 0031, 0034, 0040, 0054, 0056, 0059, 0075, 0109 | yes | – |
| `python/sglang/srt/layers/linear.py` | 0003, 0099 | yes | – |
| `python/sglang/srt/layers/logits_processor.py` | 0032 | yes | – |
| `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` | – | – | expert tier, start-up path |
| `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py` | 0100, 0103 | yes | expert tier |
| `python/sglang/srt/layers/moe/topk.py` | 0019, 0110, 0111 | yes | – |
| `python/sglang/srt/layers/quantization/fp8.py` | 0004, 0032, 0040, 0049, 0079, 0098 | yes | – |
| `python/sglang/srt/layers/quantization/modelopt_quant.py` | 0003, 0022, 0112 | yes | expert tier |
| `python/sglang/srt/layers/quantization/nvfp4_online.py` | 0022 | yes | – |
| `python/sglang/srt/layers/quantization/utils.py` | – | – | start-up path |
| `python/sglang/srt/managers/cache_controller.py` | – | – | HiCache load order |
| `python/sglang/srt/managers/data_parallel_controller.py` | – | – | start-up path |
| `python/sglang/srt/managers/detokenizer_manager.py` | – | – | start-up path |
| `python/sglang/srt/managers/overlap_utils.py` | 0116 | yes | – |
| `python/sglang/srt/managers/scheduler.py` | – | yes | start-up path |
| `python/sglang/srt/managers/scheduler_components/weight_updater.py` | – | – | decode path |
| `python/sglang/srt/managers/tokenizer_manager.py` | – | yes | – |
| `python/sglang/srt/managers/utils.py` | – | yes | – |
| `python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py` | – | – | HiCache load order |
| `python/sglang/srt/mem_cache/kv_cache_configurator.py` | 0005 | yes | expert tier |
| `python/sglang/srt/mem_cache/l2_transfer.py` | – | – | HiCache load order |
| `python/sglang/srt/mem_cache/mamba_checkpoint_pool.py` | – | – | decode path |
| `python/sglang/srt/mem_cache/memory_pool.py` | 0019, 0020 | yes | decode path |
| `python/sglang/srt/mem_cache/multi_ended_allocator.py` | – | – | decode path |
| `python/sglang/srt/mem_cache/pool_host/base.py` | – | – | HiCache prepin, start-up path |
| `python/sglang/srt/mem_cache/pool_host/common.py` | – | – | HiCache prepin, start-up path |
| `python/sglang/srt/mem_cache/pool_host/mamba.py` | – | – | start-up path, decode path |
| `python/sglang/srt/mem_cache/pool_host/mha.py` | – | – | start-up path |
| `python/sglang/srt/mem_cache/pool_host/qsa.py` | – | – | start-up path |
| `python/sglang/srt/mem_cache/qsa_kv_pool.py` | 0005 | yes | – |
| `python/sglang/srt/mem_cache/storage/mmap/mmap_allocator.py` | – | – | start-up path |
| `python/sglang/srt/model_executor/forward_context.py` | – | yes | – |
| `python/sglang/srt/model_executor/input_buffers.py` | 0014 | yes | – |
| `python/sglang/srt/model_executor/model_runner.py` | 0004, 0012, 0013 | yes | HiCache prepin, start-up path, decode path |
| `python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py` | – | – | start-up path |
| `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` | 0012 | yes | – |
| `python/sglang/srt/model_executor/runner/eager_runner.py` | 0114 | yes | – |
| `python/sglang/srt/model_loader/loader.py` | – | – | start-up path |
| `python/sglang/srt/model_loader/utils.py` | – | – | start-up path |
| `python/sglang/srt/model_loader/weight_utils.py` | – | – | start-up path |
| `python/sglang/srt/models/qwen2_moe.py` | 0003, 0019, 0024, 0040, 0041, 0055, 0057, 0060, 0112 | yes | – |
| `python/sglang/srt/models/qwen3_5.py` | 0006, 0007, 0048, 0049, 0050, 0051, 0079, 0109 | yes | decode path |
| `python/sglang/srt/models/qwen3_5_mtp.py` | 0011, 0022 | yes | start-up path |
| `python/sglang/srt/models/qwen3_next.py` | 0004 | yes | – |
| `python/sglang/srt/models/qwen4_exp.py` | 0003, 0017, 0055, 0056, 0075, 0109 | yes | expert tier, start-up path, decode path |
| `python/sglang/srt/models/qwen4_exp_mtp.py` | 0019, 0024, 0042, 0044 | yes | start-up path, decode path |
| `python/sglang/srt/models/registry.py` | – | – | start-up path |
| `python/sglang/srt/multimodal/processors/base_processor.py` | – | – | start-up path |
| `python/sglang/srt/multimodal/processors/llava.py` | – | – | start-up path |
| `python/sglang/srt/server_args.py` | 0002, 0003 | yes | start-up path |
| `python/sglang/srt/speculative/adaptive_runtime_state.py` | 0012, 0061, 0082, 0104 | yes | – |
| `python/sglang/srt/speculative/adaptive_spec_params.py` | 0012, 0061, 0062, 0063, 0066, 0082 | yes | – |
| `python/sglang/srt/speculative/base_spec_worker.py` | 0082 | yes | – |
| `python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py` | 0106, 0107, 0114, 0116 | yes | – |
| `python/sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py` | 0061 | yes | – |
| `python/sglang/srt/speculative/eagle_info.py` | 0116 | yes | – |
| `python/sglang/srt/speculative/eagle_utils.py` | 0107, 0108, 0113, 0115, 0116, 0117, 0119 | yes | – |
| `python/sglang/srt/speculative/eagle_worker_common.py` | 0115, 0116 | yes | – |
| `python/sglang/srt/speculative/eagle_worker_v2.py` | 0004, 0006, 0012, 0014, 0016, 0065, 0082, 0095, 0096, 0104, 0106, 0107, 0114, 0115, 0116, 0117, 0118, 0119 | yes | sparse-RS confidence, decode path |
| `python/sglang/srt/speculative/spec_info.py` | 0002, 0116, 0117, 0119 | yes | – |
| `python/sglang/srt/speculative/spec_utils.py` | 0106, 0107, 0108, 0113, 0116, 0117, 0118, 0119 | yes | – |
| `python/sglang/srt/utils/common.py` | – | – | start-up path |
| `python/sglang/srt/utils/video_decoder.py` | – | – | start-up path |
| `test/registered/kernels/ops/speculative/test_spec_topk1.py` | 0114, 0115 | no | – |
| `test/registered/unit/mem_cache/test_hicache_staged_write_back_dispatch.py` | – | – | HiCache load order |
| `test/registered/unit/model_loader/test_prefetch_checkpoints.py` | – | – | start-up path |
| `test/registered/unit/models/test_qwen4_exp_mtp.py` | 0044 | no | – |
| `test/registered/unit/spec/test_adaptive_spec_params.py` | 0063 | no | – |

## Release security, text, tests and tooling

These entries describe release-maintenance changes and additions, not new numbered
performance patches. Redaction affects diagnostic copies only, not live authentication or TLS
credentials. Text-only changes do not constitute a new GPU performance measurement.

| file | release change |
|---|---|
| `README.md` | Corrects source/test inventory, credits, asset terms and serving/security guidance; keeps the base fork's README below the release introduction unchanged. |
| `THIRD_PARTY_NOTICES.md` | Corrects inventories and retained third-party attributions; records CC BY-SA 4.0 for the four public token-map data files and their source-use caveats. |
| `MODIFICATIONS.md` | Updates this modification inventory, including security, text, tests, tools and FlashInfer overlays, and the later changes. |
| `serve-fast.sh` | Configures the source overlay and cache paths, then delegates launch and redacted command/environment diagnostics to `serve-local.sh`. |
| `serve-local.sh` | Generates a random per-start admin key with `secrets.token_hex(32)` in isolated Python (`-I -B`), or uses a nonempty `FLASH_NEXT_ADMIN_API_KEY`, and exports it for `server.py`. Redacts sensitive long-option abbreviations in diagnostic argv. After a credential flag without `=`, the next token is masked whatever it starts with, unless it is itself a credential option; after a masked bare `--` or credential-looking token, the token after it is masked too. Known nonsensitive options, including `--bucket-time-to-first-token` and `--kt-max-deferred-experts-per-token`, stay visible when no value mask is pending. Launch presets and user-argument forwarding are unchanged. |
| `server.py` | Removes `FLASH_NEXT_ADMIN_API_KEY` from the environment before starting any other work and appends it as `--admin-api-key=<key>` to the in-memory argument list, including for keys that start with a dash. |
| `python/sglang/srt/arg_groups/overrides.py` | Redacts credential fields in resolved readbacks and diagnostic server-argument/argv copies, including sensitive parser-recognized long-option abbreviations, without mutating live values. Applies the same argv rule as `serve-local.sh`. |
| `python/sglang/srt/entrypoints/http_server.py` | Requires the admin key, when one is set, for `/load_lora_adapter_from_tensors`, which deserializes pickled tensors, like the other tensor routes. Refuses to start with `--api-key` or `--admin-api-key` when `--tokenizer-worker-num` is greater than 1, because upstream skips the authentication middleware in that mode. Inference routes are unchanged. |
| `python/sglang/srt/server_args.py` | Keeps credential redaction in configuration readbacks and startup diagnostics. |
| `python/sglang/srt/managers/tokenizer_manager.py` | Redacts request/crash dump configuration snapshots, server arguments and recorded launch argv without changing request payloads or live credentials. |
| `python/sglang/srt/speculative/eagle_worker_v2.py` | Updates the recurrent-head fallback warning to name the public `FLASH_NEXT_RECUR_HEAD` setting alongside the internal variable; fallback behavior is unchanged. |
| `test/registered/unit/test_readback_redaction.py` | Added regression coverage for set, unset and empty credentials in readbacks/startup logs while preserving live values. |
| `test/registered/unit/test_dump_redaction.py` | Added request/crash dump regression coverage while preserving live values and argv. |
| `test/registered/unit/test_argv_redaction.py` | Tests argv redaction on CPU, including option abbreviations, and checks the `serve-local.sh --print` lists against the real parser. Verifies that the launcher passes the key through the environment, the server removes it before starting children, and the key stays out of both process command lines. |
| `test/registered/unit/entrypoints/test_http_server_auth.py` | Added CPU-only tests: admin routes need the admin key when one is set, inference routes keep upstream authentication, and authenticated multi-tokenizer startup is refused before workers start. |
| `tools/assemble_flashinfer.py` | Adds standard-library-only reconstruction of both backend trees with wheel/overlay hashes, validated paths and non-overwriting targets. |
| `tools/thinkingcap_overlay/overlay.py` | Documents and builds a user-supplied ThinkingCap/original-head overlay; does not bundle model weights or grant new model rights. |
| `tools/thinkingcap_overlay/convert.py` | Supplies checkpoint/header validation and streaming tensor-copy support for the overlay tool. |
| `flashinfer-overlays/MANIFEST.json` | Records the shipped overlay and assembled-tree hashes, including notice/comment edits and the optional policy-loader label/text update; per-file source changes are listed below. The start-up path adds the hashes of its nine overlays. |

Other added test files (the five modified upstream tests remain in the first table):

| added file | coverage |
|---|---|
| `test/registered/kernels/ops/mamba/test_causal_conv1d_chain_parallel.py` | Parallel causal-conv1d chains. |
| `test/registered/unit/layers/quantization/test_qwen4_exp_dense_fp8.py` | Qwen4 dense FP8 path. |
| `test/registered/unit/mem_cache/test_mamba_none_mode_sizing.py` | Mamba none-mode sizing. |
| `test/registered/unit/mem_cache/test_qsa_pending_ring.py` | QSA pending ring. |
| `test/registered/unit/spec/test_adaptive_confidence.py` | Adaptive confidence. |
| `test/registered/unit/spec/test_adaptive_runtime_state_sizing.py` | Adaptive runtime-state sizing. |
| `test/registered/unit/spec/test_adaptive_switch_point.py` | Adaptive switch points. |
| `test/registered/unit/spec/test_adaptive_target_autotune.py` | Adaptive target autotuning. |
| `test/registered/unit/spec/test_stage2_bucket_widths.py` | Stage-two bucket widths. |
| `test/srt/layers/test_draft_logits_out.py` | Draft-logit output. |
| `test/srt/layers/test_gdn_wy_t16_strided.py` | Strided GDN WY verify. |
| `test/srt/layers/test_glue_d.py` | Fused kernel integration. |
| `test/srt/layers/test_hc_combine_fused.py` | Fused hyperconnection combine. |
| `test/srt/layers/test_hc_fused.py` | Fused hyperconnections. |
| `test/srt/layers/test_hc_mix2.py` | Hyperconnection mix. |
| `test/srt/layers/test_oea_prologue.py` | OEA prologue. |
| `test/srt/layers/test_qsa_graph_metadata_pages.py` | QSA graph metadata pages. |
| `test/srt/layers/test_w8a16_gemv_silu.py` | W8A16 GEMV/SiLU. |
| `test/srt/layers/test_w8a16_stage3_golden.py` | W8A16 golden results. |
| `test/srt/layers/test_w8a16_stage3_gpu.py` | W8A16 GPU execution; removes internal orchestration wording from the docstring without changing tests. |
| `test/srt/layers/test_w8a16_stage3_interpreter.py` | W8A16 interpreter execution. |
| `test/srt/layers/test_w8a16_stage3_planner.py` | W8A16 planning. |
| `test/srt/layers/test_w8a16_stage3_utils.py` | W8A16 utilities. |
| `test/srt/speculative/test_draft_fuse.py` | Draft fusion. |

## Removed base-fork files

### Removed test

`test/registered/unit/spec/test_eagle_worker_v2_topk1_fastpath.py` is an upstream test that the
old series changed (patch 0012). It is removed. Its fake worker lacks attributes that this tree's
worker reads, so both the upstream version and the series version fail here without testing the
production worker path. This is not a licensing removal.

### Licensing removals

The update removes these five inherited files for licensing reasons. The Moore Threads kernel
carried a proprietary/confidential notice; the four Hunyuan3D extension files carried Tencent
Hunyuan non-commercial-license notices. These paths identify removed files, not shipped code.

- `python/sglang/kernels/aot/csrc/elementwise/fused_add_rms_norm_kernel.mu`
- `python/sglang/kernels/ops/diffusion/ext/hunyuan3d_rasterizer/rasterizer.cpp`
- `python/sglang/kernels/ops/diffusion/ext/hunyuan3d_rasterizer/rasterizer_gpu.cu`
- `python/sglang/kernels/ops/diffusion/ext/hunyuan3d_rasterizer/rasterizer.h`
- `python/sglang/kernels/ops/diffusion/ext/mesh_processor/mesh_processor.cpp`

## FlashInfer (flashinfer-python 0.6.17 wheel)

The release ships 27 source overlays: in `vt`, ten wheel-modified files and two additions; in
`vtoea`, twelve wheel-modified files and three additions. The start-up path (see “Changes after
the 2026-10-27 update”) added nine of them, and the v6 boot update added lazy `cute_dsl/__init__.py`
re-exports to both variants. `tools/assemble_flashinfer.py` assembles the dependencies from the
user-installed wheel. The changes below are taken from `THIRD_PARTY_NOTICES.md`,
“Modified FlashInfer files”; the original copyright and license notices remain applicable.
Wheel license copies are at `flashinfer-overlays/{vt,vtoea}/LICENSE`, with a retained FlashInfer
notice at `third_party_licenses/flash-next-fast/NOTICE.flashinfer`.

| overlay file | changes from the wheel |
|---|---|
| `flashinfer-overlays/vt/flashinfer/cute_dsl/__init__.py` | Defers eager CuTe-DSL kernel submodule imports behind module `__getattr__` (~125 ms start-up import savings). Identical in both variants. |
| `flashinfer-overlays/vt/flashinfer/data/csrc/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh` | Fuses the MoE routing prologue into grouped-GEMM setup and uses a cheaper expert sort for small batches. |
| `flashinfer-overlays/vt/flashinfer/data/csrc/fused_moe/cutlass_backend/flashinfer_cutlass_fused_moe_binding.cu` | Adds optional per-request lengths (`vt_lens`) to the CUTLASS fused-MoE entry point. |
| `flashinfer-overlays/vt/flashinfer/data/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/include/moe_kernels.h` | Fuses the MoE routing prologue into grouped-GEMM setup and uses a cheaper expert sort for small batches. |
| `flashinfer-overlays/vt/flashinfer/fused_moe/core.py` | Passes `vt_lens` through and adds the optional tactic-rows hook. |
| `flashinfer-overlays/vt/flashinfer/fused_moe/tactic_rows_policy.py` | Added: loads and checks the optional tactic-rows policy; vt only. The update changes its accepted approval label to `trial` and its error text from private to local cache and workspace; no policy is shipped. |
| `flashinfer-overlays/vt/flashinfer/gdn_kernels/delta_rule_dsl/custom_compile_cache.py` | With `SGLANG_GDN_DSL_PERSIST=1`, keeps stamps in `CUTE_DSL_CACHE_DIR` for kernels whose PTX check passed. With `SGLANG_GDN_AOT=1`, also caches plain CuTe DSL kernel objects there. Identical in both variants. |
| `flashinfer-overlays/vt/flashinfer/gdn_kernels/gdn_aot_cache.py` | Added: optional on-disk object cache for the GDN MTP launchers (`SGLANG_GDN_AOT=1`); start-up path; identical in both variants. |
| `flashinfer-overlays/vt/flashinfer/gdn_kernels/gdn_decode_bf16_state.py` | Compiles the GDN MTP launchers through `gdn_aot_cache.py`, so with `SGLANG_GDN_AOT=1` they load from disk instead of compiling at start-up; start-up path; identical in both variants. |
| `flashinfer-overlays/vt/flashinfer/gdn_kernels/gdn_decode_bf16_wy_output_only.py` | Reads strided q/k/v for the 16-token verify shape; identical in both variants. |
| `flashinfer-overlays/vt/flashinfer/jit/core.py` | With `FLASHINFER_P2_NO_NINJA=1`, loads an existing compiled module as-is and raises an error instead of compiling if it is missing; identical in both variants. |
| `flashinfer-overlays/vt/flashinfer/jit/fused_moe.py` | Builds the MoE module under its own name, `fused_moe_<arch>_vt_prologue_v1`. |
| `flashinfer-overlays/vtoea/flashinfer/_pinned_workspace.py` | Added: with `SGLANG_FI_PINNED_SLAB=1`, carves the pinned planning workspaces from shared pinned slabs instead of one pinned allocation each; without it, allocates as the wheel does; start-up path; vtoea only. |
| `flashinfer-overlays/vtoea/flashinfer/cute_dsl/__init__.py` | Defers eager CuTe-DSL kernel submodule imports behind module `__getattr__` (~125 ms start-up import savings). Identical in both variants. |
| `flashinfer-overlays/vtoea/flashinfer/data/csrc/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh` | Fuses the MoE routing prologue into grouped-GEMM setup and uses a cheaper expert sort for small batches. |
| `flashinfer-overlays/vtoea/flashinfer/data/csrc/fused_moe/cutlass_backend/flashinfer_cutlass_fused_moe_binding.cu` | Adds optional per-request lengths (`vt_lens`) to the CUTLASS fused-MoE entry point. |
| `flashinfer-overlays/vtoea/flashinfer/data/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/include/moe_kernels.h` | Fuses the MoE routing prologue into grouped-GEMM setup and uses a cheaper expert sort for small batches. |
| `flashinfer-overlays/vtoea/flashinfer/decode.py` | Allocates the pinned planning workspace through `_pinned_workspace.py`; start-up path; vtoea only. |
| `flashinfer-overlays/vtoea/flashinfer/fused_moe/core.py` | Passes `vt_lens` through on the OEA MoE path, without tactic rows. |
| `flashinfer-overlays/vtoea/flashinfer/fused_moe/tactic_rows_policy.py` | Added: identical optional tactic-rows policy loader retained alongside `vt` (disabled, no policy shipped). |
| `flashinfer-overlays/vtoea/flashinfer/gdn_kernels/delta_rule_dsl/custom_compile_cache.py` | With `SGLANG_GDN_DSL_PERSIST=1`, keeps stamps in `CUTE_DSL_CACHE_DIR` for kernels whose PTX check passed. With `SGLANG_GDN_AOT=1`, also caches plain CuTe DSL kernel objects there. Identical in both variants. |
| `flashinfer-overlays/vtoea/flashinfer/gdn_kernels/gdn_aot_cache.py` | Added: optional on-disk object cache for the GDN MTP launchers (`SGLANG_GDN_AOT=1`); start-up path; identical in both variants. |
| `flashinfer-overlays/vtoea/flashinfer/gdn_kernels/gdn_decode_bf16_state.py` | Compiles the GDN MTP launchers through `gdn_aot_cache.py`, so with `SGLANG_GDN_AOT=1` they load from disk instead of compiling at start-up; start-up path; identical in both variants. |
| `flashinfer-overlays/vtoea/flashinfer/gdn_kernels/gdn_decode_bf16_wy_output_only.py` | Reads strided q/k/v for the 16-token verify shape; identical in both variants. |
| `flashinfer-overlays/vtoea/flashinfer/jit/core.py` | With `FLASHINFER_P2_NO_NINJA=1`, loads an existing compiled module as-is and raises an error instead of compiling if it is missing; identical in both variants. |
| `flashinfer-overlays/vtoea/flashinfer/jit/fused_moe.py` | Builds the MoE module under its own name, `fused_moe_<arch>_vtoea_prologue_v1`. |
| `flashinfer-overlays/vtoea/flashinfer/prefill.py` | Allocates the pinned planning workspaces through `_pinned_workspace.py`; start-up path; vtoea only. |

The vtoea files differ from vt where its OEA MoE path differs, without tactic rows. No tactic-rows
policy JSON is shipped; `tactic_rows_policy.py` is loader code. Complete wheel dependency trees
are user-assembled, not redistributed here; see `flashinfer-overlays/MANIFEST.json` for hashes.

## Header commits and update

A commit after patch 0105 adds the one-line “Modified by aiueo52 for flash-next-fast (2026);
see MODIFICATIONS.md.” header comment to every file the first 105 patches modify, and adds
this list. A second commit after patch 0121 adds the header to files first modified by
0106–0121. Neither header commit is counted in the patch numbers above.

The 2026-10-27 update commit refreshes the release tree, modification notices and this inventory
on top of `5105985`; it is separate from the numbered 121-patch series.

## Changes after the 2026-10-27 update

These later changes are separate from the numbered series and from the update column above.
README-only commits change the README text and are not listed separately.

| change | files |
|---|---|
| relative prefill | Experimental `SGLANG_QSA_RELATIVE_PREFILL` (default `0`): request-relative logits and key splitting in `python/sglang/srt/layers/attention/qsa/mqa.py` and `python/sglang/srt/layers/attention/qsa/qsa_indexer.py`. Backported from jpezzulli/sglang-rtxpro6000 commit `d4703ed417393655ad84b1062b474b674a238393` (Apache-2.0). `mqa.py` is first modified here; `qsa_indexer.py` was already modified. See README and RESULTS for activation and evidence limits. |
| sparse-RS confidence | Fuses the sparse-RS draft step confidence behind an optional flag. Modifies `python/sglang/srt/speculative/eagle_worker_v2.py`; changes the added `python/sglang/kernels/ops/speculative/sparse_rs.py`. |
| bundle 2 defaults | `serve-fast.sh` sets the two draft-side defaults (H35a and H38) under `HB_BUNDLE2` for `wa` with `STACK_D=1`, `E_DRAFT=1` and sparse RS enabled, including hyper pro (`OEA=1`). |
| Python bytecode cache | `serve-fast.sh` no longer sets `PYTHONDONTWRITEBYTECODE` and `serve-local.sh` no longer passes `-B` to `server.py`. Python caches bytecode in `__pycache__` as usual. Git ignores these directories, and Python skips writes on a read-only tree. |
| expert tier | Opt-in expert tier (`EXPERT_TIER_K`), off by default. Modifies `environ.py`, `layers/attention/qsa/sparse_attn.py`, `layers/attention/qwen_sparse_attn_backend.py`, `layers/moe/fused_moe_triton/layer.py`, `layers/moe/moe_runner/flashinfer_cutlass.py`, `layers/quantization/modelopt_quant.py`, `mem_cache/kv_cache_configurator.py` and `models/qwen4_exp.py` under `python/sglang/srt/`, and `serve-fast.sh` (including the refusal when `flashinfer-vt` carries an untested overlay). Adds `python/sglang/srt/layers/moe/expert_tier/` (nine files), `adaptive/w16_c8.json`, `docs/expert-tier.md`, `docs/expert-tier.ja.md`, `expert-tier/hot-set.json` and `tools/build_hot_set.py`. |
| HiCache prepin | With `SGLANG_HICACHE_PREPIN_BYTES`, registers one host arena before the weights load and carves the HiCache host pools from it; pools carved from the arena skip the free-memory check, and pools that do not fit take the previous path and check. Modifies `python/sglang/srt/mem_cache/pool_host/common.py`, `python/sglang/srt/mem_cache/pool_host/base.py`, `python/sglang/srt/model_executor/model_runner.py` and `serve-fast.sh`. Without the variable the previous path is unchanged. |
| start-up path | Start-up changes, each behind its own environment switch and off in code (`serve-fast.sh` turns them on; see “start-up defaults”). Measured with cold A/B boots on one RTX PRO 6000: per-tensor load checksums, token ids and short GSM8K unchanged. Paced and page-touch HiCache host populate; HiCache host-pool pinning before or after the weight load, with early registration in KV-page-aligned pieces; weight readahead and `O_DIRECT` weight reads; bulk loading of the serialized NVFP4 MoE experts through pinned host staging, with an expert map index; MTP draft reads planned from the safetensors index, with a prefetch thread; the PLE table read by the launcher into a memfd and handed to the host allocator; NVFP4 block-scale swizzle on the GPU; on-disk caches for CuTe DSL and GDN kernel compiles; a pinned FlashInfer planning-workspace slab (vtoea tree); GC frozen during the weight load and off during imports; start-up timing log marks. Modifies `python/sglang/__init__.py`, `python/sglang/launch_server.py` and, under `python/sglang/srt/`, `distributed/bootstrap.py`, `entrypoints/engine.py`, `environ.py`, `layers/attention/linear/gdn_backend.py`, `layers/attention/linear/kernels/gdn_flashinfer.py`, `layers/moe/fused_moe_triton/layer.py`, `layers/quantization/utils.py`, `managers/data_parallel_controller.py`, `managers/detokenizer_manager.py`, `managers/scheduler.py`, `mem_cache/pool_host/base.py`, `mem_cache/pool_host/common.py`, `mem_cache/pool_host/mamba.py`, `mem_cache/pool_host/mha.py`, `mem_cache/pool_host/qsa.py`, `mem_cache/storage/mmap/mmap_allocator.py`, `model_executor/model_runner.py`, `model_executor/runner/base_cuda_graph_runner.py`, `model_loader/loader.py`, `model_loader/utils.py`, `model_loader/weight_utils.py`, `models/qwen3_5_mtp.py`, `models/qwen4_exp.py`, `models/qwen4_exp_mtp.py`, `models/registry.py`, `multimodal/processors/base_processor.py`, `multimodal/processors/llava.py`, `server_args.py`, `utils/common.py` and `utils/video_decoder.py`; changes the added `python/sglang/srt/layers/quantization/w8a16_gemv.py` and `server.py`. Adds the start-up files in the table below and the FlashInfer overlays listed in the FlashInfer section. `test/registered/unit/model_loader/test_prefetch_checkpoints.py` follows the new checkpoint source resolver. |
| HiCache load order | On a HiCache hit for a hybrid (GDN + attention) model, the scheduling stream now waits for the mamba host-to-device copy before it prepares the batch. `SGLANG_HICACHE_MAMBA_LOAD_WAIT` (default on; `0` restores the old order) and `SGLANG_HICACHE_MAMBA_LOAD_WAIT_SCOPE` (default `mamba`: wait for the mamba copies only, so attention KV copies still overlap; `all`: wait for the whole load). Modifies, under `python/sglang/srt/`, `environ.py`, `managers/cache_controller.py`, `mem_cache/hybrid_cache/hybrid_cache_controller.py` and `mem_cache/l2_transfer.py`. `test/registered/unit/mem_cache/test_hicache_staged_write_back_dispatch.py` sets the new controller fields. |
| decode path | **Output-changing when on:** `SGLANG_GDN_QKVZ_NVFP4` (off in code, on in `serve-fast.sh`) keeps a second, NVFP4 copy of the GDN input projections after the target loads and uses an NVFP4 GEMV for small decode batches (about 0.55 GB less KV pool); on a shape, dtype, device or memory mismatch it logs and keeps the FP8 path. The H4 draft-loop trims (`HBMTP_PB_TRIM1`–`5`, off in code; the `h4-trims/` patches 01–05, now in the tree; `h4-trims/README.md` says what each does) are output-identical. `adaptive/w16_c4.json`: seat 2 warms up over 100 batches and steps down only with a 0.15 margin. Modifies `python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py` and, under `python/sglang/srt/`, `disaggregation/decode.py`, `disaggregation/prefill.py`, `environ.py`, `layers/attention/hybrid_linear_attn_backend.py`, `layers/attention/qsa/mqa.py`, `managers/scheduler_components/weight_updater.py`, `mem_cache/mamba_checkpoint_pool.py`, `mem_cache/memory_pool.py`, `mem_cache/multi_ended_allocator.py`, `mem_cache/pool_host/mamba.py`, `model_executor/model_runner.py`, `models/qwen3_5.py`, `models/qwen4_exp.py`, `models/qwen4_exp_mtp.py` and `speculative/eagle_worker_v2.py`; changes the added `python/sglang/kernels/ops/speculative/sparse_rs.py` and `adaptive/w16_c4.json`. Adds the decode files in the table below. `test/test_c8_table.py` checks the CONC 4 and CONC 8 tables. |
| start-up defaults | `serve-fast.sh` turns the start-up switches on, pins the HiCache host pool before the weights load for both editions, turns the H4 trims 1–4 on and sets two **output-changing** defaults: `SGLANG_GDN_QKVZ_NVFP4=1` in the `wa` profile (off: `SGLANG_GDN_QKVZ_NVFP4=0`) and `OEA_K0=1` for hyper pro `wa` at CONC 4 and 8 (off: `OEA_K0=6`). `test/test_hicache_prepin_launcher.py` covers both editions. README.md lists both output-changing defaults and their off values; the `oea` helper comment names the new launch value. |
| key-split prefill | `SGLANG_QSA_MQA_KSPLIT` (exact `1` opts in; off in code, on in `serve-fast.sh`): a key-split variant of the absolute QSA MQA prefill kernel; logits are bit-identical to the single-pass kernel. The request-relative path is unchanged. Modifies `environ.py` and `layers/attention/qsa/mqa.py` under `python/sglang/srt/`, and `serve-fast.sh`. |
| admin key handoff | `serve-local.sh` and `server.py` keep the launcher-provided admin key out of process command lines while preserving key generation, validation and precedence. `test/registered/unit/test_argv_redaction.py` verifies the handoff and diagnostic redaction. |
| GDN prefill warm-up | `SGLANG_GDN_PREFILL_WARM` (default `1`) primes both fused FlashInfer prefill variants on SM12x, with and without state checkpoints. Modifies `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py`. `test/test_gdn_prefill_warm.py` covers dispatch and serving argument dtypes. |
| GDN DSL object cache | With `SGLANG_GDN_AOT=1` and `CUTE_DSL_CACHE_DIR` set, the FlashInfer overlays reuse plain CuTe DSL objects for GDN kernels compiled through `cached_compile`, including CP and fused prefill. Updates both `custom_compile_cache.py` overlays and `flashinfer-overlays/MANIFEST.json`. `test/test_gdn_dsl_object_cache.py` covers hits, invalidation and fallback. |
| packed MXFP4 KV & hyperloop | Real-packed `RHT-256 + OCP MXFP4` QSA KV cache (`SGLANG_QSA_PACKED_MXFP4`) and Looped Transformer recurrent-depth runtime (`qwen4_exp_looped.py`, `adaptive/w16_c8_loop_t{2,3}.json`, `FLASH_NEXT_EDITION=hyperloop`). `test/test_hyperloop_launcher.py` covers launcher wiring and layer expansion. |
| v3 10-track integration (2026-12-04) | Full SM120 decode, prefill, concurrency, start-up and high-concurrency upgrades: RHT-256 MSE 4-bit dense (`d4_rht`, `rht_4bit_gemv.py`, `rht256_sm120.cu` + on-disk cache), H22 hybrid 49K dual-stream `lm_head`, unified 32K+256 4-in-1 draft head & fused step kernels (`hb_1k_kernels.py`), SM120 low-M NVFP4 W4A16 Fused MoE (`sm120_lowm_moe.cu`, `sm120_lowm_moe.py`, `lowm_moe_compat.py`), in-prologue Q14 batch-consensus L-OEA for `bs=1..8` (`loea_compat.py`, `dynk_router.py`, `policies/dynk_schedules.json`, `vtoea` prologue), exact SM120 W8A16/QSA/HC/MoE speedups, fast prefill (`hc_prefill_triton.py` with `bf16` lossless default on `normal`, per-token FP4 dense prefill `fp4_pertok`, QSA paged + fast top-k), fast start-up (`_hf_lazy_hook.py`, `_spawn_trampoline.py`, `lazy_compile.py`, `BulkPlan` cache, GDN WY AOT cache, mmap/pin-late PLE early reader), and `minigun32` pinned `ExpertTierBulkLoader` (`bulk.py`, `hostcopy.py`, `pin.py`, sparse high-BS graphs). |
| v4 7-track + v5 + hyperloop v5 (2026-12-07) | **v4 (7 tracks)**: fast boot (`_prefork_scheduler.py`, `boot_fast_utils.py`, `mtp_expert_cache.py`, `mtp_embed_cache.py`, RAM+cgroup guarded page-cache fast path, fast MoE bulk pump, register-after-target PLE gate); SM120 low-M MoE v2.6 deterministic FP32 finalize (`M<=128, E<=512`, default ON across `normal`/`super`/`hyper`/`hyperpro`/`hyperloop`/`minigun32`); SM120 non-MoE decode kernels (`sm120_decode_kernels.{cu,py}`, strictly isolated off `normal`/`super`/`minigun32`); SM120 draft-fast CUDA kernels & CUDA 13 native `WHILE` graph (`sm120_draft_fast.{cu,py}`); mathematically lossless Hybrid PLD + dynamic `W=32` burst + Schur-doubling WY GDN (`hybrid_pld.py`, `gdn_wy_t32.py`); high-concurrency `conc-1200` (HC Mix2 `M<=64/128`, `GDN_BOUNDARY_COND`, Poisson batch Q14 L-OEA, `minigun32` route-only Q14); fast SM120 prefill (`gdn_prefill_triton.py`, RHT-256 `z_scale` defer, QSA `DENSE_CAUSAL` + lossless `splitD_bf16` + SMEM `(64, 4, 2)` multi-batch fix). **v5 (3 tracks)**: SM120 native FP4×FP4 `OMMA.SF.16864` MoE v3 (`M>=16`), 1-launch NVFP4 Shared Expert, 1-launch GDN `qkvz+ba` (`M<=8`), 0-atomic `out_proj v4` (`M<=4`), SM120 Blackwell `pdl_finish_cta` barrier fix, and opt-in `sm120_mxfp6.py` / `sm120_green_ctx.py`; `eagle_utils.py` `custom_logit_processor` fix + dynamic `<think>` token IDs (`248068/248069`) + opt-in `ThinkGuard-CUSUM` / `DRY-Spec` / `ASC-Think` (`think_guard.py`, `asc_think.py`, default OFF); opt-in CPU 4-bit N-gram PLE PTQ (`SGLANG_PLE_Q4`, `ple_q4.py`, `ple_q4_cpu.cpp`) and opt-in SM120 hybrid 3-bit `E2M1-ODD` MoE (`SGLANG_SM120_SUB4BIT_MOE`, `sm120_sub4bit_moe.{cu,py}`, `lowbit_moe_compat.py`). **hyperloop v5**: Triton fused cross-pass/workspace/LoRA kernels (`qwen4_exp_looped_kernels.py`), `o_proj`/`out_proj` unrotated LoRA + RHT-256 `normed_ptr` fusion, and 64L/80L accuracy guards (`PRUNE_TAU=0`, `L1_guard_p2_k4`, W4A16 MoE v2.6 det, SE CUDA guard). Newly modified upstream files: `python/sglang/kernels/ops/attention/fla/layernorm_gated.py` (retaining Tri Dao / FLA / Triton MIT notices), `python/sglang/kernels/ops/attention/fused_qk_rmsnorm_rope_gate.py`, `python/sglang/srt/constrained/grammar_manager.py`, `python/sglang/srt/layers/attention/mamba/mamba2_metadata.py`, `python/sglang/srt/layers/attention/qsa/kernel.py`, `python/sglang/srt/managers/schedule_batch.py`, `python/sglang/srt/managers/scheduler_components/batch_result_processor.py`, `python/sglang/srt/sampling/custom_logit_processor.py`. |

| v6 stability, SASS opt, PLD v2, fast boot/TTFT, opt-in ReplaySSM v2 / SparseCtx / bench hooks & hyperloop v6 (2026-12-09) | **Layer 1 (stability & hyperloop v6 core)**: unified SM120 C5F clean hardware CTA EXIT across all 111 PDL call sites (64 Triton `pdl_trigger` + 47 CUDA `pdl_finish_cta` across all 5 `.cu` files; `0 PREEXIT` / `0 CCTL.IVALL` / 0-spill) and eliminated pre-store `PREEXIT`; Split-K counter `.cg` cache bypass & 3-slot `_SLOT` scratch isolation; `fast_topk.cuh` `__syncthreads()`; `reject_sampling.py` OOV fallback; speculative penalty accumulation fix (`schedule_batch.py`, `penaltylib/*`); `HybridPLD` slot release, `pin_memory` guard & bench-toggle `recommended_bs1_steps` reset; `ThinkGuard` 4096-window O(1) DRY with `dry_reset_on_think_end=1` (`</think>` ring reset, enabled by default on `hyperloop` with `DRY_SCOPE=all, DRY_WINDOW=4096, DRY_LONG_BYPASS=24, DRY_SEED_PROMPT=0, DRY_RESET_ON_THINK_END=1`); strict `normal` dirty-shell isolation & opt-in 1-flag `HB_STABLE_TOOLCALL=1` preset (`$CACHE_BASE` VT cache isolation) in `serve-fast.sh`; `hyperloop` v6 `anchor` clone fix (preventing 31× in-place corruption of upper 32 virtual layers), `M>=2` fused Triton kernel activation, 64L HiCache prepin unit scaling (`557056`), `fp4_kv_cache_quant_method.py` `loop_pass_layers` scale loading, `rht256_sm120.cu` `__restrict__` alias fix, and `qwen4_exp_looped.py` `get_asc_think_manager` fix. **Layer 2 (SM120 SASS opt)**: native `cvt.rn.bf16x2.e4m3x2`, 0-SMEM MoE v2.6 `fc2`, `hc_k2_up_fp8`, `se_fused_nvfp4` K128, clean CTA EXIT, and 0-stack / 0-spill across all SM120 kernels. **Layer 3 (PLD v2 & opt-in TreeWY)**: lossless `PLD v2 ThinkTmpl` (`SGLANG_HYBRID_PLD_V2=1` default ON for `hyper`/`hyperpro`/`hyperloop`, OFF for `normal`/`super`) + opt-in `TreeWY`/`LumoTree`/`Graft` (`gdn_tree_wy_schur.py`, `lumotree_ops.py`, `lumotree_triton.py`, `tree_rs.py`, default OFF). **Layer 4 (boot, TTFT & PLE-Q4)**: `InprocPleReader` anon-mmap PLE reader, `SGLANG_PLE_Q4_THP=0` default + Zen 5 AVX-512 `ple_q4_cpu.cpp` packing/gather, early prefill first-token D2H, VLM text-only roundtrip skip, zero-sync SSM track metadata, O(1) `ContextTokenSlots`, lazy `cute_dsl/__init__.py` FlashInfer overlay, and `serve-local.sh --print` non-secret env var redaction fix (`MAX_TOTAL_TOKENS`, `SGLANG_THINK_GUARD_DRY_LONG_BYPASS`, `SGLANG_PREFILL_EARLY_FIRST_TOKEN`). **Layer 5–7 (opt-in default OFF)**: SM120 `ReplaySSM v2` (`SGLANG_GDN_REPLAYSSM_V2`, `sm120_replayssm_v2.cu`, `gdn_replayssm_v2.py`), classical-IR pure-`input_ids` multi-hop span selector `SparseCtx` (`SGLANG_SPARSE_CTX_ENABLE`, `sparse_ctx.py` + Layer-2 PLE cross-span boundary hygiene in `qwen4_exp.py`), and `SGLANG_HB_BENCH_V2_HOOKS` (`hb_bench_hooks.py`, `/v1/hb_bench/logits` default `concurrency=1`) + `bench/toolcall_long_stability.py`. Newly modified upstream files: `python/sglang/kernels/jit/csrc/elementwise/fast_topk.cuh`, `python/sglang/kernels/ops/attention/decode_attention.py`, `python/sglang/kernels/ops/mamba/triton_ops/mamba_ssm.py`, `python/sglang/kernels/ops/moe/{moe_align_small_numel,moe_fused_gate,pack_topk_ids,sigmoid_gate_topk_renorm}.py`, `python/sglang/kernels/ops/quantization/{fp8_kernel,fp8_quantize}.py` (retaining LightSeek Foundation MIT notice on `fp8_quantize.py`), `python/sglang/srt/entrypoints/openai/serving_chat.py`, `python/sglang/srt/managers/{io_struct,multi_tokenizer_mixin}.py`, `python/sglang/srt/mem_cache/mamba_radix_cache.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/sampling/penaltylib/{frequency_penalty,min_new_tokens,presence_penalty}.py`, `python/sglang/srt/sampling/sampling_batch_info.py`, `python/sglang/srt/utils/hf_transformers/tokenizer.py`. |

Added source files from these changes:

| added file | purpose |
|---|---|
| `python/sglang/_front_timing.py` | Opt-in start-up timing marks, including imports before logging is configured (`SGLANG_FRONT_TIMING`; start-up path). |
| `python/sglang/kernels/jit/cute_dsl_cache.py` | Opt-in disk cache for CuTe DSL host-wrapper compiles (`SGLANG_CUTE_DSL_PERSIST`; start-up path). |
| `python/sglang/kernels/ops/speculative/pb_dl.py` | The H4 draft-loop DL reset and the decision its sparse-RS finalizer uses (H4 trims; decode path). |
| `python/sglang/srt/layers/quantization/gdn_qkvz_nvfp4.py` | Optional target-only NVFP4 copy of the GDN input projections (`SGLANG_GDN_QKVZ_NVFP4`; decode path; output-changing when on). |
| `python/sglang/srt/mem_cache/pb_recovery_fence.py` | Fences physical Mamba slot consumers outside the target forward metadata (H4 trims; decode path). |
| `python/sglang/srt/model_loader/h2d_stager.py` | Pinned host staging for MoE weight loads (`SGLANG_MOE_STAGED_H2D`; start-up path). |
| `python/sglang/srt/model_loader/moe_bulk_loader.py` | Direct safetensors loading of the serialized NVFP4 expert parameters (`SGLANG_MOE_BULK_LOAD`; start-up path). |
| `python/sglang/srt/model_loader/ple_defer.py` | Reads the pinned PLE tables in parallel with the rest of start-up (`SGLANG_PLE_DEFER_LOAD`; start-up path). |
| `python/sglang/srt/model_loader/ple_early.py` | Takes the launcher's early PLE table and hands it to the host allocator (`SGLANG_PLE_EARLY_READ`; start-up path). |
| `python/sglang/srt/model_loader/ple_early_reader.py` | Reads the checkpoint PLE shards into a memfd before the scheduler imports (`SGLANG_PLE_EARLY_READ`; start-up path). |
| `loea_compat.py`, `python/sglang/srt/layers/moe/dynk_router.py`, `policies/dynk_schedules.json` | In-prologue Q14 batch-consensus L-OEA routing (`SGLANG_LOEA_PRESET`, `bs=1..8`). |
| `lowm_moe_compat.py`, `python/sglang/srt/layers/moe/sm120_lowm_moe.py`, `python/sglang/srt/layers/moe/csrc/{sm120_lowm_moe.cu,build_sm120_lowm_moe.py}` | Zero-copy SM120 low-M NVFP4 W4A16 Fused MoE kernel (`SGLANG_SM120_LOWM_MOE`). |
| `python/sglang/srt/layers/quantization/{hb_1k_kernels.py,rht256_sm120.cu,rht256_cuda.py,rht_4bit_gemv.py}` | SM120 RHT-256 CUDA kernel, 4-bit dense GEMV, H22 dual-stream, unified 4-in-1 draft head, and fused HC/MTP kernels (`HB_1K_*`). |
| `python/sglang/srt/layers/hc_prefill_triton.py` | Fused HyperConnection prefill kernels (`bf16` lossless for `normal`, `fp8` fast for `super`/`hyper`/`hyperpro`/`hyperloop`). |
| `python/sglang/srt/layers/moe/expert_tier/{bulk.py,hostcopy.py,pin.py}` | Bulk pinned `ExpertTierBulkLoader` for `minigun`/`minigun32`. |
| `python/sglang/{_hf_lazy_hook.py,srt/entrypoints/_spawn_trampoline.py,srt/utils/lazy_compile.py}` | Deferred front-end imports and compile-time start-up acceleration. |
| `python/sglang/srt/models/qwen4_exp_looped.py`, `python/sglang/srt/models/qwen4_exp_looped_kernels.py`, `python/sglang/srt/layers/attention/qsa/{packed_mxfp4.py,fakequant.py}` | Looped Transformer runtime, Triton fused mixer/LoRA kernels, and real-packed RHT-256 + OCP MXFP4 KV cache (`hyperloop` / `minigun32`). |
| `python/sglang/srt/entrypoints/_prefork_scheduler.py`, `python/sglang/srt/model_loader/{boot_fast_utils.py,mtp_embed_cache.py,mtp_expert_cache.py}` | Pre-fork scheduler worker, RAM+cgroup page-cache guard, and atomic MTP draft caches (v4 fast boot). |
| `python/sglang/srt/layers/attention/linear/{gdn_prefill_triton.py,kernels/gdn_wy_t32.py}` | SM120 GDN prefill Triton kernels and Schur-doubling `T=32` WY GDN verify/recover kernels (v4 prefill & PLD). |
| `python/sglang/srt/layers/quantization/{sm120_decode_kernels.cu,sm120_decode_kernels.py,sm120_mxfp6.py,sm120_green_ctx.py}` | SM120 native CUDA decode/verify kernels (1-launch NVFP4 SE, 1-launch GDN `qkvz+ba`, `out_proj v3/v4`, HC Mix2, Router Softmax, `pdl_finish_cta`, plus opt-in MXFP6 and Green Contexts). |
| `python/sglang/srt/speculative/{sm120_draft_fast.py,csrc/sm120_draft_fast.cu,csrc/build_sm120_draft_fast.py,hybrid_pld.py}` | SM120 1-layer MTP draft-fast CUDA kernels, CUDA 13 native `WHILE` graph bridge, and Hybrid PLD + `W=32` burst engine. |
| `python/sglang/srt/speculative/{think_guard.py,asc_think.py}` | Opt-in `ThinkGuard-CUSUM`, confidence-gated NoWait, `DRY-Spec` loop breaker, and `ASC-Think` steering (`SGLANG_THINK_GUARD`, `SGLANG_ASC_THINK_VEC`). |
| `lowbit_moe_compat.py`, `python/sglang/srt/layers/moe/{sm120_sub4bit_moe.py,csrc/sm120_sub4bit_moe.cu,csrc/build_sm120_sub4bit_moe.py}` | Opt-in SM120 hybrid 3-bit `E2M1-ODD` + NVFP4 Super-Experts MoE (`SGLANG_SM120_SUB4BIT_MOE`). |
| `python/sglang/srt/models/{ple_q4.py,csrc/ple_q4_cpu.cpp,csrc/build_ple_q4_cpu.py}` | Opt-in CPU 4-bit Gaussian Lloyd-Max N-gram PLE PTQ + zero-copy GPU gather + AVX-512 packer (`SGLANG_PLE_Q4`). |
| `python/sglang/srt/layers/attention/linear/kernels/gdn_tree_wy_schur.py`, `python/sglang/srt/speculative/{lumotree_ops.py,lumotree_triton.py,tree_rs.py}` | Opt-in same-budget dynamic speculative tree kernels (`TreeWY`, `LumoTree` PLE/QSA, `Graft`, exact tree rejection sampling; default OFF). |
| `python/sglang/srt/layers/attention/linear/{kernels/gdn_replayssm_v2.py,csrc/sm120_replayssm_v2.cu,csrc/build_sm120_replayssm_v2.py}` | Opt-in SM120 `ReplaySSM v2` FP8-H0 + periodic K=8 split-FP32 GDN verify/flush backend (`SGLANG_GDN_REPLAYSSM_V2`, default OFF). |
| `python/sglang/srt/managers/sparse_ctx.py` | Opt-in classical-IR pure-`input_ids` multi-hop long-context prefill & KV selector (`SGLANG_SPARSE_CTX_ENABLE`, default OFF, strict `normal` isolation, Layer-2 PLE cross-span boundary hygiene). |
| `python/sglang/srt/speculative/hb_bench_hooks.py`, `bench/{toolcall_long_stability.py,test_toolcall_long_stability.py}` | Opt-in `hb-bench-v2` forced-token replay / logit-KL server hooks (`SGLANG_HB_BENCH_V2_HOOKS`, default OFF) and long-range multi-turn tool-call stability benchmark suite. |

Added test files from these changes:

| added file | coverage |
|---|---|
| `test/registered/kernels/test_qsa_paged_prefill_cpu.py` | QSA paged prefill on CPU (expert tier). |
| `test/registered/kernels/test_qsa_relative_prefill_cpu.py` | CPU reference row windows, key-split bounds, host-derived widths and switch-off dispatch (relative prefill). Runs without CUDA or TileLang kernels. |
| `test/test_build_hot_set.py` | Hot-set builder (expert tier). |
| `test/test_c8_table.py` | CONC=8 adaptive table (expert tier). |
| `test/test_expert_tier_interpreter.py` | Expert-tier kernels in the interpreter (expert tier). |
| `test/test_expert_tier_launcher.py` | Expert-tier launcher settings (expert tier). |
| `test/test_hicache_prepin_launcher.py` | HiCache prepin launcher settings (HiCache prepin). |
| `test/test_hyperloop_launcher.py` | `normal`/`hyperpro`/`hyperloop`/`minigun32` launcher defaults and Looped layer expansion. |
| `test/srt/layers/{test_sm120_lowm_moe.py,test_hb_v4_conc.py,test_hb_v5_4ms_b12x.py}` | SM120 low-M MoE v2/v3, high-concurrency Q14 L-OEA / HC / GDN, and v5 4ms decode contracts. |
| `test/srt/{test_think_guard.py,test_sm120_sub4bit_and_ple_q4_cpu.py,test_hyperloop_v3_parity_cpu.py,test_hyperloop_v3_parity_gpu.py}` | `ThinkGuard`/`DRY-Spec`/`ASC-Think`, CPU 4-bit PLE & 3-bit `E2M1-ODD` MoE, and `hyperloop` parity tests. |
| `test/srt/{test_hb_v6_step1_cpu.py,test_hb_v6_treewy_cpu.py,test_hb_v6_lumotree_triton_cpu.py,test_hb_v6_boot_ttft_cpu.py,test_hb_v6_replayssm_v2_cpu.py,test_sparse_ctx_cpu.py}` | CPU unit suites for v6 `PLD v2 ThinkTmpl`, `TreeWY`/`LumoTree`/`Graft`, faster boot/TTFT & AVX-512 `PLE-Q4`, `ReplaySSM v2`, and `SparseCtx`. |

The notice header was added to `sparse_attn.py` and `fused_moe_triton/layer.py`, which the expert
tier modified without it.
