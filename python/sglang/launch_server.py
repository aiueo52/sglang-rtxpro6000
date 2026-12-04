# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

"""Launch the inference server."""

import asyncio
import os
import sys
import warnings

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.plugins import load_plugins

if os.getenv("SGLANG_FAST_FRONT") == "1":
    # Spawn re-imports this module but does not run the CLI parser.
    def prepare_server_args(argv):
        from sglang.srt.server_args import prepare_server_args as prepare

        return prepare(argv)

else:
    from sglang.srt.server_args import prepare_server_args

from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.common import suppress_noisy_warnings

suppress_noisy_warnings()


def run_server(server_args):
    """Run the server based on the gRPC flags and server_args.encoder_only."""
    # The flags dispatched on below are decided by resolution (`--grpc-mode`
    # folds into `smg_grpc_mode`), and `prepare_server_args` returns raw input.
    server_args.resolve_once()
    cfg = resolving_view(server_args)

    if cfg.encoder_only:
        # For encoder disaggregation
        if cfg.smg_grpc_mode or cfg.grpc_mode:
            from sglang.srt.disaggregation.encoder.grpc_server import (
                serve_grpc_encoder,
            )

            asyncio.run(serve_grpc_encoder(server_args))
        else:
            from sglang.srt.disaggregation.encoder.http_server import launch_server

            launch_server(server_args)
    elif cfg.smg_grpc_mode:
        # Legacy SMG gRPC server (--smg-grpc-mode, or the deprecated --grpc-mode
        # which __post_init__ folds into smg_grpc_mode). The native Rust gRPC
        # server is a separate path, enabled by --grpc-port, that starts
        # alongside the default HTTP server below.
        from sglang.srt.entrypoints.grpc_server import serve_grpc

        asyncio.run(serve_grpc(server_args))
    elif cfg.use_ray:
        # Ray mode: HTTP mode with Ray backend.
        try:
            from sglang.srt.ray.http_server import launch_server
        except ImportError:
            raise ImportError(
                "Ray is required for --use-ray mode. "
                "Install it with: pip install 'sglang[ray]'"
            )

        launch_server(server_args)
    else:
        # Default mode: HTTP mode.
        if os.getenv("SGLANG_FAST_FRONT") == "1":
            from sglang.srt.entrypoints.engine import (
                Engine,
                init_tokenizer_manager,
                run_detokenizer_process,
                run_scheduler_process,
            )

            http_mod_box = []

            def _preimport_http_server():
                import sglang.srt.entrypoints.http_server as _http_server

                http_mod_box.append(_http_server)

            (
                tokenizer_manager,
                template_manager,
                port_args,
                scheduler_init_result,
                subprocess_watchdog,
                _weight_cache_daemon_procs,
            ) = Engine._launch_subprocesses(
                server_args=server_args,
                init_tokenizer_manager_func=init_tokenizer_manager,
                run_scheduler_process_func=run_scheduler_process,
                run_detokenizer_process_func=run_detokenizer_process,
                on_workers_spawned=_preimport_http_server,
            )
            http_server = (
                http_mod_box[0]
                if http_mod_box
                else __import__(
                    "sglang.srt.entrypoints.http_server",
                    fromlist=["_setup_and_run_http_server"],
                )
            )
            from sglang.srt.environ import envs

            if envs.SGLANG_RUST_SERVER.get():
                from sglang.srt.runtime_context import get_serving

                if not get_serving().skip_server_warmup:
                    http_server._execute_server_warmup(server_args)
                http_server.logger.info("The server is fired up and ready to roll!")
                scheduler_init_result.block_until_scheduler_exits()
            else:
                http_server._setup_and_run_http_server(
                    server_args,
                    tokenizer_manager,
                    template_manager,
                    port_args,
                    scheduler_init_result.scheduler_infos,
                    subprocess_watchdog,
                )
        else:
            from sglang.srt.entrypoints.http_server import launch_server

            launch_server(server_args)


if __name__ == "__main__":
    warnings.warn(
        "'python -m sglang.launch_server' is still supported, but "
        "'sglang serve' is the recommended entrypoint.\n"
        "  Example: sglang serve --model-path <model> [options]",
        UserWarning,
        stacklevel=1,
    )

    load_plugins()

    server_args = prepare_server_args(sys.argv[1:])

    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
