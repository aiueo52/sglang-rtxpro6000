# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

import importlib as _importlib
import os as _os

from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    BaseDispatcherConfig,
    CombineInput,
    CombineInputChecker,
    CombineInputFormat,
    DispatchOutput,
    DispatchOutputChecker,
    DispatchOutputFormat,
)

if _os.getenv("SGLANG_FAST_FRONT") == "1":
    _LAZY_EXPORTS = {
        "AscendTPCombineInput": "sglang.srt.layers.moe.token_dispatcher.ascend_tp",
        "AscendTPDispatcher": "sglang.srt.layers.moe.token_dispatcher.ascend_tp",
        "AscendTPDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.ascend_tp",
        "DeepEPConfig": "sglang.srt.layers.moe.token_dispatcher.deepep",
        "DeepEPDispatcher": "sglang.srt.layers.moe.token_dispatcher.deepep",
        "DeepEPLLCombineInput": "sglang.srt.layers.moe.token_dispatcher.deepep",
        "DeepEPLLDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.deepep",
        "DeepEPNormalCombineInput": "sglang.srt.layers.moe.token_dispatcher.deepep",
        "DeepEPNormalDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.deepep",
        "FlashinferDispatcher": "sglang.srt.layers.moe.token_dispatcher.flashinfer",
        "FlashinferDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.flashinfer",
        "MooncakeCombineInput": "sglang.srt.layers.moe.token_dispatcher.mooncake",
        "MooncakeDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.mooncake",
        "MooncakeEPDispatcher": "sglang.srt.layers.moe.token_dispatcher.mooncake",
        "MoriEPDispatcher": "sglang.srt.layers.moe.token_dispatcher.moriep",
        "MoriEPLLCombineInput": "sglang.srt.layers.moe.token_dispatcher.moriep",
        "MoriEPLLDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.moriep",
        "MoriEPNormalCombineInput": "sglang.srt.layers.moe.token_dispatcher.moriep",
        "MoriEPNormalDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.moriep",
        "NixlEPCombineInput": "sglang.srt.layers.moe.token_dispatcher.nixl",
        "NixlEPDispatcher": "sglang.srt.layers.moe.token_dispatcher.nixl",
        "NixlEPDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.nixl",
        "PplxCombineInput": "sglang.srt.layers.moe.token_dispatcher.pplx",
        "PplxDispatcher": "sglang.srt.layers.moe.token_dispatcher.pplx",
        "PplxDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.pplx",
        "StandardCombineInput": "sglang.srt.layers.moe.token_dispatcher.standard",
        "StandardDispatcher": "sglang.srt.layers.moe.token_dispatcher.standard",
        "StandardDispatchOutput": "sglang.srt.layers.moe.token_dispatcher.standard",
    }

    def __getattr__(name: str):
        mod_name = _LAZY_EXPORTS.get(name)
        if mod_name is not None:
            val = getattr(_importlib.import_module(mod_name), name)
            globals()[name] = val
            return val
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

else:
    from sglang.srt.layers.moe.token_dispatcher.ascend_tp import (
        AscendTPCombineInput,
        AscendTPDispatcher,
        AscendTPDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.deepep import (
        DeepEPConfig,
        DeepEPDispatcher,
        DeepEPLLCombineInput,
        DeepEPLLDispatchOutput,
        DeepEPNormalCombineInput,
        DeepEPNormalDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferDispatcher,
        FlashinferDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.mooncake import (
        MooncakeCombineInput,
        MooncakeDispatchOutput,
        MooncakeEPDispatcher,
    )
    from sglang.srt.layers.moe.token_dispatcher.moriep import (
        MoriEPDispatcher,
        MoriEPLLCombineInput,
        MoriEPLLDispatchOutput,
        MoriEPNormalCombineInput,
        MoriEPNormalDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.nixl import (
        NixlEPCombineInput,
        NixlEPDispatcher,
        NixlEPDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.pplx import (
        PplxCombineInput,
        PplxDispatcher,
        PplxDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatcher,
        StandardDispatchOutput,
    )

__all__ = [
    "BaseDispatcher",
    "BaseDispatcherConfig",
    "CombineInput",
    "CombineInputChecker",
    "CombineInputFormat",
    "DispatchOutput",
    "DispatchOutputFormat",
    "DispatchOutputChecker",
    "FlashinferDispatchOutput",
    "FlashinferDispatcher",
    "MooncakeCombineInput",
    "MooncakeDispatchOutput",
    "MooncakeEPDispatcher",
    "MoriEPNormalDispatchOutput",
    "MoriEPNormalCombineInput",
    "MoriEPLLDispatchOutput",
    "MoriEPLLCombineInput",
    "MoriEPDispatcher",
    "NixlEPCombineInput",
    "NixlEPDispatchOutput",
    "NixlEPDispatcher",
    "PplxCombineInput",
    "PplxDispatchOutput",
    "PplxDispatcher",
    "StandardDispatcher",
    "StandardDispatchOutput",
    "StandardCombineInput",
    "DeepEPConfig",
    "DeepEPDispatcher",
    "DeepEPNormalDispatchOutput",
    "DeepEPLLDispatchOutput",
    "DeepEPLLCombineInput",
    "DeepEPNormalCombineInput",
    "AscendTPDispatcher",
    "AscendTPDispatchOutput",
    "AscendTPCombineInput",
]
