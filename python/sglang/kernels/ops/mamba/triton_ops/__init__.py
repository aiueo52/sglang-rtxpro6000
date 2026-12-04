# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

import os as _os

if _os.getenv("SGLANG_FAST_FRONT") == "1":
    from .ssu_dispatch import (
        initialize_mamba_selective_state_update_backend,
        selective_state_update,
    )

    def __getattr__(name):
        if name == "PAD_SLOT_ID":
            from .mamba_ssm import PAD_SLOT_ID

            globals()["PAD_SLOT_ID"] = PAD_SLOT_ID
            return PAD_SLOT_ID
        if name == "mamba_chunk_scan_combined":
            from .ssd_combined import mamba_chunk_scan_combined

            globals()["mamba_chunk_scan_combined"] = mamba_chunk_scan_combined
            return mamba_chunk_scan_combined
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
else:
    from .mamba_ssm import PAD_SLOT_ID
    from .ssd_combined import mamba_chunk_scan_combined
    from .ssu_dispatch import (
        initialize_mamba_selective_state_update_backend,
        selective_state_update,
    )

__all__ = [
    "PAD_SLOT_ID",
    "selective_state_update",
    "mamba_chunk_scan_combined",
    "initialize_mamba_selective_state_update_backend",
]
