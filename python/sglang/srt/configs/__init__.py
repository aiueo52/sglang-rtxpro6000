# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

import importlib as _importlib
import os as _os

if _os.getenv("SGLANG_FAST_FRONT") == "1":
    _LAZY_CONFIGS = {
        "AfmoeConfig": ("sglang.srt.configs.afmoe", "AfmoeConfig"),
        "BailingHybridConfig": ("sglang.srt.configs.bailing_hybrid", "BailingHybridConfig"),
        "ChatGLMConfig": ("sglang.srt.configs.chatglm", "ChatGLMConfig"),
        "Cohere2MoeConfig": ("sglang.srt.configs.cohere2_moe", "Cohere2MoeConfig"),
        "DbrxConfig": ("sglang.srt.configs.dbrx", "DbrxConfig"),
        "DeepseekVL2Config": ("sglang.srt.configs.deepseekvl2", "DeepseekVL2Config"),
        "Dots3Config": ("sglang.srt.configs.dots3", "Dots3Config"),
        "DotsOCRConfig": ("sglang.srt.configs.dots_ocr", "DotsOCRConfig"),
        "DotsVLMConfig": ("sglang.srt.configs.dots_vlm", "DotsVLMConfig"),
        "ExaoneConfig": ("sglang.srt.configs.exaone", "ExaoneConfig"),
        "FalconH1Config": ("sglang.srt.configs.falcon_h1", "FalconH1Config"),
        "GraniteMoeHybridConfig": ("sglang.srt.configs.granitemoehybrid", "GraniteMoeHybridConfig"),
        "InklingAudioConfig": ("sglang.srt.configs.inkling", "InklingAudioConfig"),
        "InklingMMConfig": ("sglang.srt.configs.inkling", "InklingMMConfig"),
        "InklingModelConfig": ("sglang.srt.configs.inkling", "InklingModelConfig"),
        "InklingVisionConfig": ("sglang.srt.configs.inkling", "InklingVisionConfig"),
        "InternS2MobiusConfig": ("sglang.srt.configs.interns2_mobius", "InternS2MobiusConfig"),
        "InternS2MobiusTextConfig": ("sglang.srt.configs.interns2_mobius", "InternS2MobiusTextConfig"),
        "InternS2MobiusVisionConfig": ("sglang.srt.configs.interns2_mobius", "InternS2MobiusVisionConfig"),
        "InternS2PreviewConfig": ("sglang.srt.configs.interns2preview", "InternS2PreviewConfig"),
        "MultiModalityConfig": ("sglang.srt.configs.janus_pro", "MultiModalityConfig"),
        "JetNemotronConfig": ("sglang.srt.configs.jet_nemotron", "JetNemotronConfig"),
        "JetVLMConfig": ("sglang.srt.configs.jet_vlm", "JetVLMConfig"),
        "KimiK3Config": ("sglang.srt.configs.kimi_k3", "KimiK3Config"),
        "KimiK25Config": ("sglang.srt.configs.kimi_k25", "KimiK25Config"),
        "KimiLinearConfig": ("sglang.srt.configs.kimi_linear", "KimiLinearConfig"),
        "KimiVLConfig": ("sglang.srt.configs.kimi_vl", "KimiVLConfig"),
        "MoonViTConfig": ("sglang.srt.configs.kimi_vl_moonvit", "MoonViTConfig"),
        "LagunaConfig": ("sglang.srt.configs.laguna", "LagunaConfig"),
        "Lfm2Config": ("sglang.srt.configs.lfm2", "Lfm2Config"),
        "Lfm2MoeConfig": ("sglang.srt.configs.lfm2_moe", "Lfm2MoeConfig"),
        "Lfm2VlConfig": ("sglang.srt.configs.lfm2_vl", "Lfm2VlConfig"),
        "LocateAnythingConfig": ("sglang.srt.configs.locate_anything", "LocateAnythingConfig"),
        "LongcatFlashConfig": ("sglang.srt.configs.longcat_flash", "LongcatFlashConfig"),
        "MiniCPMHybridConfig": ("sglang.srt.configs.minicpm", "MiniCPMHybridConfig"),
        "MiniCPMV4_6Config": ("sglang.srt.configs.minicpmv4_6", "MiniCPMV4_6Config"),
        "MiniCPMV4_6VisionConfig": ("sglang.srt.configs.minicpmv4_6", "MiniCPMV4_6VisionConfig"),
        "MiniMaxM3VLConfig": ("sglang.srt.configs.minimax_vl", "MiniMaxM3VLConfig"),
        "MuseGlimmerAssistantConfig": ("sglang.srt.configs.muse_glimmer", "MuseGlimmerAssistantConfig"),
        "MuseGlimmerConfig": ("sglang.srt.configs.muse_glimmer", "MuseGlimmerConfig"),
        "NemotronH_Nano_Omni_Reasoning_V3_Config": ("sglang.srt.configs.nano_nemotron_vl", "NemotronH_Nano_Omni_Reasoning_V3_Config"),
        "NemotronH_Nano_VL_V2_Config": ("sglang.srt.configs.nano_nemotron_vl", "NemotronH_Nano_VL_V2_Config"),
        "NemotronHConfig": ("sglang.srt.configs.nemotron_h", "NemotronHConfig"),
        "NemotronHPuzzleConfig": ("sglang.srt.configs.nemotron_h", "NemotronHPuzzleConfig"),
        "Olmo3Config": ("sglang.srt.configs.olmo3", "Olmo3Config"),
        "Qwen3_5Config": ("sglang.srt.configs.qwen3_5", "Qwen3_5Config"),
        "Qwen3_5MoeConfig": ("sglang.srt.configs.qwen3_5", "Qwen3_5MoeConfig"),
        "Qwen3_5MoeTextConfig": ("sglang.srt.configs.qwen3_5", "Qwen3_5MoeTextConfig"),
        "Qwen3_5TextConfig": ("sglang.srt.configs.qwen3_5", "Qwen3_5TextConfig"),
        "Qwen3ASRConfig": ("sglang.srt.configs.qwen3_asr", "Qwen3ASRConfig"),
        "Qwen3NextConfig": ("sglang.srt.configs.qwen3_next", "Qwen3NextConfig"),
        "Qwen4ExpConfig": ("sglang.srt.configs.qwen4_exp", "Qwen4ExpConfig"),
        "Qwen4ExpTextConfig": ("sglang.srt.configs.qwen4_exp", "Qwen4ExpTextConfig"),
        "Spark2_5Config": ("sglang.srt.configs.spark2_5", "Spark2_5Config"),
        "Step3TextConfig": ("sglang.srt.configs.step3_vl", "Step3TextConfig"),
        "Step3VisionEncoderConfig": ("sglang.srt.configs.step3_vl", "Step3VisionEncoderConfig"),
        "Step3VLConfig": ("sglang.srt.configs.step3_vl", "Step3VLConfig"),
        "Step3p5Config": ("sglang.srt.configs.step3p5", "Step3p5Config"),
        "Step3p7Config": ("sglang.srt.configs.step3p7", "Step3p7Config"),
        "UnlimitedVLConfig": ("sglang.srt.configs.unlimited_ocr", "UnlimitedVLConfig"),
        "ZayaConfig": ("sglang.srt.configs.zaya", "ZayaConfig"),
    }

    def __getattr__(name):
        spec = _LAZY_CONFIGS.get(name)
        if spec is not None:
            mod_name, attr_name = spec
            val = getattr(_importlib.import_module(mod_name), attr_name)
            globals()[name] = val
            return val
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
else:
    from sglang.srt.configs.afmoe import AfmoeConfig
    from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
    from sglang.srt.configs.chatglm import ChatGLMConfig
    from sglang.srt.configs.cohere2_moe import Cohere2MoeConfig
    from sglang.srt.configs.dbrx import DbrxConfig
    from sglang.srt.configs.deepseekvl2 import DeepseekVL2Config
    from sglang.srt.configs.dots3 import Dots3Config
    from sglang.srt.configs.dots_ocr import DotsOCRConfig
    from sglang.srt.configs.dots_vlm import DotsVLMConfig
    from sglang.srt.configs.exaone import ExaoneConfig
    from sglang.srt.configs.falcon_h1 import FalconH1Config
    from sglang.srt.configs.granitemoehybrid import GraniteMoeHybridConfig
    from sglang.srt.configs.inkling import (
        InklingAudioConfig,
        InklingMMConfig,
        InklingModelConfig,
        InklingVisionConfig,
    )
    from sglang.srt.configs.interns2_mobius import (
        InternS2MobiusConfig,
        InternS2MobiusTextConfig,
        InternS2MobiusVisionConfig,
    )
    from sglang.srt.configs.interns2preview import InternS2PreviewConfig
    from sglang.srt.configs.janus_pro import MultiModalityConfig
    from sglang.srt.configs.jet_nemotron import JetNemotronConfig
    from sglang.srt.configs.jet_vlm import JetVLMConfig
    from sglang.srt.configs.kimi_k3 import KimiK3Config
    from sglang.srt.configs.kimi_k25 import KimiK25Config
    from sglang.srt.configs.kimi_linear import KimiLinearConfig
    from sglang.srt.configs.kimi_vl import KimiVLConfig
    from sglang.srt.configs.kimi_vl_moonvit import MoonViTConfig
    from sglang.srt.configs.laguna import LagunaConfig
    from sglang.srt.configs.lfm2 import Lfm2Config
    from sglang.srt.configs.lfm2_moe import Lfm2MoeConfig
    from sglang.srt.configs.lfm2_vl import Lfm2VlConfig
    from sglang.srt.configs.locate_anything import LocateAnythingConfig
    from sglang.srt.configs.longcat_flash import LongcatFlashConfig
    from sglang.srt.configs.minicpm import MiniCPMHybridConfig
    from sglang.srt.configs.minicpmv4_6 import MiniCPMV4_6Config, MiniCPMV4_6VisionConfig
    from sglang.srt.configs.minimax_vl import MiniMaxM3VLConfig
    from sglang.srt.configs.muse_glimmer import (
        MuseGlimmerAssistantConfig,
        MuseGlimmerConfig,
    )
    from sglang.srt.configs.nano_nemotron_vl import (
        NemotronH_Nano_Omni_Reasoning_V3_Config,
        NemotronH_Nano_VL_V2_Config,
    )
    from sglang.srt.configs.nemotron_h import NemotronHConfig, NemotronHPuzzleConfig
    from sglang.srt.configs.olmo3 import Olmo3Config
    from sglang.srt.configs.qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5MoeConfig,
        Qwen3_5MoeTextConfig,
        Qwen3_5TextConfig,
    )
    from sglang.srt.configs.qwen3_asr import Qwen3ASRConfig
    from sglang.srt.configs.qwen3_next import Qwen3NextConfig
    from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
    from sglang.srt.configs.spark2_5 import Spark2_5Config
    from sglang.srt.configs.step3_vl import (
        Step3TextConfig,
        Step3VisionEncoderConfig,
        Step3VLConfig,
    )
    from sglang.srt.configs.step3p5 import Step3p5Config
    from sglang.srt.configs.step3p7 import Step3p7Config
    from sglang.srt.configs.unlimited_ocr import UnlimitedVLConfig
    from sglang.srt.configs.zaya import ZayaConfig

__all__ = [
    "AfmoeConfig",
    "BailingHybridConfig",
    "ExaoneConfig",
    "ChatGLMConfig",
    "DbrxConfig",
    "DeepseekVL2Config",
    "LongcatFlashConfig",
    "MultiModalityConfig",
    "KimiVLConfig",
    "MoonViTConfig",
    "Step3VLConfig",
    "Step3TextConfig",
    "Step3VisionEncoderConfig",
    "Olmo3Config",
    "MuseGlimmerConfig",
    "MuseGlimmerAssistantConfig",
    "KimiLinearConfig",
    "KimiK3Config",
    "KimiK25Config",
    "LagunaConfig",
    "Qwen3NextConfig",
    "Qwen4ExpConfig",
    "Qwen4ExpTextConfig",
    "Qwen3_5Config",
    "Qwen3_5MoeConfig",
    "Qwen3_5TextConfig",
    "Qwen3_5MoeTextConfig",
    "InternS2PreviewConfig",
    "InternS2MobiusConfig",
    "InternS2MobiusTextConfig",
    "InternS2MobiusVisionConfig",
    "DotsVLMConfig",
    "DotsOCRConfig",
    "Dots3Config",
    "FalconH1Config",
    "GraniteMoeHybridConfig",
    "Lfm2Config",
    "Lfm2MoeConfig",
    "Lfm2VlConfig",
    "LocateAnythingConfig",
    "MiniCPMV4_6Config",
    "MiniCPMV4_6VisionConfig",
    "NemotronHConfig",
    "NemotronHPuzzleConfig",
    "NemotronH_Nano_VL_V2_Config",
    "NemotronH_Nano_Omni_Reasoning_V3_Config",
    "JetNemotronConfig",
    "JetVLMConfig",
    "MiniCPMHybridConfig",
    "Step3p5Config",
    "MiniMaxM3VLConfig",
    "Spark2_5Config",
    "Step3p7Config",
    "Qwen3ASRConfig",
    "InklingAudioConfig",
    "InklingMMConfig",
    "InklingModelConfig",
    "InklingVisionConfig",
    "UnlimitedVLConfig",
    "ZayaConfig",
]
