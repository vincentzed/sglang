"""Config-time override declarations for qwen4_exp."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    get_default_attn_backend,
    mamba_extra_buffer_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def _checkpoint_kv_cache_quant_algo(hf_config: Any):
    for config in (hf_config, getattr(hf_config, "text_config", None)):
        quant = getattr(config, "quantization_config", None)
        if not isinstance(quant, dict):
            continue
        for scope in (quant, quant.get("quantization") or {}):
            if scope.get("kv_cache_quant_algo"):
                return scope["kv_cache_quant_algo"]
    return None


def _is_small_qwen4_on_large_gpu(text_config, platform) -> bool:
    """Return True for H<=2048 Qwen4 checkpoints running on >=180 GiB GPUs."""
    hidden_size = getattr(text_config, "hidden_size", None)
    if hidden_size is None or hidden_size > 2048:
        return False
    try:
        total_mem = platform.get_device_total_memory()
    except Exception:
        total_mem = 0
    return total_mem >= 180 * (1024**3)


@_register_for("Qwen4ExpForConditionalGeneration")
def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
    """Compressed QSA must own ``page_size`` here,
    so the qwen3_5 hybrid attention-shape policy is restated rather than shared.
    page_size=64 needs page-aligned full-KV allocation (slots are full_slot // ratio),
    which in turn needs the mamba extra-buffer strategy or --disable-radix-cache.
    """
    cfg = resolving_view(server_args)
    if (
        cfg.disaggregation_mode != "null"
        and cfg.disaggregation_transfer_backend == "mori"
        and cfg.pp_size > 1
    ):
        raise ValueError(
            "Qwen4-Exp PD with MORI requires --pp-size 1; MORI does not yet "
            "exchange the global QSA layer metadata needed to pair compact "
            "state descriptors across pipeline stages."
        )
    if cfg.enable_unified_memory:
        raise ValueError("Qwen4-Exp does not support --enable-unified-memory yet")
    overrides: Dict[str, Any] = {}

    text_config = getattr(hf_config, "text_config", hf_config)
    if cfg.ple_offload_embedding is None:
        import torch

        auto_ple_offload = (
            get_platform().is_cuda
            and model_config_of(server_args).dtype == torch.bfloat16
        )
        if auto_ple_offload and getattr(cfg, "ple_offload_backend", None) != "file":
            if envs.SGLANG_QWEN4_DISABLE_AUTO_PLE_OFFLOAD.get() or _is_small_qwen4_on_large_gpu(
                text_config, get_platform()
            ):
                auto_ple_offload = False
        overrides["ple_offload_embedding"] = auto_ple_offload
    if cfg.enable_layernorm_sp and getattr(text_config, "num_experts", None) is None:
        raise ValueError("--enable-layernorm-sp does not support dense Qwen4-Exp yet")
    if (
        getattr(text_config, "num_experts", None) is not None
        and cfg.moe_dense_tp_size == 1
    ):
        overrides["moe_dense_tp_size"] = None

    if get_platform().is_sm100 and cfg.attention_backend is None:
        sm100_default_attn_backend = "triton"
        default_attn_backend = get_default_attn_backend(
            server_args,
            use_mla_backend=use_mla_backend(server_args),
            model_config=model_config_of(server_args),
        )
        if default_attn_backend == "trtllm_mha" and not (
            not mamba_extra_buffer_of(resolved_view(server_args))
            and not cfg.disable_radix_cache
            and cfg.speculative_algorithm is None
        ):
            sm100_default_attn_backend = "trtllm_mha"
        overrides["attention_backend"] = sm100_default_attn_backend
        overrides["page_size"] = 64 if sm100_default_attn_backend == "trtllm_mha" else 1

    from sglang.srt.configs.qwen4_exp import QWEN4_MODEL_TYPES
    from sglang.srt.layers.attention.qsa.config import (
        parse_qsa_profile,
    )

    profile = parse_qsa_profile(hf_config)
    if cfg.qsa_indexer_dtype == "fp8_e4m3":
        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.
        platform = get_platform()
        if not (
            platform.is_cuda
            and (platform.is_sm90 or platform.is_sm100 or platform.is_sm120)
        ):
            raise ValueError(
                "--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100/SM120 GPU"
            )
        if profile is None:
            raise ValueError(
                "--qsa-indexer-dtype fp8_e4m3 requires the compressed QSA indexer"
            )
    import torch

    platform = get_platform()
    fp4_kv_supported = platform.is_cuda and platform.is_blackwell
    fp4_kv_unsupported_features = (
        cfg.attn_cp_size > 1
        or cfg.enable_nvidia_megakernel
        or cfg.disaggregation_mode != "null"
        or cfg.enable_lmcache
    )
    draft_kv_cache_dtype = cfg.speculative_draft_kv_cache_dtype
    if draft_kv_cache_dtype == "auto":
        draft_kv_cache_dtype = None
    spec_algo = getattr(cfg, "speculative_algorithm", None)
    is_dflash = False
    if spec_algo is not None:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        is_dflash = SpeculativeAlgorithm.from_string(spec_algo).is_dflash_family()
    if is_dflash and draft_kv_cache_dtype is None:
        # DFlash drafts use standard attention rather than QSA, so keep their
        # KV cache in BF16 when the target uses fp4_e4m3_block16.
        draft_kv_cache_dtype = overrides["speculative_draft_kv_cache_dtype"] = "bf16"
    kv_cache_dtype = cfg.kv_cache_dtype
    if (
        kv_cache_dtype == "auto"
        and fp4_kv_supported
        and hasattr(torch, "float4_e2m1fn_x2")
        and profile is not None
        and getattr(text_config, "source_model_type", None) in QWEN4_MODEL_TYPES
        and not _checkpoint_kv_cache_quant_algo(hf_config)
        and not fp4_kv_unsupported_features
        and not cfg.prefill_only_disable_kv_cache
        and cfg.dcp_size <= 1
        and (is_dflash or draft_kv_cache_dtype in (None, "fp4_e4m3_block16"))
    ):
        kv_cache_dtype = overrides["kv_cache_dtype"] = "fp4_e4m3_block16"
        logger.info("Use fp4_e4m3_block16 KV cache by default for Qwen4 on Blackwell")
    if kv_cache_dtype == "fp4_e4m3_block16":
        if not fp4_kv_supported:
            raise ValueError(
                "--kv-cache-dtype fp4_e4m3_block16 requires a Blackwell GPU"
            )
        if fp4_kv_unsupported_features:
            raise ValueError(
                "--kv-cache-dtype fp4_e4m3_block16 does not support prefill context "
                "parallelism, --enable-nvidia-megakernel, PD disaggregation or host "
                "KV tiers yet"
            )
    if (
        not is_dflash
        and "fp4_e4m3_block16" in (kv_cache_dtype, draft_kv_cache_dtype)
        and draft_kv_cache_dtype not in (None, kv_cache_dtype)
    ):
        raise ValueError(
            "--kv-cache-dtype fp4_e4m3_block16 needs the same "
            "--speculative-draft-kv-cache-dtype, since the shared layers pick K/V "
            "rounding from it"
        )
    if profile is not None:
        # Compressed slot = full_slot // ratio; all backends need page-aligned pages.
        # mamba_radix_cache_strategy resolves later, so do not gate on it.
        overrides["page_size"] = 64
        logger.info(
            "Setting page size to 64 for compressed QSA "
            "(full//ratio compressed addressing)."
        )
    if (
        cfg.qsa_indexer_dtype in ("auto", None)
        and profile is not None
        and platform.is_cuda
        and (platform.is_sm90 or platform.is_sm100)
        and (
            kv_cache_dtype == "fp4_e4m3_block16"
            or cfg.kv_cache_dtype in ("auto", None)
        )
    ):
        overrides["qsa_indexer_dtype"] = "fp8_e4m3"
        logger.info(
            "Use fp8_e4m3 qsa_indexer_dtype by default for Qwen4-Exp on SM90/SM100"
        )
    if _is_small_qwen4_on_large_gpu(text_config, platform):
        # Avoid speculative_hook's max_running_requests=48 fallback and reserve a balanced
        # Mamba fraction instead of the 0.9 fallback (47.4% of free VRAM).
        if getattr(cfg, "max_running_requests", None) is None:
            overrides["max_running_requests"] = 256
        if (
            getattr(cfg, "max_mamba_cache_size", None) is None
            and getattr(cfg, "mamba_full_memory_ratio", None) is None
        ):
            overrides["mamba_full_memory_ratio"] = 0.4
        if (
            getattr(cfg, "mamba_radix_cache_strategy", None) in (None, "auto")
            and getattr(cfg, "disaggregation_mode", "null") == "null"
            and not getattr(cfg, "disable_overlap_schedule", False)
            and getattr(cfg, "pp_size", 1) == 1
        ):
            overrides["mamba_radix_cache_strategy"] = "extra_buffer_lazy"
    return overrides
