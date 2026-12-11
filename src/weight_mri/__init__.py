"""Weight MRI: zero-data weight scanner, remote HF auditor, static model autopsier, blind surgical healer, and 64-bit signer.

Core modules (``autopsy``, ``heal``, ``watermark``, ``remote``) load eagerly with zero optional dependencies.
Optional Theta MRI and evaluation modules (``scanner``, ``detector``, ``pasteurize``, ``threats``)
are lazily imported via PEP 562 ``__getattr__`` so lightweight installs (without ``wsl-theta`` or
``torchvision``) stay fast and dependency-free.
"""
from __future__ import annotations

import importlib
from typing import Any

from .autopsy import (
    LM_HEAD_AUDIT_PROBES,
    SEMANTIC_TOKEN_CLUSTERS,
    AutopsyReport,
    DepthProbeRecord,
    HeadBottleneckResult,
    LmHeadAudit,
    LogitLensResult,
    SurgerySignature,
    analyze_head_bottleneck,
    autopsy_hf,
    decode_subspace_semantics,
    load_vocab_lookup,
    resolve_probe_token,
)
from .heal import (
    HealReport,
    LayerHealRecord,
    analyze_tensor_spike,
    heal_checkpoint,
    heal_hf,
    heal_orth_tensor,
    heal_theta_svd_tensor,
    select_heal_candidate_keys,
)
from .remote import (
    GGML_TYPE_NAMES,
    SUPPORTED_GGUF_TYPES,
    LocalSafetensorsStore,
    RemoteSafetensorsIndex,
    block_uniqueness_stats,
    compare_tensors_forensics,
    decode_gguf_q4_0,
    decode_gguf_q4_k,
    decode_gguf_q5_k,
    decode_gguf_q6_k,
    decode_gguf_q8_0,
    dequantize_mlx_affine,
    dequantize_mlx_state_dict,
    fetch_gguf_tensor_remote,
    gguf_to_hf_key,
    infer_num_layers,
    is_mlx_quantized_keys,
    open_hf_safetensors,
    open_local_safetensors,
    parse_gguf_header_bytes,
    parse_gguf_local,
    parse_gguf_remote,
    pick_default_gguf_file,
    read_gguf_tensor_local,
    select_default_gguf_scan_keys,
    select_default_scan_keys,
    stream_hf_embed_row,
    stream_hf_tensors,
)
from .watermark import (
    SignReport,
    VerifyReport,
    canonicalize_o_proj_key,
    derive_owner_bits,
    derive_tensor_seed,
    select_default_sign_layers,
    sign_checkpoint,
    sign_tensor,
    verify_hf,
    verify_local,
    verify_tensors,
)

_LAZY_EXPORTS: dict[str, str] = {
    # detector
    "HealthyAtlas": ".detector",
    "HealthyLayerStats": ".detector",
    "WholeFileVerdict": ".detector",
    "evaluate_binary_alarm": ".detector",
    "extract_layer_features": ".detector",
    "score_reference_free": ".detector",
    # pasteurize
    "PasteurizeResult": ".pasteurize",
    "full_pasteurize": ".pasteurize",
    "latent_inpaint_state_dict": ".pasteurize",
    "latent_purify_pasteurize": ".pasteurize",
    "raw_gaussian_noise_baseline": ".pasteurize",
    "surgical_pasteurize": ".pasteurize",
    # scanner (requires optional `wsl-theta` at runtime)
    "LayerSummary": ".scanner",
    "MRIScanReport": ".scanner",
    "TokenScanRecord": ".scanner",
    "WeightMRIScanner": ".scanner",
    "require_theta": ".scanner",
    # threats (requires optional `torchvision`)
    "ThreatArtifact": ".threats",
    "apply_trigger": ".threats",
    "evaluate_model": ".threats",
    "get_cifar10_datasets": ".threats",
    "inject_badnets_backdoor": ".threats",
    "inject_grafted_trojan": ".threats",
    "inject_stego_distribution_matched": ".threats",
    "inject_stego_mantissa": ".threats",
    "make_cifar10_resnet18": ".threats",
    "recalibrate_bn": ".threats",
    "verify_stego_dist_matched": ".threats",
    "verify_stego_mantissa": ".threats",
}


def __getattr__(name: str) -> Any:
    mod_rel = _LAZY_EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_rel, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(__all__))


__all__ = [
    "AutopsyReport",
    "DepthProbeRecord",
    "GGML_TYPE_NAMES",
    "HeadBottleneckResult",
    "HealReport",
    "HealthyAtlas",
    "HealthyLayerStats",
    "LM_HEAD_AUDIT_PROBES",
    "LayerHealRecord",
    "LayerSummary",
    "LmHeadAudit",
    "LocalSafetensorsStore",
    "LogitLensResult",
    "MRIScanReport",
    "PasteurizeResult",
    "RemoteSafetensorsIndex",
    "SEMANTIC_TOKEN_CLUSTERS",
    "SUPPORTED_GGUF_TYPES",
    "SignReport",
    "SurgerySignature",
    "ThreatArtifact",
    "TokenScanRecord",
    "VerifyReport",
    "WeightMRIScanner",
    "WholeFileVerdict",
    "analyze_head_bottleneck",
    "analyze_tensor_spike",
    "apply_trigger",
    "autopsy_hf",
    "block_uniqueness_stats",
    "canonicalize_o_proj_key",
    "compare_tensors_forensics",
    "decode_gguf_q4_0",
    "decode_gguf_q4_k",
    "decode_gguf_q5_k",
    "decode_gguf_q6_k",
    "decode_gguf_q8_0",
    "decode_subspace_semantics",
    "dequantize_mlx_affine",
    "dequantize_mlx_state_dict",
    "derive_owner_bits",
    "derive_tensor_seed",
    "evaluate_binary_alarm",
    "evaluate_model",
    "extract_layer_features",
    "fetch_gguf_tensor_remote",
    "full_pasteurize",
    "get_cifar10_datasets",
    "gguf_to_hf_key",
    "heal_checkpoint",
    "heal_hf",
    "heal_orth_tensor",
    "heal_theta_svd_tensor",
    "infer_num_layers",
    "inject_badnets_backdoor",
    "inject_grafted_trojan",
    "inject_stego_distribution_matched",
    "inject_stego_mantissa",
    "is_mlx_quantized_keys",
    "latent_inpaint_state_dict",
    "latent_purify_pasteurize",
    "load_vocab_lookup",
    "make_cifar10_resnet18",
    "open_hf_safetensors",
    "open_local_safetensors",
    "parse_gguf_header_bytes",
    "parse_gguf_local",
    "parse_gguf_remote",
    "pick_default_gguf_file",
    "raw_gaussian_noise_baseline",
    "read_gguf_tensor_local",
    "recalibrate_bn",
    "require_theta",
    "resolve_probe_token",
    "score_reference_free",
    "select_default_gguf_scan_keys",
    "select_default_scan_keys",
    "select_default_sign_layers",
    "select_heal_candidate_keys",
    "sign_checkpoint",
    "sign_tensor",
    "stream_hf_embed_row",
    "stream_hf_tensors",
    "surgical_pasteurize",
    "verify_hf",
    "verify_local",
    "verify_stego_dist_matched",
    "verify_stego_mantissa",
    "verify_tensors",
]
