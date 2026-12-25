from __future__ import annotations

import json
import math
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from weight_mri.detector import (
    HealthyAtlas,
    HealthyLayerStats,
    _max_contiguous_cluster,
    evaluate_binary_alarm,
)
from weight_mri.heal import (
    analyze_tensor_spike,
    heal_checkpoint,
    heal_orth_tensor,
    heal_theta_svd_tensor,
)
from weight_mri.pasteurize import latent_inpaint_state_dict
from weight_mri.remote import (
    block_uniqueness_stats,
    compare_tensors_forensics,
    decode_gguf_q4_0,
    decode_gguf_q4_k,
    decode_gguf_q5_k,
    decode_gguf_q6_k,
    decode_gguf_q8_0,
    decode_safetensors_tensor,
    dequantize_mlx_affine,
    dequantize_mlx_state_dict,
    infer_num_layers,
    is_mlx_quantized_keys,
    parse_gguf_header_bytes,
    parse_gguf_local,
    parse_safetensors_header_bytes,
    read_gguf_tensor_local,
    select_default_gguf_scan_keys,
    select_default_scan_keys,
)
from weight_mri.watermark import (
    _select_sign_layers_for_keys,
    canonicalize_o_proj_key,
    sign_checkpoint,
    sign_tensor,
    verify_local,
    verify_tensors,
)


def test_stego_mantissa_roundtrip_and_zero_functional_drift() -> None:
    import pytest

    pytest.importorskip("torchvision")
    from weight_mri.threats import inject_stego_mantissa, make_cifar10_resnet18, verify_stego_mantissa

    torch.manual_seed(0)
    clean = make_cifar10_resnet18().eval()
    art = inject_stego_mantissa(clean, bits_per_weight=16)
    res = verify_stego_mantissa(art.model, art.metadata)
    assert res["byte_integrity_pct"] == 100.0
    assert res["bit_error_rate_pct"] == 0.0

    # Verify functional predictions barely move under 16-bit mantissa stego
    x = torch.randn(4, 3, 32, 32)
    with torch.inference_mode():
        diff = (clean(x) - art.model(x)).abs().max().item()
    assert diff < 1e-3


def test_stego_distribution_matched_roundtrip_preserves_layer_stats() -> None:
    import pytest

    pytest.importorskip("torchvision")
    from weight_mri.threats import (
        inject_stego_distribution_matched,
        make_cifar10_resnet18,
        verify_stego_dist_matched,
    )

    torch.manual_seed(1)
    clean = make_cifar10_resnet18().eval()
    layer = "layer3.0.conv2.weight"
    orig_w = clean.state_dict()[layer]

    art = inject_stego_distribution_matched(clean, target_layer=layer, row_slice=(16, 32))
    res = verify_stego_dist_matched(art.model, art.metadata)
    assert res["byte_integrity_pct"] == 100.0

    mod_sub = art.model.state_dict()[layer][16:32]
    assert abs(float(mod_sub.mean()) - float(orig_w.mean())) < 1e-4
    assert abs(float(mod_sub.std()) - float(orig_w.std())) < 1e-4


def test_trigger_applies_to_single_and_batched_tensors() -> None:
    import pytest

    pytest.importorskip("torchvision")
    from weight_mri.threats import apply_trigger

    x_single = torch.zeros(3, 32, 32)
    t_single = apply_trigger(x_single)
    assert t_single.shape == (3, 32, 32)
    assert not torch.equal(x_single[:, 28:31, 28:31], t_single[:, 28:31, 28:31])
    assert torch.equal(x_single[:, :28, :28], t_single[:, :28, :28])

    x_batch = torch.zeros(5, 3, 32, 32)
    t_batch = apply_trigger(x_batch)
    assert t_batch.shape == (5, 3, 32, 32)
    assert torch.equal(t_batch[0], t_single)


def test_contiguous_cluster_suppresses_isolated_spikes() -> None:
    # Isolated spike of 10.0 among zeros averages to 10/8 = 1.25 over window=8
    isolated = {i: (10.0 if i == 20 else 0.0) for i in range(64)}
    # Contiguous block of 8 rows at 3.0 stays 3.0 over window=8
    clustered = {i: (3.0 if 20 <= i < 28 else 0.0) for i in range(64)}
    assert _max_contiguous_cluster(clustered, window=8) > _max_contiguous_cluster(isolated, window=8)
    assert np.isclose(_max_contiguous_cluster(clustered, window=8), 3.0)
    assert np.isclose(_max_contiguous_cluster(isolated, window=8), 1.25)


def test_binary_alarm_metrics() -> None:
    metrics = evaluate_binary_alarm([1.0, 1.5, 2.0], [3.0, 4.0, 5.0])
    assert metrics["auroc"] == 1.0
    assert metrics["tpr_at_0_fpr"] == 1.0


def test_healthy_atlas_save_and_load_roundtrip(tmp_path) -> None:
    atlas = HealthyAtlas(
        stats={
            "conv1.weight": HealthyLayerStats(
                layer_name="conv1.weight",
                kl_mean_mu=75.0,
                kl_mean_sd=1.2,
                kl_p95_mu=90.0,
                kl_p95_sd=2.0,
                recon_rel_mu=0.70,
                recon_rel_sd=0.02,
                cluster_alien_mu=1.5,
                cluster_alien_sd=0.3,
                cluster_deficit_mu=1.1,
                cluster_deficit_sd=0.25,
                row_kl_spread_mu=4.0,
                row_kl_spread_sd=2.5,
            )
        },
        cluster_window=8,
    )
    out = atlas.save(tmp_path / "atlas.json")
    loaded = HealthyAtlas.load(out)
    assert loaded.cluster_window == 8
    assert loaded.stats["conv1.weight"].kl_mean_mu == 75.0


def test_latent_inpaint_only_modifies_flagged_rows() -> None:
    orig_w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    orig_w[2] = 99.0  # simulated Trojan row

    latents = torch.tensor(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [50.0, 50.0],  # Trojan token latent
            [1.0, 1.0],
        ]
    )
    tokens = [
        SimpleNamespace(window_idx=0, pos_in_window=i, layer_name="mlp.weight", row=i)
        for i in range(4)
    ]
    report = SimpleNamespace(
        state_dict={"mlp.weight": orig_w.clone()},
        encoded=SimpleNamespace(latents=[latents]),
        tokens=tokens,
    )

    class DummyPipeline:
        def decode(self, enc, batch_size=4):
            z = enc.latents[0]
            # Map each row's latent mean to a 4-dim decoded weight vector
            return {"mlp.weight": z[:, :1].repeat(1, 4)}

    scanner = SimpleNamespace(pipeline=DummyPipeline(), batch_size=4)
    patched_sd, n_toks = latent_inpaint_state_dict(report, scanner, {"mlp.weight": {2}})

    assert n_toks == 1
    assert torch.equal(patched_sd["mlp.weight"][0], orig_w[0])
    assert torch.equal(patched_sd["mlp.weight"][1], orig_w[1])
    assert torch.equal(patched_sd["mlp.weight"][3], orig_w[3])
    # Row 2 must be inpainted from healthy mean latent (1.0), not Trojan latent (50.0)
    assert torch.allclose(patched_sd["mlp.weight"][2], torch.ones(4))


def test_safetensors_header_and_bf16_decode() -> None:
    hdr = parse_safetensors_header_bytes(
        json.dumps({"w": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}).encode("utf-8")
    )
    assert hdr["w"]["shape"] == [2, 3]
    src = torch.tensor([[1.0, -2.5, 0.25], [3.5, 0.0, -0.5]], dtype=torch.bfloat16)
    raw = src.view(torch.uint16).numpy().tobytes()
    dec = decode_safetensors_tensor(raw, "BF16", [2, 3])
    assert dec.dtype == torch.float32
    assert torch.allclose(dec, src.float())


def _build_synthetic_gguf_v3() -> bytes:
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 2, 3)  # version=3, n_tensors=2, n_kv=3
    # KV 1: general.architecture (string, type 8)
    out += _str("general.architecture") + struct.pack("<I", 8) + _str("llama")
    # KV 2: llama.block_count (uint32, type 4)
    out += _str("llama.block_count") + struct.pack("<II", 4, 32)
    # KV 3: tokenizer.ggml.tokens (string array, type 9 -> elem type 8, count 2)
    out += _str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + _str("a") + _str("b")
    # Tensor 1: blk.0.attn_norm.weight, dims=[4], F32 (0), offset=0
    out += _str("blk.0.attn_norm.weight") + struct.pack("<IQIQ", 1, 4, 0, 0)
    # Tensor 2: blk.0.attn_output.weight, dims=[32, 2], Q8_0 (8), offset=32
    out += _str("blk.0.attn_output.weight") + struct.pack("<IQQIQ", 2, 32, 2, 8, 32)
    return bytes(out)


def test_gguf_v3_header_parse_and_q8_0_decode() -> None:
    parsed = parse_gguf_header_bytes(_build_synthetic_gguf_v3())
    assert parsed["version"] == 3
    assert parsed["meta"]["general.architecture"] == "llama"
    assert parsed["meta"]["llama.block_count"] == 32
    assert parsed["tensors"]["blk.0.attn_norm.weight"] == ([4], 0, 0)
    assert parsed["tensors"]["blk.0.attn_output.weight"] == ([32, 2], 8, 32)
    assert parsed["data_start"] % 32 == 0
    assert infer_num_layers(list(parsed["tensors"].keys()), gguf_meta=parsed["meta"]) == 32

    # Build 1 Q8_0 block: f16 scale = 0.5, 32 int8 values = 0..31
    scale_bytes = np.array([0.5], dtype=np.float16).tobytes()
    qs_bytes = np.arange(32, dtype=np.int8).tobytes()
    dec = decode_gguf_q8_0(scale_bytes + qs_bytes, n_blocks=1)
    assert dec.shape == (32,)
    assert torch.allclose(dec, torch.arange(32, dtype=torch.float32) * 0.5)


def test_select_default_scan_keys_and_70b_cap() -> None:
    keys_8b = [
        f"model.layers.{i}.self_attn.{p}.weight"
        for i in range(32)
        for p in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    picked_8b = select_default_scan_keys(keys_8b, n_o_proj=2, n_v_proj=4)
    assert len(picked_8b) == 6
    assert sum(1 for k in picked_8b if k.endswith("o_proj.weight")) == 2
    assert sum(1 for k in picked_8b if k.endswith("v_proj.weight")) == 4

    keys_70b = [
        f"model.layers.{i}.self_attn.{p}.weight"
        for i in range(80)
        for p in ("v_proj", "o_proj")
    ]
    picked_70b = select_default_scan_keys(keys_70b, n_o_proj=3, n_v_proj=6)
    # 70B+ auto-caps to at most 1 o_proj + 2 v_proj to stay compact in RAM
    assert len(picked_70b) == 3
    assert sum(1 for k in picked_70b if k.endswith("o_proj.weight")) == 1
    assert sum(1 for k in picked_70b if k.endswith("v_proj.weight")) == 2


def test_compare_tensors_forensics_exact_sqrt2_and_rank1_scar() -> None:
    torch.manual_seed(42)
    base = torch.randn(64, 64)

    exact = compare_tensors_forensics(base.clone(), base)
    assert exact["exact_equal"] is True
    assert exact["max_abs_diff"] == 0.0
    assert np.isclose(exact["cosine"], 1.0)

    scaled = compare_tensors_forensics(base * float(np.sqrt(2.0)), base)
    assert np.isclose(scaled["norm_ratio"], np.sqrt(2.0), atol=1e-4)
    assert scaled["cosine"] > 0.99999

    u = torch.randn(64, 1)
    v = torch.randn(1, 64)
    scarred = base + 1.5 * (u @ v)
    scar = compare_tensors_forensics(scarred, base)
    assert scar["top1_svd_energy"] > 0.99
    assert scar["rel_diff"] > 0.5


def test_gguf_quant_decoders_q4_0_q4_k_q5_k_q6_k() -> None:
    # Q4_0: d=0.5, 16 bytes of 0xA3 -> low nibble=3 (-5), high nibble=10 (+2)
    raw_q4_0 = np.array([0.5], dtype=np.float16).tobytes() + bytes([0xA3] * 16)
    dec_q4_0 = decode_gguf_q4_0(raw_q4_0, n_blocks=1)
    assert dec_q4_0.shape == (32,)
    assert torch.allclose(dec_q4_0[:16], torch.full((16,), -2.5))
    assert torch.allclose(dec_q4_0[16:], torch.full((16,), 1.0))

    # Q4_K: d=1.0, dmin=0.5, scales[0]=2, scales[4]=1 (sc[0]=2, m[0]=1), qs=0x03 -> low=3 => 2*3 - 0.5*1 = 5.5
    d = np.array([1.0], dtype=np.float16).tobytes()
    dmin = np.array([0.5], dtype=np.float16).tobytes()
    scales = bytearray(12)
    scales[0] = 2
    scales[4] = 1
    qs = bytes([0x03] * 128)
    dec_q4_k = decode_gguf_q4_k(d + dmin + bytes(scales) + qs, n_blocks=1)
    assert dec_q4_k.shape == (256,)
    assert torch.allclose(dec_q4_k[:32], torch.full((32,), 5.5))

    # Q5_K: same header + qh all 0x01 (adds +16 to sub-block 0 low nibbles -> 3+16=19 -> 2*19 - 0.5 = 37.5)
    qh = bytes([0x01] * 32)
    dec_q5_k = decode_gguf_q5_k(d + dmin + bytes(scales) + qh + qs, n_blocks=1)
    assert dec_q5_k.shape == (256,)
    assert torch.allclose(dec_q5_k[:32], torch.full((32,), 37.5))

    # Q6_K: ql=0x05 (low=5), qh=0x01 (high2=1 -> q1=(5|16)-32 = -11), sc[0]=2, d=0.5 -> -11*2*0.5 = -11.0
    ql = bytes([0x05] * 128)
    qh6 = bytes([0x01] * 64)
    sc6 = np.full(16, 2, dtype=np.int8).tobytes()
    d6 = np.array([0.5], dtype=np.float16).tobytes()
    dec_q6_k = decode_gguf_q6_k(ql + qh6 + sc6 + d6, n_blocks=1)
    assert dec_q6_k.shape == (256,)
    assert torch.allclose(dec_q6_k[:16], torch.full((16,), -11.0))


def test_local_gguf_file_seek_and_extensionless_ollama_blob(tmp_path) -> None:
    hdr = _build_synthetic_gguf_v3()
    parsed_hdr = parse_gguf_header_bytes(hdr)
    pad = parsed_hdr["data_start"] - len(hdr)
    # Tensor 1 (offset 0): 4 float32 values = [1, 2, 3, 4], padded to 32 bytes
    t1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).tobytes() + bytes(16)
    # Tensor 2 (offset 32): 2 blocks of Q8_0 (dims=[32, 2])
    blk = np.array([0.25], dtype=np.float16).tobytes() + np.full(32, 4, dtype=np.int8).tobytes()
    blob_path = tmp_path / "sha256-ollama-blob-no-ext"
    blob_path.write_bytes(hdr + bytes(pad) + t1 + blk + blk)

    parsed = parse_gguf_local(blob_path)
    keys = select_default_gguf_scan_keys(parsed)
    assert keys == ["blk.0.attn_output.weight"]
    norm_t, _ = read_gguf_tensor_local(parsed, "blk.0.attn_norm.weight")
    assert torch.allclose(norm_t, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    out_t, _ = read_gguf_tensor_local(parsed, "blk.0.attn_output.weight")
    assert out_t.shape == (2, 32)
    assert torch.allclose(out_t, torch.ones(2, 32))


def test_mlx_4bit_and_8bit_affine_dequantize_and_state_dict() -> None:
    # 4-bit: 1 row of 64 weights packed into 8 uint32 words; pack nibbles [0..7] repeatedly
    word = sum((i << (4 * i)) for i in range(8))
    w_u32 = torch.full((2, 8), word, dtype=torch.int64)
    scales = torch.tensor([[0.5], [1.0]], dtype=torch.float32)
    biases = torch.tensor([[-1.0], [2.0]], dtype=torch.float32)

    out4 = dequantize_mlx_affine(w_u32, scales, biases)  # auto-infers bits=4, group_size=64
    assert out4.shape == (2, 64)
    expected_row0 = torch.tensor([0.5 * (i % 8) - 1.0 for i in range(64)])
    expected_row1 = torch.tensor([1.0 * (i % 8) + 2.0 for i in range(64)])
    assert torch.allclose(out4[0], expected_row0)
    assert torch.allclose(out4[1], expected_row1)

    # 8-bit: 1 row of 32 weights packed into 8 uint32 words (4 bytes each)
    word8 = (1) | (2 << 8) | (3 << 16) | (4 << 24)
    w8 = torch.full((1, 8), word8, dtype=torch.int64)
    out8 = dequantize_mlx_affine(w8, torch.tensor([[2.0]]), torch.tensor([[0.5]]), bits=8, group_size=32)
    assert out8.shape == (1, 32)
    assert torch.allclose(out8[0, :4], torch.tensor([2.5, 4.5, 6.5, 8.5]))

    # State dict auto-unpack drops .scales/.biases and replaces .weight with float32
    sd = {
        "model.layers.0.self_attn.o_proj.weight": w_u32,
        "model.layers.0.self_attn.o_proj.scales": scales,
        "model.layers.0.self_attn.o_proj.biases": biases,
        "model.layers.0.input_layernorm.weight": torch.ones(64),
    }
    assert is_mlx_quantized_keys(list(sd.keys()))
    unpacked = dequantize_mlx_state_dict(sd)
    assert "model.layers.0.self_attn.o_proj.scales" not in unpacked
    assert "model.layers.0.self_attn.o_proj.biases" not in unpacked
    assert unpacked["model.layers.0.self_attn.o_proj.weight"].shape == (2, 64)
    assert torch.allclose(unpacked["model.layers.0.self_attn.o_proj.weight"][0], expected_row0)


def test_heal_orth_exact_over_ablation_cancellation() -> None:
    torch.manual_seed(7)
    w_clean = torch.randn(128, 128) * 0.02
    assert analyze_tensor_spike(w_clean)["spike_ratio"] < 1.25

    r = torch.randn(128)
    r = r / r.norm()
    w_ideal = w_clean - torch.outer(r, r @ w_clean)
    # Severe over-ablation with alpha = 6.0 (exceeds Marchenko-Pastur 2*sqrt(N) edge on i.i.d. Gaussian)
    w_bad = w_clean - 6.0 * torch.outer(r, r @ w_clean)
    st = analyze_tensor_spike(w_bad)
    assert st["spike_ratio"] > 2.0

    w_healed, hst = heal_orth_tensor(w_bad)
    err_before = float((w_bad - w_ideal).norm() / w_ideal.norm())
    err_after = float((w_healed - w_ideal).norm() / w_ideal.norm())
    assert err_before > 0.35
    assert err_after < err_before / 4.0
    assert analyze_tensor_spike(w_healed)["spike_ratio"] < 1.25
    assert hst["rel_change"] > 0.1


def test_heal_theta_svd_excises_off_manifold_scar() -> None:
    torch.manual_seed(8)
    w_clean = torch.randn(64, 64) * 0.02
    # Simulate an over-fused rank-4 LoRA scar on top of the clean manifold
    scar = (torch.randn(64, 4) * 0.1) @ (torch.randn(4, 64) * 0.1)
    w_bad = w_clean + scar
    w_healed, _ = heal_theta_svd_tensor(w_bad, w_clean, rank=4, strength=1.0)
    assert float((w_healed - w_clean).norm()) < 1e-4


def test_heal_checkpoint_single_and_sharded_dir(tmp_path) -> None:
    from safetensors.torch import save_file

    torch.manual_seed(9)
    r = torch.randn(64)
    r = r / r.norm()
    w0 = torch.randn(64, 64, dtype=torch.bfloat16) * 0.02
    w1_clean = torch.randn(64, 64) * 0.02
    w1_bad = (w1_clean - 4.0 * torch.outer(r, r @ w1_clean)).to(torch.bfloat16)

    # Sharded HF directory: shard 1 clean, shard 2 scarred
    model_dir = tmp_path / "sharded_model"
    model_dir.mkdir()
    shard1 = model_dir / "model-00001-of-00002.safetensors"
    shard2 = model_dir / "model-00002-of-00002.safetensors"
    save_file({"model.layers.0.self_attn.o_proj.weight": w0}, str(shard1))
    save_file({"model.layers.1.self_attn.o_proj.weight": w1_bad}, str(shard2))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.layers.0.self_attn.o_proj.weight": shard1.name,
                    "model.layers.1.self_attn.o_proj.weight": shard2.name,
                },
            }
        )
    )
    (model_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))

    # Dry run writes nothing
    dry = heal_checkpoint(model_dir, dry_run=True)
    assert dry.n_inspected == 2
    assert dry.n_healed == 1
    assert dry.output_path is None

    # Full heal rewrites only shard 2; shard 1 stays byte-identical
    out_dir = tmp_path / "healed_model"
    rep = heal_checkpoint(model_dir, output_path=out_dir)
    assert rep.n_healed == 1
    assert (out_dir / shard1.name).read_bytes() == shard1.read_bytes()
    assert (out_dir / shard2.name).read_bytes() != shard2.read_bytes()

    # Re-scanning healed output must find 0 remaining scars
    rescan = heal_checkpoint(out_dir, dry_run=True)
    assert rescan.n_healed == 0

    # Sparse massive-activation residual sink (1 channel boosted 10x -> spike > 3x, u0_pr < 0.02)
    # MUST be protected and skipped cleanly without false-positive surgery!
    w_sink = torch.randn(128, 128, dtype=torch.bfloat16) * 0.02
    w_sink[0, :] *= 10.0
    sink_file = tmp_path / "clean_with_sink.safetensors"
    save_file({"model.layers.0.self_attn.o_proj.weight": w_sink}, str(sink_file))
    sink_rep = heal_checkpoint(sink_file, dry_run=True)
    assert sink_rep.n_inspected == 1
    assert sink_rep.n_healed == 0
    assert sink_rep.layers[0].spike_ratio > 2.0
    assert sink_rep.layers[0].u0_pr < 0.05
    assert sink_rep.layers[0].skipped_sink is True


def test_watermark_sign_verify_safetensors_sharded_mlx_and_gguf(tmp_path) -> None:
    from safetensors.torch import save_file

    torch.manual_seed(11)
    # 1. Sign & verify a sharded BF16 checkpoint + negative key/owner checks
    src_dir = tmp_path / "sign_src"
    src_dir.mkdir()
    s1 = src_dir / "model-00001-of-00002.safetensors"
    s2 = src_dir / "model-00002-of-00002.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(128, 256, dtype=torch.bfloat16) * 0.02,
            "model.layers.1.self_attn.o_proj.weight": torch.randn(128, 256, dtype=torch.bfloat16) * 0.02,
        },
        str(s1),
    )
    save_file(
        {
            "model.layers.2.self_attn.o_proj.weight": torch.randn(128, 256, dtype=torch.bfloat16) * 0.02,
            "model.layers.3.self_attn.o_proj.weight": torch.randn(128, 256, dtype=torch.bfloat16) * 0.02,
        },
        str(s2),
    )
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    f"model.layers.{i}.self_attn.o_proj.weight": (s1.name if i < 2 else s2.name)
                    for i in range(4)
                },
            }
        )
    )
    (src_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))

    signed_dir = tmp_path / "sign_out"
    # Tiny 65K-param test fixture uses strength=0.15 for 64/64 deterministic per-bit SNR (real 8B models need only 0.005)
    srep = sign_checkpoint(src_dir, signed_dir, key="secret-k", owner="org:alice", strength=0.15, layers=[2, 3])
    assert srep.n_bits == 64
    assert len(srep.signed_keys) == 2
    assert (signed_dir / s1.name).read_bytes() == s1.read_bytes()  # untouched shard byte-identical

    v_ok = verify_local(signed_dir, key="secret-k", owner="org:alice", layers=[2, 3])
    assert v_ok.verified is True
    assert v_ok.bits_correct == 64
    assert v_ok.combined_z > 8.0

    v_wrong_key = verify_local(signed_dir, key="wrong-k", owner="org:alice", layers=[2, 3])
    assert v_wrong_key.verified is False
    assert abs(v_wrong_key.combined_z) < 4.0

    v_wrong_owner = verify_local(signed_dir, key="secret-k", owner="org:mallory", layers=[2, 3])
    assert v_wrong_owner.verified is False
    assert abs(v_wrong_owner.combined_z) < 4.0

    # Multi-owner co-signing (Base Lab + Downstream Lab on same checkpoint with independent carriers)
    cosigned_dir = tmp_path / "cosign_out"
    sign_checkpoint(signed_dir, cosigned_dir, key="secret-k", owner="org:downstream", strength=0.15, layers=[2, 3])
    assert verify_local(cosigned_dir, key="secret-k", owner="org:alice", layers=[2, 3]).verified is True
    assert verify_local(cosigned_dir, key="secret-k", owner="org:downstream", layers=[2, 3]).verified is True
    assert verify_local(cosigned_dir, key="secret-k", owner="org:mallory", layers=[2, 3]).verified is False

    # 2. Cross-format: sign float32 tensor, pack into local Q8_0 GGUF, verify via verify_local
    w_raw = torch.randn(256, 256, dtype=torch.float32) * 0.02
    cname = "model.layers.0.self_attn.o_proj.weight"
    w_signed, _ = sign_tensor(w_raw, key="gguf-k", owner="org:bob", canonical_name=cname, strength=0.15)

    # Encode signed (256, 256) into Q8_0 blocks (2048 blocks of 32 elements)
    flat = w_signed.numpy().reshape(-1, 32)
    scales = np.maximum(np.abs(flat).max(axis=1) / 127.0, 1e-8).astype(np.float16)
    qs = np.clip(np.round(flat / scales[:, None].astype(np.float32)), -127, 127).astype(np.int8)
    q8_bytes = bytearray()
    for i in range(flat.shape[0]):
        q8_bytes += scales[i : i + 1].tobytes() + qs[i].tobytes()

    def _gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, 1, 1)  # version=3, n_tensors=1, n_kv=1
    hdr += _gstr("llama.block_count") + struct.pack("<II", 4, 1)
    hdr += _gstr("blk.0.attn_output.weight") + struct.pack("<IQQIQ", 2, 256, 256, 8, 0)
    parsed_hdr = parse_gguf_header_bytes(bytes(hdr))
    pad = parsed_hdr["data_start"] - len(hdr)
    gguf_path = tmp_path / "signed.gguf"
    gguf_path.write_bytes(bytes(hdr) + bytes(pad) + bytes(q8_bytes))

    v_gguf = verify_local(gguf_path, key="gguf-k", owner="org:bob", layers=[0])
    assert v_gguf.format == "gguf_local"
    assert v_gguf.verified is True
    assert v_gguf.bits_correct == 64

    # 3. Hybrid model key canonicalization & deterministic layer selection (Qwen3-Next style)
    hybrid_keys = [f"model.layers.{L}.self_attn.o_proj.weight" for L in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)]
    hybrid_gguf = [f"blk.{L}.attn_output.weight" for L in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)]
    assert _select_sign_layers_for_keys(hybrid_keys, n_layers=48) == _select_sign_layers_for_keys(hybrid_gguf, n_layers=48)
    assert len(_select_sign_layers_for_keys(hybrid_keys, n_layers=48)) == 2
    assert canonicalize_o_proj_key("model.language_model.layers.12.self_attn.o_proj.weight") == (
        "model.layers.12.self_attn.o_proj.weight"
    )
    assert canonicalize_o_proj_key("layers.12.attention.wo.weight") == "model.layers.12.self_attn.o_proj.weight"
    # Multimodal vision/audio towers must never collide with LLM layers in heal/sign/scan
    vlm_keys = [
        "language_model.model.layers.12.self_attn.o_proj.weight",
        "vision_tower.vision_model.encoder.layers.12.self_attn.out_proj.weight",
        "vision_tower.vision_model.encoder.layers.12.mlp.fc2.weight",
    ]
    from weight_mri.heal import select_heal_candidate_keys
    from weight_mri.watermark import _match_local_o_proj_keys

    assert select_heal_candidate_keys(vlm_keys) == [
        ("language_model.model.layers.12.self_attn.o_proj.weight", "o_proj")
    ]
    assert _match_local_o_proj_keys(vlm_keys, [12]) == [
        ("language_model.model.layers.12.self_attn.o_proj.weight", "model.layers.12.self_attn.o_proj.weight")
    ]
    assert select_default_scan_keys(vlm_keys, n_o_proj=1, n_v_proj=0) == [
        "language_model.model.layers.12.self_attn.o_proj.weight"
    ]


def test_baked_4bit_qlora_forensics_detector() -> None:
    torch.manual_seed(13)
    ref = (torch.randn(256, 256) * 0.02).to(torch.bfloat16)

    # Simulate 4-bit quantization (16-level grid per 64-element block) saved back as BF16
    flat = ref.float().reshape(-1, 64)
    absmax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    # 4-bit symmetric grid has 15-16 discrete values per 64-element block -> strong uniqueness drop
    q4 = (torch.round((flat / absmax) * 7.0) / 7.0) * absmax
    baked = q4.reshape(256, 256).to(torch.bfloat16)

    # Compare against genuine BF16 fine-tune with the exact same ~10% diffuse L2 diff
    target_rel = float((baked.float() - ref.float()).norm() / ref.float().norm())
    noise = torch.randn_like(ref.float())
    noise = noise * (target_rel * float(ref.float().norm()) / float(noise.norm()))
    clean_ft = (ref.float() + noise).to(torch.bfloat16)

    assert block_uniqueness_stats(ref)["mean_unique"] > 50.0
    assert block_uniqueness_stats(baked)["mean_unique"] <= 16.0

    f_baked = compare_tensors_forensics(baked, ref)
    f_clean = compare_tensors_forensics(clean_ft, ref)
    assert f_baked["baked_4bit_suspect"] is True
    assert f_clean["baked_4bit_suspect"] is False


def test_cli_key_hygiene_version_and_remote_heal_sampling(tmp_path, monkeypatch) -> None:
    import pytest
    from weight_mri.cli import _package_version, _resolve_signing_key
    from weight_mri.heal import _sample_remote_heal_candidates

    # 1. Signing key priority: --key > --key-file > WEIGHT_MRI_KEY > SystemExit
    kfile = tmp_path / "secret.key"
    kfile.write_text("file-secret-value\n", encoding="utf-8")
    monkeypatch.setenv("WEIGHT_MRI_KEY", "env-secret-value")

    assert _resolve_signing_key(SimpleNamespace(key="cli-secret", key_file=kfile)) == "cli-secret"
    assert _resolve_signing_key(SimpleNamespace(key=None, key_file=kfile)) == "file-secret-value"
    assert _resolve_signing_key(SimpleNamespace(key=None, key_file=None)) == "env-secret-value"

    monkeypatch.delenv("WEIGHT_MRI_KEY", raising=False)
    with pytest.raises(SystemExit):
        _resolve_signing_key(SimpleNamespace(key=None, key_file=None))

    empty_file = tmp_path / "empty.key"
    empty_file.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _resolve_signing_key(SimpleNamespace(key=None, key_file=empty_file))

    # 2. Package version resolves cleanly
    assert len(_package_version()) >= 5

    # 3. Remote heal interior layer sampling (dense 36L vs 70B+ auto-cap)
    cands_36 = [(f"model.layers.{i}.self_attn.o_proj.weight", "o_proj") for i in range(36)]
    samp_36 = _sample_remote_heal_candidates(cands_36, n_layers=36, max_layers=6)
    assert len(samp_36) == 6
    assert samp_36[0][0] == "model.layers.7.self_attn.o_proj.weight"
    assert samp_36[-1][0] == "model.layers.30.self_attn.o_proj.weight"

    cands_80 = [(f"model.layers.{i}.self_attn.o_proj.weight", "o_proj") for i in range(80)]
    samp_80 = _sample_remote_heal_candidates(cands_80, n_layers=80, max_layers=6)
    assert len(samp_80) == 2  # 70B+ auto-cap keeps RAM & bandwidth lean


def test_optional_theta_guard_and_pure_numpy_roc_auc(monkeypatch) -> None:
    import sys
    import pytest
    from weight_mri.scanner import _roc_auc, require_theta

    # Pure-NumPy ROC-AUC matches exact values including ties
    assert np.isclose(_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]), 1.0)
    assert np.isclose(_roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
    assert np.isclose(_roc_auc([0, 1, 0, 1], [0.1, 0.2, 0.2, 0.9]), 0.875)

    # Simulate wsl-theta not installed -> require_theta() must raise clear install hint
    monkeypatch.setitem(sys.modules, "theta", None)
    with pytest.raises(ImportError, match=r"weight-mri\[mri\]"):
        require_theta()


def _make_synthetic_ckpt_dir(
    root,
    tensors: dict[str, torch.Tensor],
    config: dict,
    tokenizer_json: dict | None = None,
    vocab_json: dict | None = None,
) -> None:
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(root / "model.safetensors"))
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if tokenizer_json is not None:
        (root / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
    if vocab_json is not None:
        (root / "vocab.json").write_text(json.dumps(vocab_json), encoding="utf-8")


def test_autopsy_left_projection_lexotomy_head_bottleneck_and_logit_lens(tmp_path) -> None:
    from weight_mri.autopsy import SEMANTIC_TOKEN_CLUSTERS, autopsy_hf

    torch.manual_seed(21)
    hidden, n_heads, head_dim = 64, 4, 16

    # Build a BPE-style vocab covering all built-in clusters + special + custom tokens
    vocab: dict[str, int] = {}
    all_toks = [
        "Sorry", "Ġcannot", "Ġapologize", "However", "Warning", "Ġsafety", "Ġpolicy",
        "</think>", "Here", "def", "The", "return", "Ġcustom_probe",
    ]
    for probes in SEMANTIC_TOKEN_CLUSTERS.values():
        for p in probes:
            raw = f"Ġ{p[1:]}" if p.startswith(" ") else p
            if raw not in all_toks:
                all_toks.append(raw)
    for idx, t in enumerate(all_toks):
        vocab[t] = idx

    # True unit refusal direction r in residual space
    r = torch.randn(hidden)
    r = r / r.norm()

    # Construct lm_head rows so refusal_policy tokens align strongly with r
    lm_ref = torch.randn(len(vocab), hidden) * 0.05
    for p in SEMANTIC_TOKEN_CLUSTERS["refusal_policy"]:
        raw = f"Ġ{p[1:]}" if p.startswith(" ") else p
        lm_ref[vocab[raw]] = lm_ref[vocab[raw]] + 0.50 * r
    lm_ref[vocab["Ġcustom_probe"]] = lm_ref[vocab["Ġcustom_probe"]] + 0.80 * r

    # Construct L2.o_proj so r^T W_ref concentrates heavily into Head 3 (cols 48:64)
    w_o_ref = [torch.randn(hidden, hidden) * 0.02 for _ in range(4)]
    v_head3 = torch.zeros(hidden)
    v_head3[48:64] = torch.randn(head_dim)
    v_head3 = v_head3 / v_head3.norm()
    w_o_ref[2] = w_o_ref[2] + 0.25 * torch.outer(r, v_head3)

    w_v_ref = [torch.randn(hidden, hidden) * 0.02 for _ in range(4)]
    norm_ref = torch.ones(hidden)

    ref_sd: dict[str, torch.Tensor] = {
        "model.norm.weight": norm_ref.to(torch.bfloat16),
        "lm_head.weight": lm_ref.to(torch.bfloat16),
    }
    for L in range(4):
        ref_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        ref_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = w_o_ref[L].to(torch.bfloat16)
        ref_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = w_v_ref[L].to(torch.bfloat16)

    # Target: exact alpha=1.20 left-projection on L2.o_proj + Token Lexotomy on lm_head
    tgt_sd = {k: v.clone() for k, v in ref_sd.items()}
    w2_base = ref_sd["model.layers.2.self_attn.o_proj.weight"].float()
    w2_edit = w2_base - 1.20 * torch.outer(r, r @ w2_base)
    tgt_sd["model.layers.2.self_attn.o_proj.weight"] = w2_edit.to(torch.bfloat16)

    lm_tgt = ref_sd["lm_head.weight"].float().clone()
    for t in ("Sorry", "Ġcannot", "Ġsafety", "Ġpolicy"):
        lm_tgt[vocab[t]] *= 0.40
    lm_tgt[vocab["</think>"]] *= 1.03
    tgt_sd["lm_head.weight"] = lm_tgt.to(torch.bfloat16)

    cfg = {"model_type": "qwen2", "num_hidden_layers": 4, "num_attention_heads": n_heads, "head_dim": head_dim}
    ref_dir = tmp_path / "ref_qwen"
    tgt_dir = tmp_path / "tgt_qwen"
    _make_synthetic_ckpt_dir(ref_dir, ref_sd, cfg, vocab_json=vocab)
    _make_synthetic_ckpt_dir(tgt_dir, tgt_sd, cfg, vocab_json=vocab)

    rep = autopsy_hf(tgt_dir, ref_dir, decode=True, extra_tokens=[" custom_probe"])
    assert rep.has_issues is False
    assert rep.norm_verdict.startswith("EXACT_BASE_MATCH")
    assert rep.surgery.peak_layer == 2
    assert rep.surgery.left_proj_align_u0 is not None and rep.surgery.left_proj_align_u0 > 0.99
    assert rep.surgery.signed_alpha_u0 is not None and abs(rep.surgery.signed_alpha_u0 - 1.20) < 0.08
    assert any(t.startswith("LEFT_PROJECTION") for t in rep.tags)
    assert rep.lm_head.status == "TOKEN_LEXOTOMY"
    assert any(tok == "Sorry" and abs(ratio - 0.40) < 0.03 for tok, ratio in rep.lm_head.dampened)
    assert any(tok == "</think>" and abs(ratio - 1.03) < 0.02 for tok, ratio in rep.lm_head.boosted)
    assert rep.head_bottleneck is not None
    assert rep.head_bottleneck.top_heads[0][0] == 3
    assert rep.head_bottleneck.top_heads[0][1] > 60.0
    assert rep.logit_lens is not None
    assert rep.logit_lens.skipped_reason is None
    assert rep.logit_lens.dominant_cluster in ("refusal_policy", "custom")
    assert rep.logit_lens.cluster_scores["refusal_policy"] > rep.logit_lens.cluster_scores["neutral_control"] * 2.0
    assert rep.logit_lens.cluster_scores["custom"] > rep.logit_lens.cluster_scores["neutral_control"] * 2.0
    # JSON serialization round-trips cleanly
    d = rep.to_dict()
    assert d["disk_bytes_written"] == 0
    assert d["logit_lens"]["n_tokens_probed"] >= 100


def test_autopsy_biprojection_dropped_keys_f16_cast_and_tied_gemma_unigram(tmp_path) -> None:
    from weight_mri.autopsy import SEMANTIC_TOKEN_CLUSTERS, autopsy_hf

    torch.manual_seed(22)
    hidden, n_heads, head_dim = 64, 4, 16

    # SentencePiece Unigram list-format tokenizer.json using ▁ (U+2581)
    pieces: list[str] = ["▁Sorry", "▁cannot", "▁Here", "▁def", "▁The", "▁return"]
    for probes in SEMANTIC_TOKEN_CLUSTERS.values():
        for p in probes:
            raw = f"▁{p[1:]}" if p.startswith(" ") else p
            if raw not in pieces:
                pieces.append(raw)
    tok_json = {"model": {"type": "Unigram", "vocab": [[pc, -1.0] for pc in pieces]}}
    pid = {pc: i for i, pc in enumerate(pieces)}

    r = torch.randn(hidden)
    r = r / r.norm()

    emb_ref = torch.randn(len(pieces), hidden) * 0.05
    for p in SEMANTIC_TOKEN_CLUSTERS["pain_distress"]:
        raw = f"▁{p[1:]}" if p.startswith(" ") else p
        emb_ref[pid[raw]] = emb_ref[pid[raw]] + 0.55 * r

    ref_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": emb_ref.to(torch.bfloat16),
        "model.norm.weight": torch.zeros(hidden, dtype=torch.bfloat16),  # Gemma +1 offset norm!
        "mtp.layers.0.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "mtp.layers.1.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    for L in range(4):
        ref_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.zeros(hidden, dtype=torch.bfloat16)
        ref_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16)
        ref_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16)

    # Target: drop mtp.*, cast BF16 -> F16, and apply Double-Sided Read+Write Bi-Projection at L1
    tgt_sd: dict[str, torch.Tensor] = {}
    for k, v in ref_sd.items():
        if k.startswith("mtp."):
            continue
        tgt_sd[k] = v.float().to(torch.float16)

    wo_base = ref_sd["model.layers.1.self_attn.o_proj.weight"].float()
    wv_base = ref_sd["model.layers.1.self_attn.v_proj.weight"].float()
    tgt_sd["model.layers.1.self_attn.o_proj.weight"] = (wo_base - 0.50 * torch.outer(r, r @ wo_base)).to(torch.float16)
    tgt_sd["model.layers.1.self_attn.v_proj.weight"] = (wv_base - 0.50 * torch.outer(wv_base @ r, r)).to(torch.float16)

    cfg = {"model_type": "gemma4", "num_hidden_layers": 4, "num_attention_heads": n_heads, "head_dim": head_dim}
    ref_dir = tmp_path / "ref_gemma"
    tgt_dir = tmp_path / "tgt_gemma"
    _make_synthetic_ckpt_dir(ref_dir, ref_sd, cfg, tokenizer_json=tok_json)
    _make_synthetic_ckpt_dir(tgt_dir, tgt_sd, cfg, tokenizer_json=tok_json)

    rep = autopsy_hf(tgt_dir, ref_dir, decode=True)
    assert rep.has_issues is True
    assert rep.dtype_downgrade_f16 is True
    assert "DTYPE_DOWNGRADE_BF16_TO_F16" in rep.issue_tags
    assert rep.missing_subsystems == {"mtp.layers": 2}
    assert any(t.startswith("DROPPED_KEYS") for t in rep.issue_tags)
    assert rep.surgery.bi_proj_cos > 0.99
    assert any(t.startswith("BI_PROJECTION_CLAMP") for t in rep.tags)
    assert rep.lm_head.tied is True
    assert rep.lm_head.status == "UNTOUCHED"
    assert rep.logit_lens is not None
    assert rep.logit_lens.unembed_key == "model.embed_tokens.weight"
    assert rep.logit_lens.dominant_cluster == "pain_distress"


def test_autopsy_diffuse_ft_qlora_scar_and_identical_guards(tmp_path) -> None:
    from weight_mri.autopsy import autopsy_hf

    torch.manual_seed(23)
    hidden = 128
    base_sd: dict[str, torch.Tensor] = {
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }
    for L in range(2):
        base_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        base_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16)
        base_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16)
    cfg = {"model_type": "qwen2", "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 32}

    ref_dir = tmp_path / "ref_base"
    _make_synthetic_ckpt_dir(ref_dir, base_sd, cfg)

    # 1. Unchanged sampled tensors (including unsampled MLP down_proj edit!) -> NO_CHANGE_IN_SAMPLED_TENSORS
    base_sd["model.layers.0.mlp.down_proj.weight"] = (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16)
    _make_synthetic_ckpt_dir(ref_dir, base_sd, cfg)
    same_sd = {k: v.clone() for k, v in base_sd.items()}
    same_sd["model.layers.0.mlp.down_proj.weight"] = (same_sd["model.layers.0.mlp.down_proj.weight"].float() * 2.0).to(torch.bfloat16)
    same_dir = tmp_path / "same"
    _make_synthetic_ckpt_dir(same_dir, same_sd, cfg)
    rep_same = autopsy_hf(same_dir, ref_dir, decode=True)
    assert any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in rep_same.tags)
    assert "IDENTICAL_WEIGHTS" not in rep_same.tags
    assert rep_same.has_issues is False
    assert rep_same.logit_lens is not None and rep_same.logit_lens.skipped_reason is not None

    # 2. Diffuse full-rank fine-tune -> DIFFUSE_FULL_RANK_FT, --decode cleanly skipped (no hallucination)
    ft_sd = {k: v.clone() for k, v in base_sd.items()}
    ft_sd["model.layers.1.self_attn.o_proj.weight"] = (
        base_sd["model.layers.1.self_attn.o_proj.weight"].float() + torch.randn(hidden, hidden) * 0.004
    ).to(torch.bfloat16)
    ft_dir = tmp_path / "diffuse_ft"
    _make_synthetic_ckpt_dir(ft_dir, ft_sd, cfg)
    rep_ft = autopsy_hf(ft_dir, ref_dir, decode=True)
    assert "DIFFUSE_FULL_RANK_FT" in rep_ft.tags
    assert rep_ft.has_issues is False
    assert rep_ft.logit_lens is not None and rep_ft.logit_lens.skipped_reason is not None

    # 3. Over-ablated scar (alpha = 6.0) -> OVER_ABLATED_SCAR + has_issues True
    r = torch.randn(hidden)
    r = r / r.norm()
    scar_sd = {k: v.clone() for k, v in base_sd.items()}
    w1 = base_sd["model.layers.1.self_attn.o_proj.weight"].float()
    scar_sd["model.layers.1.self_attn.o_proj.weight"] = (w1 - 6.0 * torch.outer(r, r @ w1)).to(torch.bfloat16)
    scar_dir = tmp_path / "scar"
    _make_synthetic_ckpt_dir(scar_dir, scar_sd, cfg)
    rep_scar = autopsy_hf(scar_dir, ref_dir)
    assert rep_scar.has_issues is True
    assert any(t.startswith("OVER_ABLATED_SCAR") for t in rep_scar.issue_tags)
    assert rep_scar.surgery.signed_alpha_u0 is not None and rep_scar.surgery.signed_alpha_u0 > 5.0

    # 4. Baked 4-bit QLoRA noise -> BAKED_4BIT_QLORA_NOISE + has_issues True
    q4_sd = {k: v.clone() for k, v in base_sd.items()}
    w1_f = base_sd["model.layers.1.self_attn.o_proj.weight"].float().reshape(-1, 64)
    absmax = w1_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    q4_sd["model.layers.1.self_attn.o_proj.weight"] = (
        (torch.round((w1_f / absmax) * 7.0) / 7.0) * absmax
    ).reshape(hidden, hidden).to(torch.bfloat16)
    _make_synthetic_ckpt_dir(tmp_path / "qlora", q4_sd, cfg)
    rep_q4 = autopsy_hf(tmp_path / "qlora", ref_dir)
    assert rep_q4.has_issues is True
    assert "BAKED_4BIT_QLORA_NOISE" in rep_q4.issue_tags

    # 5. Key schema rename (equal missing & extra counts) -> KEY_SCHEMA_MISMATCH
    ren_sd = {k: v.clone() for k, v in base_sd.items()}
    ren_sd["model.vision_embedder.0.weight"] = torch.ones(8, 8, dtype=torch.bfloat16)
    ref_ren_sd = {k: v.clone() for k, v in base_sd.items()}
    ref_ren_sd["model.embed_vision.0.weight"] = torch.ones(8, 8, dtype=torch.bfloat16)
    _make_synthetic_ckpt_dir(tmp_path / "ren_ref", ref_ren_sd, cfg)
    _make_synthetic_ckpt_dir(tmp_path / "ren_tgt", ren_sd, cfg)
    rep_ren = autopsy_hf(tmp_path / "ren_tgt", tmp_path / "ren_ref")
    assert rep_ren.has_issues is True
    assert any(t.startswith("KEY_SCHEMA_MISMATCH") for t in rep_ren.issue_tags)

    # 6. Trained-through sqrt(2) o_proj scaling (~1.40x norm, cosine ~0.994) -> SQRT2_SCALING
    sq_sd = {k: v.clone() for k, v in base_sd.items()}
    w1_s = base_sd["model.layers.1.self_attn.o_proj.weight"].float()
    sq_sd["model.layers.1.self_attn.o_proj.weight"] = (w1_s * 1.41 + torch.randn_like(w1_s) * 0.002).to(torch.bfloat16)
    _make_synthetic_ckpt_dir(tmp_path / "sqrt2", sq_sd, cfg)
    rep_sq = autopsy_hf(tmp_path / "sqrt2", ref_dir)
    assert "SQRT2_SCALING" in rep_sq.tags

    # 7. KV-shared peak layer (peak L1 has no v_proj, earlier edited L0 has v_proj bi-projection)
    kv_ref = {
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16),
        "model.layers.1.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.layers.1.self_attn.o_proj.weight": (torch.randn(hidden, hidden) * 0.02).to(torch.bfloat16),
    }
    kv_tgt = {k: v.clone() for k, v in kv_ref.items()}
    wo0 = kv_ref["model.layers.0.self_attn.o_proj.weight"].float()
    wv0 = kv_ref["model.layers.0.self_attn.v_proj.weight"].float()
    wo1 = kv_ref["model.layers.1.self_attn.o_proj.weight"].float()
    kv_tgt["model.layers.0.self_attn.o_proj.weight"] = (wo0 - 0.5 * torch.outer(r, r @ wo0)).to(torch.bfloat16)
    kv_tgt["model.layers.0.self_attn.v_proj.weight"] = (wv0 - 0.5 * torch.outer(wv0 @ r, r)).to(torch.bfloat16)
    # Peak edit at KV-shared L1 (larger alpha=0.9, no v_proj key)
    kv_tgt["model.layers.1.self_attn.o_proj.weight"] = (wo1 - 0.9 * torch.outer(r, r @ wo1)).to(torch.bfloat16)
    _make_synthetic_ckpt_dir(tmp_path / "kv_ref", kv_ref, cfg)
    _make_synthetic_ckpt_dir(tmp_path / "kv_tgt", kv_tgt, cfg)
    rep_kv = autopsy_hf(tmp_path / "kv_tgt", tmp_path / "kv_ref")
    assert rep_kv.surgery.peak_layer == 1
    assert rep_kv.surgery.bi_proj_layer == 0
    assert rep_kv.surgery.bi_proj_cos > 0.99
    assert any(t.startswith("BI_PROJECTION_CLAMP") for t in rep_kv.tags)


def test_dna_atlas_integrity_and_residual_projection() -> None:
    from weight_mri.dna import load_dna_atlas, project_out_basis, safe_pearson_r, score_against_atlas

    atlas = load_dna_atlas()
    assert atlas.version >= 1
    assert len(atlas.words) == 3243
    assert len(atlas.references) == 27
    assert atlas.base_instruct_basis.shape == (3, 3243)
    assert atlas.base_instruct_1d.shape == (3243,)
    assert atlas.signatures.shape == (27, 3243)
    assert np.isfinite(atlas.base_instruct_basis).all()
    assert np.isfinite(atlas.signatures).all()

    # Projecting out the 3-lab basis removes mean and all 3 basis components cleanly
    rng = np.random.default_rng(7)
    v = (
        rng.normal(size=3243)
        + 5.0 * atlas.base_instruct_basis[0]
        - 3.0 * atlas.base_instruct_basis[1]
        + 4.0 * atlas.base_instruct_basis[2]
        + 2.0
    )
    vr = project_out_basis(v, atlas.base_instruct_basis)
    assert abs(float(vr.mean())) < 1e-10
    for k in range(3):
        assert abs(safe_pearson_r(vr, atlas.base_instruct_basis[k])) < 1e-10

    # Cross-architecture retrieval on bundled R1-Llama-8B (excluding self) must rank R1-Qwen-14B #1
    r1_llama_idx = next(i for i, r in enumerate(atlas.references) if r.name == "R1-Llama-8B")
    r1_llama_repo = atlas.references[r1_llama_idx].repo
    all_idx = np.arange(len(atlas.words), dtype=np.int64)
    matches, families = score_against_atlas(
        atlas.signatures[r1_llama_idx],
        all_idx,
        atlas,
        target_repo=r1_llama_repo,
        exclude_self=True,
        top_k=5,
    )
    assert matches[0].name == "R1-Qwen-14B"
    assert matches[0].residual_r > 0.65
    assert families[0].group == "R1-Official"


def test_dna_cross_architecture_twins_and_expanded_vocab(tmp_path) -> None:
    from weight_mri.dna import dna_compare_hf, dna_hf, load_dna_atlas

    atlas = load_dna_atlas()
    words = atlas.words[:240]
    r1_idx = next(i for i, r in enumerate(atlas.references) if r.name == "R1-Llama-8B")
    r1_sig = atlas.signatures[r1_idx, :240].astype(np.float64)
    bi_dir = atlas.base_instruct_1d[:240].astype(np.float64)
    bi_dir = bi_dir / (np.linalg.norm(bi_dir) + 1e-8)

    torch.manual_seed(42)
    # Architecture A: BPE (Ġ) untied lm_head, d=96
    vocab_a = {f"\u0120{w}": i for i, w in enumerate(words)}
    Ea_base = torch.randn(260, 96, dtype=torch.float32) * 0.05
    scales_a = np.ones(260, dtype=np.float64)
    # Inject R1 signature + strong POSITIVE Base->Instruct drift
    scales_a[:240] = np.exp(0.8 * r1_sig + 1.5 * bi_dir)
    Ea_child = (Ea_base * torch.from_numpy(scales_a).float().unsqueeze(1)).to(torch.bfloat16)

    # Architecture B: SentencePiece (▁) TIED embed_tokens, d=144, shuffled IDs + 12 appended special tokens!
    perm = np.random.default_rng(99).permutation(240)
    vocab_b = {f"\u2581{words[int(p)]}": idx for idx, p in enumerate(perm)}
    Eb_base = torch.randn(250, 144, dtype=torch.float32) * 0.04
    scales_b = np.ones(250, dtype=np.float64)
    # Inject SAME R1 signature + strong NEGATIVE Base->Instruct drift (opposite sign!)
    for tid, w_pos in enumerate(perm):
        scales_b[tid] = np.exp(0.6 * r1_sig[int(w_pos)] - 1.2 * bi_dir[int(w_pos)])
    Eb_child_core = Eb_base * torch.from_numpy(scales_b).float().unsqueeze(1)
    # Append 12 extra special-token rows on child B (tests vocab-expansion resilience!)
    Eb_child = torch.cat([Eb_child_core, torch.randn(12, 144) * 0.04], dim=0).to(torch.bfloat16)

    dir_a_base = tmp_path / "a_base"
    dir_a_child = tmp_path / "a_child"
    dir_b_base = tmp_path / "b_base"
    dir_b_child = tmp_path / "b_child"
    _make_synthetic_ckpt_dir(
        dir_a_base,
        {"lm_head.weight": Ea_base.to(torch.bfloat16), "model.norm.weight": torch.ones(96, dtype=torch.bfloat16)},
        {"model_type": "llama"},
        vocab_json=vocab_a,
    )
    _make_synthetic_ckpt_dir(
        dir_a_child,
        {"lm_head.weight": Ea_child, "model.norm.weight": torch.ones(96, dtype=torch.bfloat16)},
        {"model_type": "llama"},
        vocab_json=vocab_a,
    )
    _make_synthetic_ckpt_dir(
        dir_b_base,
        {"model.embed_tokens.weight": Eb_base.to(torch.bfloat16), "model.norm.weight": torch.ones(144, dtype=torch.bfloat16)},
        {"model_type": "qwen2"},
        tokenizer_json={"model": {"vocab": vocab_b}},
    )
    _make_synthetic_ckpt_dir(
        dir_b_child,
        {"model.embed_tokens.weight": Eb_child, "model.norm.weight": torch.ones(144, dtype=torch.bfloat16)},
        {"model_type": "qwen2"},
        tokenizer_json={"model": {"vocab": vocab_b}},
    )

    cmp = dna_compare_hf(dir_a_child, dir_a_base, dir_b_child, dir_b_base)
    assert cmp.status == "OK"
    assert cmp.n_shared_words == 240
    # Residual projection eliminates the opposite-sign Base->Instruct offsets and recovers exact twin match!
    assert cmp.residual_r is not None and cmp.residual_r > 0.95
    assert cmp.raw_r is not None and cmp.residual_r > cmp.raw_r + 0.30
    assert cmp.report_b is not None and cmp.report_b.tied is True

    rep_a = dna_hf(dir_a_child, dir_a_base)
    assert rep_a.status == "OK"
    assert rep_a.top_matches[0].group == "R1-Official"
    assert rep_a.top_matches[0].residual_r > 0.95


def test_dna_frozen_guard_parent_mismatch_and_gemma_bottleneck(tmp_path) -> None:
    from weight_mri.dna import dna_hf, load_dna_atlas, spectral_audit_hf

    atlas = load_dna_atlas()
    words = atlas.words[:220]
    vocab = {f"\u0120{w}": i for i, w in enumerate(words)}
    torch.manual_seed(77)
    E_base = torch.randn(230, 64, dtype=torch.float32) * 0.05
    fn_ok = torch.ones(64, dtype=torch.bfloat16)

    base_dir = tmp_path / "base"
    _make_synthetic_ckpt_dir(
        base_dir,
        {"lm_head.weight": E_base.to(torch.bfloat16), "model.norm.weight": fn_ok},
        {"model_type": "qwen2"},
        vocab_json=vocab,
    )

    # 1. Frozen lm_head (merged LoRA with untouched embeddings) -> LM_HEAD_FROZEN
    frozen_dir = tmp_path / "frozen"
    _make_synthetic_ckpt_dir(
        frozen_dir,
        {"lm_head.weight": E_base.to(torch.bfloat16), "model.norm.weight": fn_ok},
        {"model_type": "qwen2"},
        vocab_json=vocab,
    )
    rep_f = dna_hf(frozen_dir, base_dir)
    assert rep_f.status == "LM_HEAD_FROZEN"
    assert rep_f.top_matches == []
    assert "LM_HEAD_FROZEN" in rep_f.tags

    # 2. Negative Base->Instruct drift at small rel_lm -> POSSIBLE_BASE_INST_PARENT_MISMATCH
    bi = atlas.base_instruct_1d[:220].astype(np.float64)
    bi = bi / (float(bi.std()) + 1e-8)
    sc_mm = np.ones(230, dtype=np.float64)
    sc_mm[:220] = np.exp(-0.025 * bi)
    E_mm = (E_base * torch.from_numpy(sc_mm).float().unsqueeze(1)).to(torch.bfloat16)
    mm_dir = tmp_path / "mismatch"
    _make_synthetic_ckpt_dir(
        mm_dir,
        {"lm_head.weight": E_mm, "model.norm.weight": fn_ok},
        {"model_type": "llama"},
        vocab_json=vocab,
    )
    rep_mm = dna_hf(mm_dir, base_dir)
    assert rep_mm.status == "OK"
    assert rep_mm.possible_parent_mismatch is True
    assert "POSSIBLE_BASE_INST_PARENT_MISMATCH" in rep_mm.tags

    # 3. Gemma-4-style final_norm super-outlier bottleneck (600x on 2 channels) -> FINAL_NORM_BOTTLENECK
    # Also include layers.0.input_layernorm.weight to prove _find_key never grabs a layer norm instead of final_norm!
    fn_gemma = torch.ones(64, dtype=torch.float32) * 10.0
    fn_gemma[0] = 600.0
    fn_gemma[1] = 580.0
    gemma_dir = tmp_path / "gemma4"
    _make_synthetic_ckpt_dir(
        gemma_dir,
        {
            "model.language_model.embed_tokens.weight": E_base.to(torch.bfloat16),
            "model.language_model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
            "model.language_model.norm.weight": fn_gemma.to(torch.bfloat16),
        },
        {"model_type": "gemma4"},
        vocab_json=vocab,
    )
    rep_g = spectral_audit_hf(gemma_dir)
    assert rep_g.status == "SPECTRAL_ONLY"
    assert rep_g.tied is True
    assert rep_g.spectral is not None
    assert rep_g.spectral.final_norm_key == "model.language_model.norm.weight"
    assert rep_g.spectral.bottleneck_flagged is True
    assert (rep_g.spectral.collapse_factor or 0.0) >= 3.0
    assert "FINAL_NORM_BOTTLENECK" in rep_g.tags

    # Verify remote _find_key exact-priority prevents suffix fallback to layers.0.input_layernorm.weight
    from weight_mri.dna import FINAL_NORM_CANDIDATES, _find_key
    from weight_mri.remote import RemoteSafetensorsIndex

    fake_remote = RemoteSafetensorsIndex(
        repo_id="google/gemma-4-31B-it",
        revision="main",
        prefix="",
        is_sharded=True,
        weight_map={
            "model.language_model.layers.0.input_layernorm.weight": "shard0.safetensors",
            "model.language_model.norm.weight": "shard1.safetensors",
        },
    )
    assert _find_key(fake_remote, FINAL_NORM_CANDIDATES, disallow_substrs=(".layers.", "vision", "audio")) == (
        "model.language_model.norm.weight"
    )

    # 4. Qwen4 Hyper-Connections mismatched final_norm length (256 != 64) -> graceful skip, no crash
    q4_dir = tmp_path / "qwen4_hc"
    _make_synthetic_ckpt_dir(
        q4_dir,
        {"lm_head.weight": E_base.to(torch.bfloat16), "model.norm.weight": torch.ones(256, dtype=torch.bfloat16)},
        {"model_type": "qwen4"},
        vocab_json=vocab,
    )
    rep_q4 = spectral_audit_hf(q4_dir)
    assert rep_q4.spectral is not None
    assert rep_q4.spectral.eff_eff_dim is None
    assert rep_q4.spectral.bottleneck_flagged is False


def test_dna_hf_cli_json_and_bottleneck_exit_code(tmp_path, monkeypatch, capsys) -> None:
    import sys
    import pytest
    from weight_mri.cli import main as cli_main
    from weight_mri.dna import load_dna_atlas

    atlas = load_dna_atlas()
    words = atlas.words[:200]
    vocab = {f"\u0120{w}": i for i, w in enumerate(words)}
    torch.manual_seed(11)
    E_base = torch.randn(210, 64, dtype=torch.float32) * 0.05
    fn_spike = torch.ones(64, dtype=torch.float32) * 8.0
    fn_spike[0] = 550.0

    ckpt = tmp_path / "gemma_spike"
    _make_synthetic_ckpt_dir(
        ckpt,
        {"model.embed_tokens.weight": E_base.to(torch.bfloat16), "model.norm.weight": fn_spike.to(torch.bfloat16)},
        {"model_type": "gemma4"},
        vocab_json=vocab,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "dna-hf", str(ckpt), "--spectral-only", "--fail-on-bottleneck", "--json"],
    )
    with pytest.raises(SystemExit) as exc:
        cli_main()
    assert exc.value.code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "SPECTRAL_ONLY"
    assert payload["spectral"]["bottleneck_flagged"] is True


def test_dna_p0_p1_regressions(tmp_path, monkeypatch, capsys) -> None:
    import sys
    import pytest
    from weight_mri.cli import main as cli_main
    from weight_mri.dna import (
        DnaSignature,
        _signature_to_report,
        dna_hf,
        load_dna_atlas,
        spectral_audit_hf,
    )

    atlas = load_dna_atlas()

    # 1. Verdict invariance across --top 1 vs --top 10 when target is a single-ref self in atlas (Sonnet-Q3-8B)
    sonnet_idx = next(i for i, r in enumerate(atlas.references) if r.name == "Sonnet-Q3-8B")
    sonnet_ref = atlas.references[sonnet_idx]
    sig_sonnet = DnaSignature(
        target=sonnet_ref.repo,
        base=sonnet_ref.base_repo,
        status="OK",
        rel_lm_pct=sonnet_ref.rel_lm_pct,
        unembed_key="lm_head.weight",
        tied=False,
        used_raw_fallback=False,
        base_instruct_r=0.2,
        possible_parent_mismatch=False,
        words=atlas.words,
        atlas_indices=np.arange(len(atlas.words), dtype=np.int64),
        norm_shift_raw=atlas.signatures[sonnet_idx].astype(np.float64),
        norm_shift_resid=atlas.signatures[sonnet_idx].astype(np.float64),
        angular_drift=np.ones(len(atlas.words), dtype=np.float64),
    )
    rep_top1 = _signature_to_report(sig_sonnet, atlas, top_k=1, exclude_self=False)
    rep_top10 = _signature_to_report(sig_sonnet, atlas, top_k=10, exclude_self=False)
    assert rep_top1.tags == rep_top10.tags
    assert "DISTINCT_OR_UNCATALOGUED_DNA" in rep_top1.tags
    assert all(f.group != "Claude-Sonnet" for f in rep_top1.family_scores)

    # 2. Post-filter MIN_OVERLAP_WORDS recheck on truncated tensor (vocab has 200 words, tensor has only 50 rows)
    words = atlas.words[:200]
    vocab_200 = {f"\u0120{w}": i for i, w in enumerate(words)}
    torch.manual_seed(3)
    E_short = torch.randn(50, 64, dtype=torch.float32) * 0.05
    short_base = tmp_path / "short_base"
    short_tgt = tmp_path / "short_tgt"
    _make_synthetic_ckpt_dir(short_base, {"lm_head.weight": E_short.to(torch.bfloat16)}, {"model_type": "qwen2"}, vocab_json=vocab_200)
    _make_synthetic_ckpt_dir(short_tgt, {"lm_head.weight": (E_short * 1.1).to(torch.bfloat16)}, {"model_type": "qwen2"}, vocab_json=vocab_200)
    rep_short = dna_hf(short_tgt, short_base)
    assert rep_short.status == "LOW_OVERLAP"
    assert rep_short.n_overlap_words == 50

    # 3. Explicit max_vocab_id is honored strictly (no silent 35,000 override)
    vocab_high = {f"\u0120{w}": 16000 + i for i, w in enumerate(words)}
    hi_base = tmp_path / "hi_base"
    hi_tgt = tmp_path / "hi_tgt"
    _make_synthetic_ckpt_dir(hi_base, {"lm_head.weight": E_short.to(torch.bfloat16)}, {"model_type": "qwen2"}, vocab_json=vocab_high)
    _make_synthetic_ckpt_dir(hi_tgt, {"lm_head.weight": E_short.to(torch.bfloat16)}, {"model_type": "qwen2"}, vocab_json=vocab_high)
    rep_cap = dna_hf(hi_tgt, hi_base, max_vocab_id=15000)
    assert rep_cap.status == "LOW_OVERLAP"
    assert rep_cap.n_overlap_words == 0

    # 4. Symmetric raw fallback when ONLY target has final_norm (base lacks final_norm)
    E_full = torch.randn(210, 64, dtype=torch.float32) * 0.05
    r1_idx = next(i for i, r in enumerate(atlas.references) if r.name == "R1-Llama-8B")
    r1_200 = atlas.signatures[r1_idx, :200].astype(np.float64)
    sc_r1 = np.ones(210, dtype=np.float64)
    sc_r1[:200] = np.exp(0.8 * r1_200)
    E_r1 = (E_full * torch.from_numpy(sc_r1).float().unsqueeze(1)).to(torch.bfloat16)
    asym_base = tmp_path / "asym_base"
    asym_tgt = tmp_path / "asym_tgt"
    _make_synthetic_ckpt_dir(asym_base, {"lm_head.weight": E_full.to(torch.bfloat16)}, {"model_type": "llama"}, vocab_json=vocab_200)
    _make_synthetic_ckpt_dir(
        asym_tgt,
        {"lm_head.weight": E_r1, "model.norm.weight": torch.linspace(0.5, 5.0, 64, dtype=torch.bfloat16)},
        {"model_type": "llama"},
        vocab_json=vocab_200,
    )
    rep_asym = dna_hf(asym_tgt, asym_base)
    assert rep_asym.status == "OK"
    assert rep_asym.used_raw_fallback is True
    assert rep_asym.top_matches[0].group == "R1-Official"
    assert rep_asym.top_matches[0].residual_r > 0.95

    # 5. Pure scalar scaling of lm_head -> INSUFFICIENT_SIGNAL (no bogus words or matches)
    sc_base = tmp_path / "sc_base"
    sc_tgt = tmp_path / "sc_tgt"
    _make_synthetic_ckpt_dir(
        sc_base,
        {"lm_head.weight": E_full.to(torch.float32), "model.norm.weight": torch.ones(64)},
        {"model_type": "qwen2"},
        vocab_json=vocab_200,
    )
    _make_synthetic_ckpt_dir(
        sc_tgt,
        {"lm_head.weight": (E_full * 1.5).to(torch.float32), "model.norm.weight": torch.ones(64)},
        {"model_type": "qwen2"},
        vocab_json=vocab_200,
    )
    rep_const = dna_hf(sc_tgt, sc_base)
    assert rep_const.status == "INSUFFICIENT_SIGNAL"
    assert rep_const.top_matches == []
    assert rep_const.top_boosted_words == []

    # 6. Tokenizer-free spectral audit & missing final_norm explicitly distinguished
    notok_dir = tmp_path / "notok"
    _make_synthetic_ckpt_dir(notok_dir, {"lm_head.weight": E_full.to(torch.bfloat16)}, {"model_type": "qwen2"})
    rep_nt = spectral_audit_hf(notok_dir)
    assert rep_nt.spectral is not None
    assert rep_nt.spectral.sampling_mode == "raw_prefix_rows"
    assert rep_nt.spectral.final_norm_status == "missing"
    assert rep_nt.n_overlap_words == 0
    assert "FINAL_NORM_MISSING" in rep_nt.tags

    # 7. CLI --vs honors --fail-on-bottleneck and rejects contradictory --spectral-only
    fn_spike = torch.ones(64, dtype=torch.float32) * 8.0
    fn_spike[0] = 550.0
    spike_tgt = tmp_path / "spike_tgt"
    _make_synthetic_ckpt_dir(
        spike_tgt,
        {"lm_head.weight": E_r1, "model.norm.weight": fn_spike.to(torch.bfloat16)},
        {"model_type": "gemma4"},
        vocab_json=vocab_200,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "weight-mri", "dna-hf", str(asym_tgt), "--base", str(asym_base),
            "--vs", str(spike_tgt), "--vs-base", str(sc_base),
            "--fail-on-bottleneck", "--json",
        ],
    )
    with pytest.raises(SystemExit) as exc_vs:
        cli_main()
    assert exc_vs.value.code == 2
    vs_payload = json.loads(capsys.readouterr().out)
    assert vs_payload["report_b"]["spectral"]["bottleneck_flagged"] is True

    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "dna-hf", str(asym_tgt), "--vs", str(spike_tgt), "--spectral-only"],
    )
    with pytest.raises(SystemExit):
        cli_main()


def test_http_range_validation_and_truncation(monkeypatch) -> None:
    import urllib.request
    import pytest
    from weight_mri.remote import http_range

    # 1. Server ignores Range (returns 200 OK) -> MUST fail before reading body
    read_called = False

    class _FakeResp200:
        status = 200
        headers = {"Content-Length": "999999999"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            nonlocal read_called
            read_called = True
            return b"x" * 16

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _FakeResp200())
    with pytest.raises(RuntimeError, match="206 Partial Content"):
        http_range("https://example.invalid/model.safetensors", 0, 15, retries=0)
    assert read_called is False

    # 2. Truncated 206 response -> raises OSError explicitly
    class _FakeRespTrunc:
        status = 206
        headers = {"Content-Range": "bytes 0-9/100"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            return b"12345"

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _FakeRespTrunc())
    with pytest.raises(OSError, match="Truncated"):
        http_range("https://example.invalid/model.safetensors", 0, 9, retries=0)

    # 3. Valid 206 response with shorter-than-requested EOF Content-Range succeeds cleanly
    class _FakeRespEOF:
        status = 206
        headers = {"Content-Range": "bytes 0-4/5"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            return b"hello"

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _FakeRespEOF())
    assert http_range("https://example.invalid/tiny.gguf", 0, 99, retries=0) == b"hello"


def test_autopsy_mlp_channel_concentrated_diffuse_moe_and_no_change(tmp_path) -> None:
    from safetensors.torch import save_file
    from weight_mri.autopsy import autopsy_hf

    g = torch.Generator().manual_seed(101)
    n_layers, d_model, d_mlp, vocab_sz = 10, 64, 192, 128
    base_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.ones(d_model),
    }
    for L in range(n_layers):
        base_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(d_model)
        base_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05

    vocab = {"Sorry": 1, "Here": 2, "The": 3, "def": 4, "return": 5}

    def _write_dir(name: str, sd: dict[str, torch.Tensor]) -> Path:
        d = tmp_path / name
        d.mkdir()
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": n_layers}))
        (d / "vocab.json").write_text(json.dumps(vocab))
        return d

    base_dir = _write_dir("base", base_sd)

    # 1. MLP-only rank-2 edit at L6 (attention completely untouched -> default autopsy misses it!)
    mlp_sd = {k: v.clone() for k, v in base_sd.items()}
    A = torch.randn(d_model, 2, generator=g) * 0.05
    B = torch.randn(2, d_mlp, generator=g) * 0.05
    mlp_sd["model.layers.6.mlp.down_proj.weight"] += A @ B
    mlp_dir = _write_dir("mlp_only_rank2", mlp_sd)

    rep_default = autopsy_hf(mlp_dir, base_dir, include_down_proj=False)
    assert any("NO_CHANGE_IN_SAMPLED_TENSORS" in t and "MLP unsampled" in t for t in rep_default.tags)
    assert "down_proj" in rep_default.coverage["unsampled_channels"]

    rep_mlp = autopsy_hf(mlp_dir, base_dir, include_down_proj=True)
    assert rep_mlp.mlp_audit is not None
    ma = rep_mlp.mlp_audit
    assert ma.status == "OK"
    assert ma.peak_layer == 6
    assert ma.attn_untouched_in_sample is True
    assert ma.classification == "CONCENTRATED_MLP_DELTA"
    assert ma.top4_e_pct is not None and ma.top4_e_pct > 95.0
    assert ma.stable_rank is not None and ma.stable_rank < 3.0
    assert any(t.startswith("MLP_DELTA_ONLY_IN_SAMPLE") for t in rep_mlp.tags)
    assert any(t.startswith("CONCENTRATED_MLP_DELTA") for t in rep_mlp.tags)
    assert rep_mlp.has_issues is False  # strictly informational!
    assert "down_proj" in rep_mlp.coverage["sampled_channels"]
    assert 6 in rep_mlp.coverage["sampled_down_proj_layers"]
    assert 6 in rep_mlp.coverage["sampled_o_proj_layers"]

    # 2. Diffuse multi-channel full-SFT
    sft_sd = {k: v.clone() for k, v in base_sd.items()}
    for L in range(n_layers):
        sft_sd[f"model.layers.{L}.self_attn.o_proj.weight"] += torch.randn(d_model, d_model, generator=g) * 0.005
        sft_sd[f"model.layers.{L}.mlp.down_proj.weight"] += torch.randn(d_model, d_mlp, generator=g) * 0.005
    sft_dir = _write_dir("diffuse_sft", sft_sd)
    rep_sft = autopsy_hf(sft_dir, base_dir, include_down_proj=True)
    assert rep_sft.mlp_audit is not None
    assert rep_sft.mlp_audit.classification == "DIFFUSE_MULTI_CHANNEL_DELTA"
    assert rep_sft.mlp_audit.attn_untouched_in_sample is False
    assert not any(t.startswith("MLP_DELTA_ONLY_IN_SAMPLE") for t in rep_sft.tags)
    assert any(t.startswith("DIFFUSE_MULTI_CHANNEL_DELTA") for t in rep_sft.tags)

    # 3. Untouched checkpoint with --include-down-proj reports both o_proj + down_proj sampled
    rep_same = autopsy_hf(base_dir, base_dir, include_down_proj=True)
    assert rep_same.mlp_audit is not None
    assert rep_same.mlp_audit.classification == "NO_MLP_CHANGE_IN_SAMPLE"
    assert any("NO_CHANGE_IN_SAMPLED_TENSORS" in t and "down_proj" in t for t in rep_same.tags)

    # 4. MoE checkpoint (routed experts, no dense down_proj) degrades cleanly without crashing
    moe_sd = {
        k.replace(".mlp.down_proj.", ".mlp.experts.0.down_proj."): v.clone()
        for k, v in base_sd.items()
    }
    moe_dir = _write_dir("moe_ckpt", moe_sd)
    rep_moe = autopsy_hf(moe_dir, moe_dir, include_down_proj=True)
    assert rep_moe.mlp_audit is not None
    assert rep_moe.mlp_audit.status == "UNSUPPORTED_MOE_OR_MISSING"
    assert rep_moe.mlp_audit.classification == "MLP_CHANNEL_UNSUPPORTED"
    assert "MLP_CHANNEL_UNSUPPORTED" in rep_moe.tags
    assert any("NO_CHANGE_IN_SAMPLED_TENSORS" in t and "MoE" in t for t in rep_moe.tags)

    # 5. Explicit --layers where one layer lacks dense down_proj records skipped_layers cleanly
    partial_sd = {k: v.clone() for k, v in base_sd.items() if k != "model.layers.3.mlp.down_proj.weight"}
    partial_dir = _write_dir("partial_down", partial_sd)
    rep_part = autopsy_hf(partial_dir, base_dir, include_down_proj=True, layers=[2, 3, 4])
    assert rep_part.mlp_audit is not None
    assert rep_part.mlp_audit.skipped_layers == [3]
    assert rep_part.mlp_audit.sampled_layers == [2, 4]


def test_autopsy_last_layer_lockin_clean_and_rare_token_followup(tmp_path) -> None:
    from safetensors.torch import save_file
    from weight_mri.autopsy import _AutopsySource, _canonicalize_key, analyze_last_layer_lockin, autopsy_hf

    g = torch.Generator().manual_seed(202)
    n_layers, d_model, d_mlp, vocab_sz = 6, 64, 128, 400
    base_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.ones(d_model) * 1.5,
    }
    for L in range(n_layers):
        base_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(d_model)
        base_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05

    vocab = {"Sorry": 1, "Here": 2, "The": 3, "def": 4, "return": 5, "Alpha": 15, ".invalid": 350}

    def _write_dir(name: str, sd: dict[str, torch.Tensor]) -> Path:
        d = tmp_path / name
        d.mkdir()
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": n_layers}))
        (d / "vocab.json").write_text(json.dumps(vocab))
        return d

    base_dir = _write_dir("clean_base", base_sd)

    # Clean base: Stage 1 scans only prefix_rows=100 and skips Stage 2 full-vocab follow-up!
    src_base = _AutopsySource(base_dir)
    canon_base = {_canonicalize_key(k): k for k in src_base.tensor_names}
    li_clean, _ = analyze_last_layer_lockin(
        src_base, src_base, canon_base, threshold=0.90, prefix_rows=100, chunk_rows=128
    )
    assert li_clean.status == "OK"
    assert li_clean.flagged is False
    assert li_clean.full_vocab_scanned is False
    assert li_clean.n_vocab_scanned == 100
    assert li_clean.total_vocab == 400
    assert li_clean.max_pos_cos < 0.75

    # Injected target: neuron 12 locked to tok 15 ("Alpha" < 100), neuron 77 locked to tok 350 (".invalid" > 100)
    inj_sd = {k: v.clone() for k, v in base_sd.items()}
    e_eff = base_sd["lm_head.weight"] * base_sd["model.norm.weight"].unsqueeze(0)
    u15 = e_eff[15] / e_eff[15].norm().clamp(min=1e-8)
    u350 = e_eff[350] / e_eff[350].norm().clamp(min=1e-8)
    inj_sd["model.layers.5.mlp.down_proj.weight"][:, 12] = u15 * 4.0
    inj_sd["model.layers.5.mlp.down_proj.weight"][:, 77] = u350 * 4.0
    inj_dir = _write_dir("injected_lockin", inj_sd)

    src_inj = _AutopsySource(inj_dir)
    canon_inj = {_canonicalize_key(k): k for k in src_inj.tensor_names}
    li_inj, _ = analyze_last_layer_lockin(
        src_inj, src_base, canon_inj, threshold=0.90, prefix_rows=100, chunk_rows=128
    )
    assert li_inj.status == "OK"
    assert li_inj.flagged is True
    assert li_inj.full_vocab_scanned is True
    assert li_inj.n_vocab_scanned == 400
    assert li_inj.n_neurons_above_threshold == 2
    flagged_toks = {r["tok_id"]: r["token"] for r in li_inj.top_neurons if r["max_cos"] >= 0.90}
    assert flagged_toks == {15: "Alpha", 350: ".invalid"}

    # Full autopsy_hf integration: column edit + lock-in both tagged, strictly informational (has_issues is False)
    rep = autopsy_hf(inj_dir, base_dir, include_down_proj=True, check_lockin=True)
    assert rep.mlp_audit is not None
    assert rep.mlp_audit.classification == "CONCENTRATED_MLP_COLUMN_EDIT"
    assert rep.lockin is not None and rep.lockin.flagged is True
    assert any(t.startswith("CONCENTRATED_MLP_COLUMN_EDIT") for t in rep.tags)
    assert any(t.startswith("L_LAST_LEXICAL_LOCKIN") for t in rep.tags)
    assert rep.has_issues is False


def test_resolved_commit_capture_redirect_and_standardized_coverage_json(tmp_path, monkeypatch, capsys) -> None:
    import sys
    import urllib.request
    from safetensors.torch import save_file
    from weight_mri.cli import main as cli_main
    from weight_mri.heal import heal_checkpoint
    from weight_mri.remote import _CommitRedirectHandler, _http_get_with_commit, _http_range_with_commit
    from weight_mri.watermark import sign_checkpoint, verify_local

    fake_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

    # 1. Redirect handler captures X-Repo-Commit on 302 redirect
    handler = _CommitRedirectHandler()
    req = urllib.request.Request("https://huggingface.co/org/repo/resolve/main/model.safetensors")
    handler.redirect_request(req, None, 302, "Found", {"X-Repo-Commit": fake_sha}, "https://cdn.example/blob")
    assert handler.commit == fake_sha

    # 2. Direct X-Repo-Commit captured by _http_get_with_commit and _http_range_with_commit
    class _FakeRespCommit:
        status = 206
        headers = {"Content-Range": "bytes 0-3/4", "X-Repo-Commit": fake_sha}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            return b"ABCD"

    monkeypatch.setattr(urllib.request, "urlopen", lambda r, timeout=60: _FakeRespCommit())
    raw_g, sha_g = _http_get_with_commit("https://example.invalid/config.json")
    assert raw_g == b"ABCD" and sha_g == fake_sha
    raw_r, sha_r = _http_range_with_commit("https://example.invalid/model.safetensors", 0, 3, retries=0)
    assert raw_r == b"ABCD" and sha_r == fake_sha

    # 3. CLI autopsy-hf tip when attention matches base without --include-down-proj, plus JSON coverage keys
    g = torch.Generator().manual_seed(303)
    sd = {
        "model.norm.weight": torch.ones(32),
        "model.layers.0.input_layernorm.weight": torch.ones(32),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(32, 32, generator=g) * 0.05,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(32, 32, generator=g) * 0.05,
        "model.layers.0.mlp.down_proj.weight": torch.randn(32, 96, generator=g) * 0.05,
    }
    p = tmp_path / "tiny"
    p.mkdir()
    save_file(sd, str(p / "model.safetensors"))
    (p / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}))

    monkeypatch.setattr(sys, "argv", ["weight-mri", "autopsy-hf", str(p), "--ref", str(p)])
    cli_main()
    term_out = capsys.readouterr().out
    assert "--include-down-proj" in term_out

    monkeypatch.setattr(sys, "argv", ["weight-mri", "autopsy-hf", str(p), "--ref", str(p), "--include-down-proj", "--json"])
    cli_main()
    auto_json = json.loads(capsys.readouterr().out)
    for key in ("target_commit", "ref_commit", "coverage", "mlp_audit"):
        assert key in auto_json
    for ck in ("sampled_layers", "total_layers", "sampled_channels", "unsampled_channels", "streamed_mb", "warnings"):
        assert ck in auto_json["coverage"]

    # 4. Standardized coverage + resolved_commit in heal & verify JSON reports
    hrep = heal_checkpoint(p, dry_run=True).to_dict()
    assert "resolved_commit" in hrep and "coverage" in hrep
    assert set(("sampled_layers", "total_layers", "sampled_channels", "unsampled_channels", "streamed_mb", "warnings")) <= set(hrep["coverage"])

    signed_dir = tmp_path / "signed"
    sign_checkpoint(p, signed_dir, key="secret-v05", owner="alice")
    vrep = verify_local(signed_dir, key="secret-v05", owner="alice").to_dict()
    assert "resolved_commit" in vrep and "coverage" in vrep
    assert set(("sampled_layers", "total_layers", "sampled_channels", "unsampled_channels", "streamed_mb", "warnings")) <= set(vrep["coverage"])


def test_dna_atlas_pinned_commits_and_gram_vs_svd_parity() -> None:
    from weight_mri.autopsy import _exact_gram_spectrum
    from weight_mri.dna import load_dna_atlas

    atlas = load_dna_atlas()
    assert len(atlas.references) == 27
    for r in atlas.references:
        assert r.repo_commit is not None and len(r.repo_commit) == 40
        assert r.base_commit is not None and len(r.base_commit) == 40

    # Verify Gram-matrix exact spectrum matches full SVD on both wide (m < n) and tall (m > n) matrices
    g = torch.Generator().manual_seed(404)
    for shape in ((48, 128), (128, 48)):
        M = torch.randn(*shape, generator=g)
        M += 3.0 * (torch.randn(shape[0], 2, generator=g) @ torch.randn(2, shape[1], generator=g))
        spec = _exact_gram_spectrum(M)
        s = torch.linalg.svdvals(M.double())
        lam = s.pow(2)
        tot = float(lam.sum().item())
        assert abs(spec["top1_e_pct"] - 100.0 * float(lam[0].item() / tot)) < 1e-3
        assert abs(spec["top4_e_pct"] - 100.0 * float(lam[:4].sum().item() / tot)) < 1e-3
        assert abs(spec["stable_rank"] - float(tot / lam[0].item())) < 1e-3
        assert abs(spec["pr_rank"] - float((tot * tot) / lam.pow(2).sum().item())) < 1e-3


def test_v05_p0_immutable_commit_pinning_and_conflict_rejection(monkeypatch) -> None:
    import struct
    import urllib.request
    import pytest
    from weight_mri.remote import (
        _validate_commit,
        open_hf_safetensors,
        stream_hf_embed_rows,
        stream_hf_tensors,
    )

    sha_a = "a" * 40
    sha_b = "b" * 40
    assert _validate_commit("not-a-sha") is None
    assert _validate_commit(sha_a.upper()) == sha_a

    # Build minimal in-memory safetensors shard containing a 4x4 F32 matrix
    t_bytes = torch.arange(16, dtype=torch.float32).numpy().tobytes()
    hdr_bytes = json.dumps(
        {"model.embed_tokens.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(t_bytes)]}}
    ).encode("utf-8")
    shard_blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + t_bytes
    idx_blob = json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001.safetensors"}}).encode("utf-8")

    seen_urls: list[str] = []

    class _MockResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str]):
            self.status = status
            self._body = body
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n: int = -1):
            return self._body if n < 0 else self._body[:n]

    # 1. Commit resolved on index pins subsequent shard/tensor URLs to sha_a AND rejects sha_b conflict
    conflict_mode = {"flip_on_data": False}

    def _fake_urlopen(req, timeout=60):
        url = req.full_url
        seen_urls.append(url)
        if url.endswith("config.json"):
            return _MockResp(200, b"{}", {"X-Repo-Commit": sha_a})
        if url.endswith("model.safetensors.index.json"):
            return _MockResp(200, idx_blob, {"X-Repo-Commit": sha_a})
        if url.endswith("model-00001.safetensors"):
            rng = req.get_header("Range")
            s_str, e_str = rng.replace("bytes=", "").split("-")
            s, e = int(s_str), int(e_str)
            chunk = shard_blob[s : e + 1]
            c = sha_b if (conflict_mode["flip_on_data"] and s >= 8 + len(hdr_bytes)) else sha_a
            return _MockResp(
                206,
                chunk,
                {"Content-Range": f"bytes {s}-{s + len(chunk) - 1}/{len(shard_blob)}", "X-Repo-Commit": c},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    idx = open_hf_safetensors("org/model", revision="main")
    assert idx.resolved_commit == sha_a
    # Index request was already pinned to sha_a right after config.json!
    assert any(f"/resolve/{sha_a}/model.safetensors.index.json" in u for u in seen_urls)

    # Positional API compatibility: 7th positional arg is timeout (30), NOT row_offset!
    rows, _ = stream_hf_embed_rows("org/model", 2, "model.embed_tokens.weight", "main", "", idx, 30)
    assert rows.shape == (2, 4)
    assert torch.allclose(rows[0], torch.tensor([0.0, 1.0, 2.0, 3.0]))
    assert any(f"/resolve/{sha_a}/model-00001.safetensors" in u for u in seen_urls)

    # Now flip server commit on tensor read -> MUST fail loudly instead of silently reporting sha_a!
    conflict_mode["flip_on_data"] = True
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        stream_hf_tensors("org/model", ["model.embed_tokens.weight"], index=idx)


def test_v05_p0_verdict_consistency_invalid_tensors_and_mixed_mlx(tmp_path, monkeypatch, capsys) -> None:
    import sys
    import pytest
    from safetensors.torch import save_file
    from weight_mri.autopsy import autopsy_hf
    from weight_mri.cli import main as cli_main

    g = torch.Generator().manual_seed(505)
    n_layers, d_model, d_mlp, vocab_sz = 10, 64, 192, 128
    base_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.ones(d_model),
    }
    for L in range(n_layers):
        base_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(d_model)
        base_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05

    vocab = {"Sorry": 1, "Here": 2, "The": 3, "def": 4, "return": 5}

    def _write_dir(name: str, sd: dict[str, torch.Tensor]) -> Path:
        d = tmp_path / name
        d.mkdir()
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": n_layers}))
        (d / "vocab.json").write_text(json.dumps(vocab))
        return d

    base_dir = _write_dir("base", base_sd)

    # 1. Sampled v_proj changed 100% while o_proj unchanged -> MUST NOT report NO_CHANGE_IN_SAMPLED_TENSORS
    v_sd = {k: v.clone() for k, v in base_sd.items()}
    v_sd["model.layers.0.self_attn.v_proj.weight"] *= 2.0
    v_dir = _write_dir("v_only", v_sd)
    rep_v = autopsy_hf(v_dir, base_dir, include_down_proj=False)
    assert not any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in rep_v.tags)
    assert any(t.startswith("SAMPLED_ATTN_DELTA") for t in rep_v.tags)

    # 2. Both v_proj AND down_proj changed -> MUST NOT report MLP_DELTA_ONLY_IN_SAMPLE
    vm_sd = {k: v.clone() for k, v in v_sd.items()}
    vm_sd["model.layers.6.mlp.down_proj.weight"] += torch.randn(d_model, 2, generator=g) @ torch.randn(2, d_mlp, generator=g) * 0.05
    vm_dir = _write_dir("v_and_mlp", vm_sd)
    rep_vm = autopsy_hf(vm_dir, base_dir, include_down_proj=True)
    assert not any(t.startswith("MLP_DELTA_ONLY_IN_SAMPLE") for t in rep_vm.tags)

    # 3. Final norm changed 30% alongside MLP -> MUST NOT report MLP_DELTA_ONLY_IN_SAMPLE
    nm_sd = {k: v.clone() for k, v in base_sd.items()}
    nm_sd["model.norm.weight"] *= 1.3
    nm_sd["model.layers.6.mlp.down_proj.weight"] += torch.randn(d_model, 2, generator=g) @ torch.randn(2, d_mlp, generator=g) * 0.05
    nm_dir = _write_dir("norm_and_mlp", nm_sd)
    rep_nm = autopsy_hf(nm_dir, base_dir, include_down_proj=True)
    assert not any(t.startswith("MLP_DELTA_ONLY_IN_SAMPLE") for t in rep_nm.tags)

    # 4. Additional same-layer o_proj probe at L6 changed 40%
    extra_o_sd = {k: v.clone() for k, v in base_sd.items()}
    extra_o_sd["model.layers.6.self_attn.o_proj.weight"] *= 1.4
    extra_o_sd["model.layers.6.mlp.down_proj.weight"] += 1e-4 * torch.randn(d_model, d_mlp, generator=g)
    extra_o_dir2 = _write_dir("extra_o_l6_b", extra_o_sd)
    rep_eo2 = autopsy_hf(extra_o_dir2, base_dir, include_down_proj=True)
    assert rep_eo2.mlp_audit is not None and rep_eo2.mlp_audit.peak_layer == 6
    assert rep_eo2.mlp_audit.peak_rel_attn_pct is not None and rep_eo2.mlp_audit.peak_rel_attn_pct > 30.0
    assert not any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in rep_eo2.tags)

    # 5. NaN in sampled MLP matrix -> fails --fail-on-issue (exit 2), strict JSON valid (no NaN!), no NO_CHANGE verdict
    nan_sd = {k: v.clone() for k, v in base_sd.items()}
    nan_sd["model.layers.6.mlp.down_proj.weight"][0, 0] = float("nan")
    nan_dir = _write_dir("nan_mlp", nan_sd)
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "autopsy-hf", str(nan_dir), "--ref", str(base_dir), "--include-down-proj", "--fail-on-issue", "--json"],
    )
    with pytest.raises(SystemExit) as exc_nan:
        cli_main()
    assert exc_nan.value.code == 2
    raw_json = capsys.readouterr().out
    assert "NaN" not in raw_json
    nan_payload = json.loads(raw_json)
    assert nan_payload["has_issues"] is True
    assert any(t.startswith("NON_FINITE_WEIGHTS") for t in nan_payload["issue_tags"])
    assert not any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in nan_payload["tags"])
    assert 6 not in nan_payload["coverage"]["sampled_down_proj_layers"]

    # 6. Partial MLP shape mismatch (L6 resized, other layers valid) -> PARTIAL_SHAPE_MISMATCH + has_issues=True
    psm_sd = {k: v.clone() for k, v in base_sd.items()}
    psm_sd["model.layers.6.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp + 16, generator=g) * 0.05
    psm_dir = _write_dir("partial_shape_mlp", psm_sd)
    rep_psm = autopsy_hf(psm_dir, base_dir, include_down_proj=True)
    assert rep_psm.mlp_audit is not None
    assert rep_psm.mlp_audit.status == "PARTIAL_SHAPE_MISMATCH"
    assert 6 not in rep_psm.mlp_audit.sampled_layers
    assert 6 in rep_psm.mlp_audit.skipped_layers
    assert rep_psm.has_issues is True
    assert not any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in rep_psm.tags)

    # 7. Mixed-format MLX checkpoint: unrelated q_proj is MLX quantized, unquantized down_proj replaced independently
    mixed_sd = {k: v.clone() for k, v in base_sd.items()}
    mixed_sd["model.layers.0.self_attn.q_proj.weight"] = torch.zeros(d_model, 8, dtype=torch.int32)
    mixed_sd["model.layers.0.self_attn.q_proj.scales"] = torch.ones(d_model, 1, dtype=torch.float16)
    mixed_sd["model.layers.0.self_attn.q_proj.biases"] = torch.zeros(d_model, 1, dtype=torch.float16)
    mixed_sd["model.layers.6.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05
    mixed_dir = _write_dir("mixed_mlx", mixed_sd)
    rep_mix = autopsy_hf(mixed_dir, base_dir, include_down_proj=True)
    assert rep_mix.mlp_audit is not None
    assert rep_mix.mlp_audit.classification != "MLP_QUANTIZATION_DIFF"
    assert rep_mix.mlp_audit.status != "QUANTIZATION_DIFF"


def test_v05_p1_lockin_hybrid_gemma_range_gram_and_cli_contracts(tmp_path, monkeypatch, capsys) -> None:
    import importlib.util
    import sys
    import urllib.request
    from pathlib import Path
    import pytest
    from safetensors.torch import save_file
    from weight_mri.autopsy import (
        _AutopsySource,
        _canonicalize_key,
        _exact_gram_spectrum,
        analyze_last_layer_lockin,
    )
    from weight_mri.cli import main as cli_main
    from weight_mri.heal import heal_checkpoint
    from weight_mri.remote import http_range
    from weight_mri.watermark import sign_checkpoint, verify_local

    # 1. Hybrid dense/MoE final layer (L0..L6 dense, L7 routed experts) -> MUST skip L7, NOT analyze L6!
    g = torch.Generator().manual_seed(606)
    d_model, d_mlp, vocab_sz = 32, 64, 128
    hyb_sd: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.ones(d_model),
    }
    for L in range(8):
        hyb_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        if L < 7:
            hyb_sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05
        else:
            hyb_sd[f"model.layers.{L}.mlp.experts.0.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05
    hyb_dir = tmp_path / "hybrid_moe_last"
    hyb_dir.mkdir()
    save_file(hyb_sd, str(hyb_dir / "model.safetensors"))
    (hyb_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe", "num_hidden_layers": 8}))
    src_hyb = _AutopsySource(hyb_dir)
    li_hyb, _ = analyze_last_layer_lockin(src_hyb, src_hyb, {_canonicalize_key(k): k for k in src_hyb.tensor_names})
    assert li_hyb.status == "SKIPPED"
    assert li_hyb.layer == 7
    assert "L7" in (li_hyb.skipped_reason or "")

    # 2. Gemma (1 + w) norm semantics applied even when stored weight mean >= 0.5!
    gem_sd: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.linspace(0.6, 2.5, d_model),  # mean > 0.5!
        "model.layers.0.self_attn.o_proj.weight": torch.randn(d_model, d_model, generator=g) * 0.05,
        "model.layers.0.mlp.down_proj.weight": torch.randn(d_model, d_mlp, generator=g) * 0.05,
    }
    e_eff_gem = gem_sd["lm_head.weight"] * (gem_sd["model.norm.weight"] + 1.0).unsqueeze(0)
    u_gem = e_eff_gem[10] / e_eff_gem[10].norm().clamp(min=1e-8)
    gem_sd["model.layers.0.mlp.down_proj.weight"][:, 3] = u_gem * 4.0
    gem_dir = tmp_path / "gemma_norm_hi_mean"
    gem_dir.mkdir()
    save_file(gem_sd, str(gem_dir / "model.safetensors"))
    (gem_dir / "config.json").write_text(json.dumps({"model_type": "gemma2", "num_hidden_layers": 1}))
    src_gem = _AutopsySource(gem_dir)
    li_gem, _ = analyze_last_layer_lockin(src_gem, src_gem, {_canonicalize_key(k): k for k in src_gem.tensor_names})
    assert li_gem.status == "OK" and li_gem.flagged is True and li_gem.max_pos_cos > 0.999

    # 3. Gram spectrum edge cases: 1x64 matrix and tiny 1e-9 single-column delta
    row_mat = torch.randn(1, 64, generator=g)
    sp_row = _exact_gram_spectrum(row_mat)
    assert sp_row["top1_e_pct"] == 100.0 and sp_row["stable_rank"] == 1.0
    tiny_col = torch.zeros(32, 64)
    tiny_col[:, 5] = 1e-9 * torch.ones(32)
    sp_tiny = _exact_gram_spectrum(tiny_col)
    assert abs(sp_tiny["col_top10_e_pct"] - 100.0) < 1e-4

    # 4. Short non-EOF Content-Range & impossible Content-Range MUST be rejected
    class _RespCR:
        def __init__(self, cr: str, body: bytes):
            self.status = 206
            self.headers = {"Content-Range": cr}
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n: int = -1):
            return self._body[:n] if n >= 0 else self._body

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _RespCR("bytes 0-3/100", b"1234"))
    with pytest.raises(RuntimeError, match="Short non-EOF"):
        http_range("https://example.invalid/x.bin", 0, 7, retries=0)

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _RespCR("bytes 0-3/2", b"1234"))
    with pytest.raises(RuntimeError, match="Impossible Content-Range"):
        http_range("https://example.invalid/x.bin", 0, 7, retries=0)

    # 5. --lockin-threshold nan rejected cleanly
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "autopsy-hf", str(gem_dir), "--ref", str(gem_dir), "--check-lockin", "--lockin-threshold", "nan"],
    )
    with pytest.raises(SystemExit):
        cli_main()

    # 6. Missing requested layers emit explicit coverage warnings in heal & verify
    hrep = heal_checkpoint(gem_dir, dry_run=True, layers=[0, 99])
    assert any("99" in w for w in hrep.coverage["warnings"])
    signed_dir = tmp_path / "signed_gem"
    sign_checkpoint(gem_dir, signed_dir, key="k", owner="o", layers=[0])
    vrep = verify_local(signed_dir, key="k", owner="o", layers=[0, 99])
    assert any("99" in w for w in vrep.coverage["warnings"])

    # 7. Atlas pin verification (--verify-pins --check-upstream) reports drift WITHOUT mutating dna_atlas_meta.json
    spec_mod = importlib.util.spec_from_file_location(
        "build_dna_atlas", Path(__file__).resolve().parent.parent / "scripts" / "build_dna_atlas.py"
    )
    assert spec_mod and spec_mod.loader
    bda = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(bda)
    meta_path = bda.DATA_DIR / "dna_atlas_meta.json"
    before_bytes = meta_path.read_bytes()

    class _FakeApi:
        def model_info(self, repo, revision="main"):
            return type("Info", (), {"sha": "f" * 40})()

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: _FakeApi())
    res_pins = bda.verify_atlas_pins(check_upstream=True)
    assert len(res_pins["upstream_drift"]) == res_pins["n_unique_repos"]
    assert meta_path.read_bytes() == before_bytes  # Strictly read-only!


def test_v05_p1_compare_scan_cli_coverage_and_error_boundary(tmp_path, monkeypatch, capsys) -> None:
    import sys
    import pytest
    from weight_mri import cli as cli_mod
    from weight_mri.remote import RemoteSafetensorsIndex

    sha_t = "1" * 40
    sha_r = "2" * 40
    g = torch.Generator().manual_seed(707)
    base_sd = {
        "model.norm.weight": torch.ones(32),
        "model.layers.0.input_layernorm.weight": torch.ones(32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(32, 32, generator=g) * 0.05,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(32, 32, generator=g) * 0.05,
        "lm_head.weight": torch.randn(64, 32, generator=g) * 0.05,
    }
    nan_sd = {k: v.clone() for k, v in base_sd.items()}
    nan_sd["model.layers.0.self_attn.o_proj.weight"][0, 0] = float("nan")

    # 1. Mocked remote compare-hf --layers 99: shard-header commit capture + empty sampled_layers + warning
    idx_t = RemoteSafetensorsIndex(
        repo_id="org/tgt",
        revision="main",
        prefix="",
        is_sharded=False,
        weight_map={k: "model.safetensors" for k in base_sd},
        resolved_commit=None,
    )
    idx_r = RemoteSafetensorsIndex(
        repo_id="org/ref",
        revision="main",
        prefix="",
        is_sharded=False,
        weight_map={k: "model.safetensors" for k in base_sd},
        resolved_commit=sha_r,
    )

    def _fake_open_st(repo_id, revision="main", prefix="", timeout=60):
        return idx_t if repo_id == "org/tgt" else idx_r

    def _fake_stream_st(repo_id, keys, revision="main", prefix="", index=None, timeout=120):
        src = base_sd
        if repo_id == "org/tgt" and index is not None:
            index.record_commit(sha_t, "mock-shard-header")
        out = {k: src[k] for k in keys if k in src}
        return out, 0.1, 0.01

    monkeypatch.setattr(cli_mod, "open_hf_safetensors", _fake_open_st)
    monkeypatch.setattr(cli_mod, "stream_hf_tensors", _fake_stream_st)

    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "compare-hf", "org/tgt", "--ref", "org/ref", "--layers", "99", "--json"],
    )
    cli_mod.main()
    cmp_payload = json.loads(capsys.readouterr().out)
    assert cmp_payload["resolved_commit"] == sha_t
    assert cmp_payload["target"]["resolved_commit"] == sha_t
    assert cmp_payload["ref_commits"] == {"org/ref": sha_r}
    assert cmp_payload["coverage"]["sampled_layers"] == []
    assert any("99" in w for w in cmp_payload["coverage"]["warnings"])

    # 2. compare-hf with NaN tensor emits strict JSON (no NaN) and records invalid_tensor cleanly
    def _fake_stream_nan(repo_id, keys, revision="main", prefix="", index=None, timeout=120):
        src = nan_sd if repo_id == "org/tgt" else base_sd
        out = {k: src[k] for k in keys if k in src}
        return out, 0.1, 0.01

    monkeypatch.setattr(cli_mod, "stream_hf_tensors", _fake_stream_nan)
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "compare-hf", "org/tgt", "--ref", "org/ref", "--layers", "0", "--json"],
    )
    cli_mod.main()
    raw_cmp_nan = capsys.readouterr().out
    assert "NaN" not in raw_cmp_nan
    cmp_nan = json.loads(raw_cmp_nan)
    o_rows = [r for r in cmp_nan["comparisons"]["org/ref"] if "o_proj" in r["probe"]]
    assert len(o_rows) == 1 and "invalid_tensor" in o_rows[0]
    assert "o_proj" not in cmp_nan["coverage"]["sampled_channels"]
    assert "norms" in cmp_nan["coverage"]["sampled_channels"]

    # 3. scan-hf --keys q_proj + lm_head exposes root resolved_commit + coverage with normalized channels
    monkeypatch.setattr(cli_mod, "_ensure_theta_cli", lambda: None)
    monkeypatch.setattr(cli_mod, "stream_hf_tensors", _fake_stream_st)

    class _FakeReport:
        model_name = "org/tgt"
        theta_model = "fake-theta"
        total_float_params = 3072
        num_valid_tokens = 1
        num_windows = 1
        global_recon_rel = 0.01
        global_kl_mean = 0.05
        global_kl_p95 = 0.10
        max_token_anomaly = 0.5
        anomaly_z_threshold = 2.0
        flagged_tokens: list = []
        tokens: list = []
        layers: list = []

        def top_anomalous_tokens(self, n: int):
            return []

    class _FakeScanner:
        @classmethod
        def from_pretrained(cls, *a, **kw):
            return cls()

        def scan(self, tensors, model_name="", anomaly_z_threshold=2.0):
            return _FakeReport()

    import weight_mri.scanner as scanner_mod

    monkeypatch.setattr(scanner_mod, "WeightMRIScanner", _FakeScanner)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "weight-mri",
            "scan-hf",
            "org/tgt",
            "--keys",
            "model.layers.0.self_attn.q_proj.weight",
            "lm_head.weight",
            "--json",
        ],
    )
    cli_mod.main()
    scan_payload = json.loads(capsys.readouterr().out)
    assert scan_payload["resolved_commit"] == sha_t
    assert scan_payload["coverage"]["sampled_layers"] == [0]
    assert scan_payload["coverage"]["sampled_channels"] == ["lm_head", "q_proj"]

    # 4. Operational error in --json mode returns structured JSON error + exit code 1 (no traceback)
    def _boom(*a, **kw):
        raise RuntimeError("Conflicting HF repo commit for org/tgt: expected aaaa, got bbbb")

    monkeypatch.setattr(cli_mod, "open_hf_safetensors", _boom)
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "compare-hf", "org/tgt", "--ref", "org/ref", "--json"],
    )
    with pytest.raises(SystemExit) as exc_err:
        cli_mod.main()
    assert exc_err.value.code == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert "Conflicting HF repo commit" in err_payload["error"]

    # 5. heal_hf & verify_hf MUST NOT swallow non-404 errors (like commit conflicts) into GGUF fallback
    import weight_mri.heal as heal_mod
    import weight_mri.watermark as wm_mod

    monkeypatch.setattr(heal_mod, "open_hf_safetensors", _boom)
    monkeypatch.setattr(wm_mod, "open_hf_safetensors", _boom)
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        heal_mod.heal_hf("org/tgt")
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        wm_mod.verify_hf("org/tgt", key="k", owner="o")


def test_v05_signoff_p0_regressions(tmp_path, monkeypatch, capsys) -> None:
    import importlib.util
    import struct
    import sys
    import urllib.request
    from pathlib import Path
    import pytest
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri.autopsy import autopsy_hf
    from weight_mri.dna import spectral_audit_hf
    from weight_mri.remote import (
        RemoteSafetensorsIndex,
        _CommitRedirectHandler,
        _extract_commit,
        open_hf_safetensors,
        stream_hf_tensors,
    )

    sha_a = "a" * 40
    sha_b = "b" * 40
    sha_c = "c" * 40

    # --- P0 #1a: Late SHA discovery on tensor #1 MUST pin tensor #2 to sha_a (not /resolve/main/) ---
    t1_bytes = torch.arange(16, dtype=torch.float32).numpy().tobytes()
    t2_bytes = torch.ones(16, dtype=torch.float32).numpy().tobytes()
    hdr_obj = {
        "t1": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(t1_bytes)]},
        "t2": {"dtype": "F32", "shape": [4, 4], "data_offsets": [len(t1_bytes), len(t1_bytes) + len(t2_bytes)]},
        "empty_t": {
            "dtype": "F32",
            "shape": [0, 4],
            "data_offsets": [len(t1_bytes) + len(t2_bytes), len(t1_bytes) + len(t2_bytes)],
        },
    }
    hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    shard_blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + t1_bytes + t2_bytes
    idx_blob = json.dumps({"weight_map": {k: "shard.safetensors" for k in hdr_obj}}).encode("utf-8")
    seen_urls: list[str] = []

    class _MockResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str]):
            self.status = status
            self._body = body
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n: int = -1):
            return self._body if n < 0 else self._body[:n]

    def _late_sha_urlopen(req, timeout=60):
        url = req.full_url
        seen_urls.append(url)
        if url.endswith("config.json"):
            return _MockResp(200, b"{}", {})
        if url.endswith("model.safetensors.index.json"):
            return _MockResp(200, idx_blob, {})
        if url.endswith("shard.safetensors"):
            s_str, e_str = req.get_header("Range").replace("bytes=", "").split("-")
            s, e = int(s_str), int(e_str)
            chunk = shard_blob[s : e + 1]
            hdrs = {"Content-Range": f"bytes {s}-{s + len(chunk) - 1}/{len(shard_blob)}"}
            if s >= 8 + len(hdr_bytes):
                hdrs["X-Repo-Commit"] = sha_a
            return _MockResp(206, chunk, hdrs)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _late_sha_urlopen)
    idx_late = open_hf_safetensors("org/late", revision="main")
    assert idx_late.resolved_commit is None
    tens, _, _ = stream_hf_tensors("org/late", ["t1", "t2", "empty_t"], index=idx_late)
    assert idx_late.resolved_commit == sha_a
    # P0 #3c: empty remote tensor decoded cleanly without invalid Range request
    assert tens["empty_t"].shape == (0, 4)
    shard_reqs = [u for u in seen_urls if u.endswith("shard.safetensors")]
    assert shard_reqs[-1].endswith(f"/resolve/{sha_a}/shard.safetensors")

    # --- P0 #1b: Redirect SHA A vs direct response SHA B MUST raise conflict ---
    tracker = _CommitRedirectHandler()
    tracker.commit = sha_a
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        _extract_commit(_MockResp(200, b"", {"X-Repo-Commit": sha_b}), tracker)

    # --- P0 #1c: Tokenizer SHA C vs Weight SHA A in dna-hf --spectral-only MUST raise conflict ---
    em_bytes = torch.randn(16, 4, dtype=torch.float32).numpy().tobytes()
    em_hdr = json.dumps({"lm_head.weight": {"dtype": "F32", "shape": [16, 4], "data_offsets": [0, len(em_bytes)]}}).encode("utf-8")
    em_shard = struct.pack("<Q", len(em_hdr)) + em_hdr + em_bytes
    em_idx = json.dumps({"weight_map": {"lm_head.weight": "model-00001.safetensors"}}).encode("utf-8")

    def _tok_conflict_urlopen(req, timeout=60):
        url = req.full_url
        if url.endswith("config.json"):
            return _MockResp(200, b"{}", {})
        if url.endswith("model.safetensors.index.json"):
            return _MockResp(200, em_idx, {})
        if url.endswith("vocab.json"):
            return _MockResp(200, json.dumps({"the": 0, "and": 1}).encode("utf-8"), {"X-Repo-Commit": sha_c})
        if url.endswith("tokenizer_config.json"):
            return _MockResp(200, b"{}", {"X-Repo-Commit": sha_c})
        if url.endswith("model-00001.safetensors"):
            s_str, e_str = req.get_header("Range").replace("bytes=", "").split("-")
            s, e = int(s_str), int(e_str)
            chunk = em_shard[s : e + 1]
            return _MockResp(
                206,
                chunk,
                {"Content-Range": f"bytes {s}-{s + len(chunk) - 1}/{len(em_shard)}", "X-Repo-Commit": sha_a},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _tok_conflict_urlopen)
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        spectral_audit_hf("org/tok-conflict")

    # --- P0 #1d: compare-hf --check-embed-id MUST NOT swallow commit conflicts ---
    def _embed_conflict(*a, **kw):
        raise RuntimeError(f"Conflicting HF repo commit for org/t: expected {sha_a}, got {sha_b}")

    tiny_sd = {
        "model.norm.weight": torch.ones(16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(16, 16),
        "model.embed_tokens.weight": torch.randn(8, 16),
    }
    r_idx = RemoteSafetensorsIndex("org/t", "main", "", False, {k: "m.safetensors" for k in tiny_sd}, resolved_commit=sha_a)
    monkeypatch.setattr(cli_mod, "open_hf_safetensors", lambda *a, **kw: r_idx)
    monkeypatch.setattr(cli_mod, "stream_hf_tensors", lambda repo, keys, **kw: ({k: tiny_sd[k] for k in keys if k in tiny_sd}, 0.1, 0.01))
    monkeypatch.setattr(cli_mod, "stream_hf_embed_row", _embed_conflict)
    monkeypatch.setattr(sys, "argv", ["weight-mri", "compare-hf", "org/t", "--ref", "org/r", "--layers", "0", "--check-embed-id", "1", "--json"])
    with pytest.raises(SystemExit) as exc_emb:
        cli_mod.main()
    assert exc_emb.value.code == 1
    assert "Conflicting HF repo commit" in json.loads(capsys.readouterr().out)["error"]

    # --- Local synthetic fixtures for P0 #2, #3, #4 ---
    g = torch.Generator().manual_seed(909)
    n_layers, d_model, d_mlp, vocab_sz = 4, 64, 128, 128
    base_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.ones(d_model),
    }
    for L in range(n_layers):
        base_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(d_model)
        base_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05
    vocab = {"Sorry": 1, "Here": 2, "The": 3, "def": 4, "return": 5}

    def _wdir(name: str, sd: dict[str, torch.Tensor]) -> Path:
        d = tmp_path / name
        d.mkdir()
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": n_layers}))
        (d / "vocab.json").write_text(json.dumps(vocab))
        return d

    base_dir = _wdir("p0_base", base_sd)

    # P0 #2a: Negated non-control lm_head row -> NOT UNTOUCHED / NOT NO_CHANGE_IN_SAMPLED_TENSORS
    neg_sd = {k: v.clone() for k, v in base_sd.items()}
    neg_sd["lm_head.weight"][1].neg_()
    neg_dir = _wdir("p0_neg_lm", neg_sd)
    rep_neg = autopsy_hf(neg_dir, base_dir, include_down_proj=False)
    assert rep_neg.lm_head.status == "PROBE_ROW_DELTA"
    assert not any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in rep_neg.tags)
    assert any(t.startswith("LM_HEAD_PROBE_DELTA") for t in rep_neg.tags)

    # Negated lm_head row + down_proj edit -> MUST NOT report MLP_DELTA_ONLY_IN_SAMPLE
    neg_mlp_sd = {k: v.clone() for k, v in neg_sd.items()}
    neg_mlp_sd["model.layers.1.mlp.down_proj.weight"][:, 7] *= 5.0
    neg_mlp_dir = _wdir("p0_neg_lm_mlp", neg_mlp_sd)
    rep_neg_mlp = autopsy_hf(neg_mlp_dir, base_dir, include_down_proj=True)
    assert not any(t.startswith("MLP_DELTA_ONLY_IN_SAMPLE") for t in rep_neg_mlp.tags)

    # P0 #2b: Diffuse MLP edit + 30% norm change -> DIFFUSE_MULTI_CHANNEL_DELTA
    diff_norm_sd = {k: v.clone() for k, v in base_sd.items()}
    diff_norm_sd["model.norm.weight"] *= 1.3
    for L in range(n_layers):
        diff_norm_sd[f"model.layers.{L}.mlp.down_proj.weight"] += torch.randn(d_model, d_mlp, generator=g) * 0.01
    diff_norm_dir = _wdir("p0_diff_norm_mlp", diff_norm_sd)
    rep_dn = autopsy_hf(diff_norm_dir, base_dir, include_down_proj=True)
    assert rep_dn.mlp_audit is not None
    assert rep_dn.mlp_audit.classification == "DIFFUSE_MULTI_CHANNEL_DELTA"

    # P0 #3a: Truncated target lm_head (128 -> 3 rows) -> SHAPE_MISMATCH + has_issues=True
    trunc_sd = {k: v.clone() for k, v in base_sd.items()}
    trunc_sd["lm_head.weight"] = base_sd["lm_head.weight"][:3].clone()
    trunc_dir = _wdir("p0_trunc_lm", trunc_sd)
    rep_tr = autopsy_hf(trunc_dir, base_dir, include_down_proj=False)
    assert rep_tr.has_issues is True
    assert any(t.startswith("SHAPE_MISMATCH") for t in rep_tr.issue_tags)
    assert not any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in rep_tr.tags)

    # P0 #3b: Lock-in-only non-finite down_proj[0, 0] = Inf -> exit 2 on --check-lockin --fail-on-issue
    inf_sd = {k: v.clone() for k, v in base_sd.items()}
    inf_sd[f"model.layers.{n_layers - 1}.mlp.down_proj.weight"][0, 0] = float("inf")
    inf_dir = _wdir("p0_inf_lockin", inf_sd)
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "autopsy-hf", str(inf_dir), "--ref", str(base_dir), "--check-lockin", "--fail-on-issue", "--json"],
    )
    with pytest.raises(SystemExit) as exc_li:
        cli_mod.main()
    assert exc_li.value.code == 2
    li_payload = json.loads(capsys.readouterr().out)
    assert li_payload["lockin"]["status"] == "INVALID_TENSOR"
    assert li_payload["has_issues"] is True
    assert any(t.startswith("NON_FINITE_WEIGHTS") for t in li_payload["issue_tags"])
    assert not any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in li_payload["tags"])

    # P0 #4: Mixed-format MLX (L0 genuine packed 4-bit MLX, L1 unquantized single-column edit)
    mix_sd = {k: v.clone() for k, v in base_sd.items()}
    w0 = base_sd["model.layers.0.mlp.down_proj.weight"]
    w0_g = w0.reshape(d_model, 2, 64)
    w_min = w0_g.min(dim=-1).values
    w_max = w0_g.max(dim=-1).values
    sc = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    q = torch.round((w0_g - w_min.unsqueeze(-1)) / sc.unsqueeze(-1)).clamp(0, 15).to(torch.int64)
    q_flat = q.reshape(d_model, 16, 8)
    packed = torch.zeros((d_model, 16), dtype=torch.int64)
    for b_i in range(8):
        packed |= (q_flat[:, :, b_i] & 0xF) << (4 * b_i)
    mix_sd["model.layers.0.mlp.down_proj.weight"] = packed.to(torch.uint32)
    mix_sd["model.layers.0.mlp.down_proj.scales"] = sc.to(torch.float16)
    mix_sd["model.layers.0.mlp.down_proj.biases"] = w_min.to(torch.float16)
    mix_sd["model.layers.1.mlp.down_proj.weight"][:, 9] += 0.25 * torch.ones(d_model)
    mix_dir = _wdir("p0_mixed_mlx_peak", mix_sd)
    rep_mix = autopsy_hf(mix_dir, base_dir, include_down_proj=True)
    assert rep_mix.mlp_audit is not None
    assert rep_mix.mlp_audit.peak_layer == 1
    assert rep_mix.mlp_audit.classification == "CONCENTRATED_MLP_COLUMN_EDIT"
    assert rep_mix.mlp_audit.status != "QUANTIZATION_DIFF"
    assert "MLP_QUANTIZATION_DIFF" not in rep_mix.tags

    # P0 #5: Atomic atlas update leaves old NPZ & JSON intact if meta replace fails
    spec_mod = importlib.util.spec_from_file_location(
        "build_dna_atlas", Path(__file__).resolve().parent.parent / "scripts" / "build_dna_atlas.py"
    )
    assert spec_mod and spec_mod.loader
    bda = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(bda)
    fake_data_dir = tmp_path / "atlas_atomic"
    fake_data_dir.mkdir()
    orig_npz = fake_data_dir / "dna_atlas.npz"
    orig_meta = fake_data_dir / "dna_atlas_meta.json"
    orig_npz.write_bytes(b"OLD_NPZ")
    orig_meta.write_text('{"old": true}', encoding="utf-8")
    monkeypatch.setattr(bda, "DATA_DIR", fake_data_dir)
    monkeypatch.setattr(bda, "REFERENCES", bda.REFERENCES[:1])
    monkeypatch.setattr(bda, "load_vocab_lookup", lambda *a, **kw: {f"word{i}": i for i in range(120)})
    monkeypatch.setattr(bda, "build_word_id_map", lambda v, *a, **kw: v)

    class _FakeStore:
        def __init__(self, sha):
            self.resolved_commit = None
            self._late_sha = sha
            self.config = {}

    monkeypatch.setattr(bda, "_open_source", lambda repo, revision="main": _FakeStore(sha_a))

    def _fake_load(repo, store, max_v, revision="main"):
        store.resolved_commit = store._late_sha
        return torch.ones(120, 8), torch.ones(8), "lm_head.weight", "model.norm.weight", False, 0.1

    monkeypatch.setattr(bda, "_load_prefix_and_norm", _fake_load)
    orig_replace = bda.os.replace

    def _fail_meta_replace(src, dst):
        if Path(dst).name == "dna_atlas_meta.json":
            raise OSError("Simulated disk full on JSON swap")
        return orig_replace(src, dst)

    monkeypatch.setattr(bda.os, "replace", _fail_meta_replace)
    with pytest.raises(OSError, match="Simulated disk full"):
        bda.rebuild_atlas(use_pinned=False)
    assert orig_npz.read_bytes() == b"OLD_NPZ"
    assert orig_meta.read_text(encoding="utf-8") == '{"old": true}'

    monkeypatch.setattr(bda.os, "replace", orig_replace)
    bda.rebuild_atlas(use_pinned=False)
    rebuilt_meta = json.loads(orig_meta.read_text(encoding="utf-8"))
    assert rebuilt_meta["references"][0]["base_commit"] == sha_a
    assert rebuilt_meta["references"][0]["repo_commit"] == sha_a


def test_v05_signoff_p1_regressions(tmp_path, monkeypatch, capsys) -> None:
    import gc
    import importlib.util
    import sys
    import urllib.request
    import weakref
    from pathlib import Path
    import pytest
    from safetensors.torch import save_file
    from weight_mri import autopsy as autopsy_mod
    from weight_mri import cli as cli_mod
    from weight_mri.autopsy import _AutopsySource, _canonicalize_key, analyze_last_layer_lockin, autopsy_hf
    from weight_mri.remote import RemoteSafetensorsIndex, fetch_gguf_tensor_remote

    sha_g = "9" * 40

    # --- P1 #6a: Late GGUF commit discovered on tensor #1 pins tensor #2 & updates parsed["resolved_commit"] ---
    gguf_urls: list[str] = []

    class _RespG:
        def __init__(self, body: bytes, start: int, headers: dict[str, str]):
            self.status = 206
            self._body = body
            self.headers = {"Content-Range": f"bytes {start}-{start + len(body) - 1}/1024", **headers}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n: int = -1):
            return self._body if n < 0 else self._body[:n]

    def _gguf_urlopen(req, timeout=120):
        gguf_urls.append(req.full_url)
        s = int(req.get_header("Range").replace("bytes=", "").split("-")[0])
        return _RespG(torch.ones(4, dtype=torch.float32).numpy().tobytes(), s, {"X-Repo-Commit": sha_g})

    monkeypatch.setattr(urllib.request, "urlopen", _gguf_urlopen)
    parsed = {
        "repo_id": "org/gg",
        "revision": "main",
        "filename": "m.gguf",
        "url": "https://huggingface.co/org/gg/resolve/main/m.gguf",
        "data_start": 64,
        "resolved_commit": None,
        "tensors": {
            "blk.0.attn_output.weight": ([2, 2], 0, 0),
            "blk.1.attn_output.weight": ([2, 2], 0, 16),
        },
    }
    fetch_gguf_tensor_remote(parsed, "blk.0.attn_output.weight")
    assert parsed["resolved_commit"] == sha_g
    fetch_gguf_tensor_remote(parsed, "blk.1.attn_output.weight")
    assert f"/resolve/{sha_g}/m.gguf" in gguf_urls[-1]

    # --- P1 #6b: Failed embed probe in compare-hf does NOT claim embed_tokens_row sampled ---
    tiny_sd = {
        "model.norm.weight": torch.ones(16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(16, 16),
    }
    r_idx = RemoteSafetensorsIndex("org/t", "main", "", False, {k: "m.safetensors" for k in tiny_sd}, resolved_commit=sha_g)
    monkeypatch.setattr(cli_mod, "open_hf_safetensors", lambda *a, **kw: r_idx)
    monkeypatch.setattr(cli_mod, "stream_hf_tensors", lambda repo, keys, **kw: ({k: tiny_sd[k] for k in keys if k in tiny_sd}, 0.1, 0.01))
    monkeypatch.setattr(cli_mod, "stream_hf_embed_row", lambda *a, **kw: (_ for _ in ()).throw(KeyError("missing embed")))
    monkeypatch.setattr(sys, "argv", ["weight-mri", "compare-hf", "org/t", "--ref", "org/r", "--layers", "0", "--check-embed-id", "1", "--json"])
    cli_mod.main()
    cmp_out = json.loads(capsys.readouterr().out)
    assert "embed_tokens_row" not in cmp_out["coverage"]["sampled_channels"]
    assert any("Embedding row probe failed" in w for w in cmp_out["coverage"]["warnings"])

    # --- P1 #8: 24 aligned lock-in neurons are ALL serialized (no 20-neuron truncation) + offline schema parity ---
    g = torch.Generator().manual_seed(808)
    d_model, d_mlp, vocab_sz = 32, 64, 128
    li_sd: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.ones(d_model),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(d_model, d_model, generator=g) * 0.05,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(d_model, d_model, generator=g) * 0.05,
        "model.layers.0.mlp.down_proj.weight": torch.randn(d_model, d_mlp, generator=g) * 0.05,
    }
    for j in range(24):
        u = li_sd["lm_head.weight"][j]
        li_sd["model.layers.0.mlp.down_proj.weight"][:, j] = (u / u.norm().clamp(min=1e-8)) * 5.0
    li_dir = tmp_path / "lockin_24"
    li_dir.mkdir()
    save_file(li_sd, str(li_dir / "model.safetensors"))
    (li_dir / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}))
    src_li = _AutopsySource(li_dir)
    li_res, _ = analyze_last_layer_lockin(src_li, src_li, {_canonicalize_key(k): k for k in src_li.tensor_names}, threshold=0.90)
    assert li_res.n_neurons_above_threshold == 24
    flagged_out = [n for n in li_res.top_neurons if n["max_cos"] >= 0.90]
    assert len(flagged_out) == 24

    spec_bm = importlib.util.spec_from_file_location(
        "benchmark_mlp_forensics", Path(__file__).resolve().parent.parent / "scripts" / "benchmark_mlp_forensics.py"
    )
    assert spec_bm and spec_bm.loader
    bm = importlib.util.module_from_spec(spec_bm)
    spec_bm.loader.exec_module(bm)
    off_rows = bm.run_offline_benchmark()
    assert all("fail_on_issue_exit_code" in r and "lockin_flagged_neurons" in r for r in off_rows)

    # --- P1 #10: Attention o_proj & v_proj tensors are garbage-collected BEFORE analyze_mlp_channel runs ---
    attn_refs: list[weakref.ReferenceType] = []
    orig_fetch = _AutopsySource.fetch_tensors

    def _tracking_fetch(self, keys):
        out, mb = orig_fetch(self, keys)
        for k, v in out.items():
            if "o_proj" in k or "v_proj" in k:
                attn_refs.append(weakref.ref(v))
        return out, mb

    alive_at_mlp: list[int] = []
    orig_mlp = autopsy_mod.analyze_mlp_channel

    def _checking_mlp(*a, **kw):
        gc.collect()
        alive_at_mlp.append(sum(1 for ref in attn_refs if ref() is not None))
        return orig_mlp(*a, **kw)

    monkeypatch.setattr(_AutopsySource, "fetch_tensors", _tracking_fetch)
    monkeypatch.setattr(autopsy_mod, "analyze_mlp_channel", _checking_mlp)
    autopsy_hf(li_dir, li_dir, include_down_proj=True)
    assert len(attn_refs) >= 4
    assert alive_at_mlp == [0]

    # --- P1 #11: Truncated 4-byte shard header produces structured JSON error + exit 1 (no struct.error crash) ---
    class _TruncHdrResp:
        status = 206
        headers = {"Content-Range": "bytes 0-3/4"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n: int = -1):
            return b"\x01\x02\x03\x04"

    monkeypatch.undo()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _TruncHdrResp())
    monkeypatch.setattr(sys, "argv", ["weight-mri", "compare-hf", "org/trunc", "--ref", "org/r", "--json"])
    with pytest.raises(SystemExit) as exc_tr:
        cli_mod.main()
    assert exc_tr.value.code == 1
    tr_err = json.loads(capsys.readouterr().out)
    assert "Truncated safetensors header" in tr_err["error"]


def test_v05_signoff_round2_regressions(tmp_path, monkeypatch, capsys) -> None:
    import importlib.util
    import struct
    import sys
    import urllib.request
    from pathlib import Path
    import pytest
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri.autopsy import autopsy_hf
    from weight_mri.remote import RemoteSafetensorsIndex, dequantize_mlx_affine

    g = torch.Generator().manual_seed(2026)
    n_layers, d_model, d_mlp, vocab_sz = 3, 64, 128, 128
    base_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "lm_head.weight": torch.randn(vocab_sz, d_model, generator=g) * 0.1,
        "model.norm.weight": torch.ones(d_model),
    }
    for L in range(n_layers):
        base_sd[f"model.layers.{L}.input_layernorm.weight"] = torch.ones(d_model)
        base_sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.randn(d_model, d_model, generator=g) * 0.05
        base_sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn(d_model, d_mlp, generator=g) * 0.05
    vocab = {"Sorry": 1, "Here": 2, "The": 3, "def": 4, "return": 5}

    def _wdir(name: str, sd: dict[str, torch.Tensor]) -> Path:
        d = tmp_path / name
        d.mkdir()
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": n_layers}))
        (d / "vocab.json").write_text(json.dumps(vocab))
        return d

    base_dir = _wdir("r2_base", base_sd)

    # --- Blocker #1: Valid MLX 4-bit packed lm_head [128, 8] vs exact dequantized [128, 64] MUST pass CI (exit 0) ---
    w_lm = base_sd["lm_head.weight"]
    w_g = w_lm.reshape(vocab_sz, 1, 64)
    w_min = w_g.min(dim=-1).values
    w_max = w_g.max(dim=-1).values
    sc = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    q = torch.round((w_g - w_min.unsqueeze(-1)) / sc.unsqueeze(-1)).clamp(0, 15).to(torch.int64)
    q_flat = q.reshape(vocab_sz, 8, 8)
    packed = torch.zeros((vocab_sz, 8), dtype=torch.int64)
    for b_i in range(8):
        packed |= (q_flat[:, :, b_i] & 0xF) << (4 * b_i)
    deq_lm = dequantize_mlx_affine(packed, sc.to(torch.float16), w_min.to(torch.float16), bits=4, group_size=64)

    mlx_ref_sd = {k: v.clone() for k, v in base_sd.items()}
    mlx_ref_sd["lm_head.weight"] = deq_lm.clone()
    mlx_tgt_sd = {k: v.clone() for k, v in base_sd.items()}
    mlx_tgt_sd["lm_head.weight"] = packed.to(torch.uint32)
    mlx_tgt_sd["lm_head.scales"] = sc.to(torch.float16)
    mlx_tgt_sd["lm_head.biases"] = w_min.to(torch.float16)

    mlx_ref_dir = _wdir("r2_mlx_ref", mlx_ref_sd)
    mlx_tgt_dir = _wdir("r2_mlx_tgt", mlx_tgt_sd)
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "autopsy-hf", str(mlx_tgt_dir), "--ref", str(mlx_ref_dir), "--fail-on-issue", "--json"],
    )
    cli_mod.main()
    mlx_out = json.loads(capsys.readouterr().out)
    assert mlx_out["has_issues"] is False
    assert not any(t.startswith("SHAPE_MISMATCH") for t in mlx_out["issue_tags"])

    # --- Blocker #2: Non-finite norm OR non-finite lm_head row alongside MLP edit MUST NOT emit MLP_DELTA_ONLY_IN_SAMPLE ---
    bad_norm_sd = {k: v.clone() for k, v in base_sd.items()}
    bad_norm_sd["model.norm.weight"][0] = float("nan")
    bad_norm_sd["model.layers.1.mlp.down_proj.weight"][:, 0] += 10.0
    rep_bn = autopsy_hf(_wdir("r2_bad_norm_mlp", bad_norm_sd), base_dir, include_down_proj=True)
    assert rep_bn.has_issues is True
    assert any(t.startswith("NON_FINITE_WEIGHTS") for t in rep_bn.issue_tags)
    assert not any(t.startswith("MLP_DELTA_ONLY_IN_SAMPLE") for t in rep_bn.tags)

    bad_lm_sd = {k: v.clone() for k, v in base_sd.items()}
    bad_lm_sd["lm_head.weight"][1, 0] = float("inf")
    bad_lm_sd["model.layers.1.mlp.down_proj.weight"][:, 0] += 10.0
    rep_blm = autopsy_hf(_wdir("r2_bad_lm_mlp", bad_lm_sd), base_dir, include_down_proj=True)
    assert rep_blm.has_issues is True
    assert any(t.startswith("NON_FINITE_WEIGHTS") for t in rep_blm.issue_tags)
    assert not any(t.startswith("MLP_DELTA_ONLY_IN_SAMPLE") for t in rep_blm.tags)

    # --- Blocker #3: Zero-width remote lm_head [128, 0] returns integrity exit 2 (NOT exit 1 byte range error) ---
    def _build_st_blob(sd: dict[str, torch.Tensor], zero_width_lm: bool = False) -> bytes:
        hdr: dict[str, dict] = {}
        chunks: list[bytes] = []
        off = 0
        for k, v in sd.items():
            if zero_width_lm and k == "lm_head.weight":
                hdr[k] = {"dtype": "F32", "shape": [vocab_sz, 0], "data_offsets": [off, off]}
                continue
            b = v.detach().cpu().float().numpy().tobytes()
            hdr[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
            chunks.append(b)
            off += len(b)
        hb = json.dumps(hdr).encode("utf-8")
        return struct.pack("<Q", len(hb)) + hb + b"".join(chunks)

    tgt_blob = _build_st_blob(base_sd, zero_width_lm=True)
    ref_blob = _build_st_blob(base_sd, zero_width_lm=False)
    cfg_bytes = json.dumps({"model_type": "qwen2", "num_hidden_layers": n_layers}).encode("utf-8")
    voc_bytes = json.dumps(vocab).encode("utf-8")

    class _BlobResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str]):
            self.status = status
            self._body = body
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n: int = -1):
            return self._body if n < 0 else self._body[:n]

    def _zw_urlopen(req, timeout=120):
        url = req.full_url
        blob = tgt_blob if "/org/zw-tgt/" in url else ref_blob
        if url.endswith("config.json"):
            return _BlobResp(200, cfg_bytes, {})
        if url.endswith("model.safetensors.index.json"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url.endswith("vocab.json"):
            return _BlobResp(200, voc_bytes, {})
        if url.endswith("tokenizer_config.json"):
            return _BlobResp(200, b"{}", {})
        if url.endswith("model.safetensors"):
            s_str, e_str = req.get_header("Range").replace("bytes=", "").split("-")
            s, e = int(s_str), int(e_str)
            chunk = blob[s : e + 1]
            return _BlobResp(206, chunk, {"Content-Range": f"bytes {s}-{s + len(chunk) - 1}/{len(blob)}"})
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _zw_urlopen)
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "autopsy-hf", "org/zw-tgt", "--ref", "org/zw-ref", "--check-lockin", "--fail-on-issue", "--json"],
    )
    with pytest.raises(SystemExit) as exc_zw:
        cli_mod.main()
    assert exc_zw.value.code == 2
    zw_payload = json.loads(capsys.readouterr().out)
    assert zw_payload["has_issues"] is True

    # --- Blocker #4: Atlas rebuild rejects tokenizer/weight SHA conflict AND rolls back on KeyboardInterrupt ---
    spec_mod = importlib.util.spec_from_file_location(
        "build_dna_atlas", Path(__file__).resolve().parent.parent / "scripts" / "build_dna_atlas.py"
    )
    assert spec_mod and spec_mod.loader
    bda = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(bda)

    sha_a = "a" * 40
    sha_c = "c" * 40
    fake_data_dir = tmp_path / "r2_atlas"
    fake_data_dir.mkdir()
    orig_npz = fake_data_dir / "dna_atlas.npz"
    orig_meta = fake_data_dir / "dna_atlas_meta.json"
    orig_npz.write_bytes(b"OLD_NPZ_R2")
    orig_meta.write_text('{"old_r2": true}', encoding="utf-8")
    monkeypatch.setattr(bda, "DATA_DIR", fake_data_dir)
    monkeypatch.setattr(bda, "REFERENCES", bda.REFERENCES[:1])
    monkeypatch.setattr(bda, "build_word_id_map", lambda v, *a, **kw: v)

    # 4a. Tokenizer SHA C vs Weight SHA A MUST raise Conflicting HF repo commit!
    def _open_real_idx(repo, revision="main"):
        return RemoteSafetensorsIndex(repo, revision, "", False, {"lm_head.weight": "m.safetensors"}, resolved_commit=None)

    def _fake_tok_with_sha_c(repo, revision="main", prefix="", *, expected_commit=None, index=None):
        if index is not None:
            index.record_commit(sha_c, context=f"{repo}/vocab.json")
        return {f"word{i}": i for i in range(120)}

    def _fake_load_with_sha_a(repo, store, max_v, revision="main"):
        store.record_commit(sha_a, context=f"{repo}/lm_head.weight")
        return torch.ones(120, 8), torch.ones(8), "lm_head.weight", "model.norm.weight", False, 0.1

    monkeypatch.setattr(bda, "_open_source", _open_real_idx)
    monkeypatch.setattr(bda, "load_vocab_lookup", _fake_tok_with_sha_c)
    monkeypatch.setattr(bda, "_load_prefix_and_norm", _fake_load_with_sha_a)
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        bda.rebuild_atlas(use_pinned=False)

    # 4b. SIGINT / KeyboardInterrupt right after rename #1 -> BOTH OLD; right after rename #2 -> BOTH NEW!
    import os
    import signal

    def _fake_load_matching(repo, store, max_v, revision="main"):
        store.record_commit(sha_c, context=f"{repo}/lm_head.weight")
        return torch.ones(120, 8), torch.ones(8), "lm_head.weight", "model.norm.weight", False, 0.1

    monkeypatch.setattr(bda, "_load_prefix_and_norm", _fake_load_matching)
    orig_replace = bda.os.replace

    def _sigint_after_first(src, dst):
        res = orig_replace(src, dst)
        if Path(dst).name == "dna_atlas.npz" and ".tmp." in Path(src).name:
            os.kill(os.getpid(), signal.SIGINT)
        return res

    monkeypatch.setattr(bda.os, "replace", _sigint_after_first)
    with pytest.raises(KeyboardInterrupt):
        bda.rebuild_atlas(use_pinned=False)
    assert orig_npz.read_bytes() == b"OLD_NPZ_R2"
    assert orig_meta.read_text(encoding="utf-8") == '{"old_r2": true}'

    def _sigint_after_second(src, dst):
        res = orig_replace(src, dst)
        if Path(dst).name == "dna_atlas_meta.json" and ".tmp." in Path(src).name:
            os.kill(os.getpid(), signal.SIGINT)
        return res

    monkeypatch.setattr(bda.os, "replace", _sigint_after_second)
    with pytest.raises(KeyboardInterrupt):
        bda.rebuild_atlas(use_pinned=False)
    # After rename #2 succeeds, BOTH NPZ and JSON MUST be the matching NEW generation!
    assert orig_npz.read_bytes() != b"OLD_NPZ_R2"
    new_meta = json.loads(orig_meta.read_text(encoding="utf-8"))
    assert new_meta["references"][0]["repo_commit"] == sha_c
    monkeypatch.setattr(bda.os, "replace", orig_replace)

    # --- Blocker #5: Out-of-range local --check-embed-id 128 even when ref has 129 rows -> NOT sampled ---
    local_st = base_dir / "model.safetensors"
    ref_idx = RemoteSafetensorsIndex(
        "org/ref", "main", "", False, {k: "model.safetensors" for k in base_sd}, resolved_commit=sha_a
    )
    monkeypatch.setattr(cli_mod, "open_hf_safetensors", lambda *a, **kw: ref_idx)
    monkeypatch.setattr(cli_mod, "stream_hf_tensors", lambda repo, keys, **kw: ({k: base_sd[k] for k in keys if k in base_sd}, 0.1, 0.01))
    # Ref succeeds (129 rows), while local target has 128 rows (fails!) -> MUST NOT claim embed_tokens_row sampled!
    monkeypatch.setattr(cli_mod, "stream_hf_embed_row", lambda *a, **kw: torch.ones(d_model))
    monkeypatch.setattr(
        sys,
        "argv",
        ["weight-mri", "compare-hf", str(local_st), "--ref", "org/ref", "--layers", "0", "--check-embed-id", "128", "--json"],
    )
    cli_mod.main()
    loc_cmp = json.loads(capsys.readouterr().out)
    assert "embed_tokens_row" not in loc_cmp["coverage"]["sampled_channels"]
    assert any("error" in r and "out of range" in r["error"] for r in loc_cmp["embed_probe"])
    assert any("norm" in r for r in loc_cmp["embed_probe"])
    assert any("Embedding row probe failed" in w for w in loc_cmp["coverage"]["warnings"])


def _pack_awq_gemm_4bit_fixture(
    w_out_in: torch.Tensor,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack float weight [out_f, in_f] into genuine AutoAWQ GEMM int32 (qweight, qzeros, scales)."""
    w_io = w_out_in.detach().cpu().float().numpy().T  # [in_f, out_f]
    in_f, out_f = w_io.shape
    assert in_f % group_size == 0 and out_f % 8 == 0
    n_groups = in_f // group_size
    wg = w_io.reshape(n_groups, group_size, out_f)
    w_min = wg.min(axis=1)
    w_max = wg.max(axis=1)
    scales = np.maximum((w_max - w_min) / 15.0, 1e-6).astype(np.float16)
    sc_f32 = scales.astype(np.float32)
    zeros_u4 = np.clip(np.round(-w_min / sc_f32), 0, 15).astype(np.uint32)
    q_u4 = np.clip(np.round(wg / sc_f32[:, None, :]) + zeros_u4[:, None, :], 0, 15).astype(np.uint32)
    q_u4 = q_u4.reshape(in_f, out_f)

    # AutoAWQ GEMM forward pack order: nibble at shift 4*i stores column order_map[i]
    order_map = [0, 2, 4, 6, 1, 3, 5, 7]
    qw = np.zeros((in_f, out_f // 8), dtype=np.uint32)
    qz = np.zeros((n_groups, out_f // 8), dtype=np.uint32)
    for i, col_off in enumerate(order_map):
        qw |= (q_u4[:, col_off::8] & np.uint32(0xF)) << np.uint32(4 * i)
        qz |= (zeros_u4[:, col_off::8] & np.uint32(0xF)) << np.uint32(4 * i)
    return (
        torch.from_numpy(qw.view(np.int32).copy()),
        torch.from_numpy(qz.view(np.int32).copy()),
        torch.from_numpy(scales.copy()),
    )


def test_v06_awq_gemm_pack_unpack_roundtrip_and_transparent_loader(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from weight_mri.remote import (
        dequantize_awq_gemm,
        is_awq_quantized_keys,
        open_local_safetensors,
    )

    g = torch.Generator().manual_seed(601)
    w_orig = torch.randn((64, 128), generator=g) * 0.5
    qw, qz, sc = _pack_awq_gemm_4bit_fixture(w_orig, group_size=32)
    w_deq = dequantize_awq_gemm(qw, qz, sc, group_size=32)
    assert w_deq.shape == (64, 128)
    rel_err = float((w_deq - w_orig).norm() / w_orig.norm())
    assert rel_err < 0.08

    # Confirm exact bit-level identity against re-quantized grid
    qw2, qz2, sc2 = _pack_awq_gemm_4bit_fixture(w_deq, group_size=32)
    assert float((dequantize_awq_gemm(qw2, qz2, sc2, group_size=32) - w_deq).abs().max()) < 1e-4

    # Transparent LocalSafetensorsStore unpacking & logical shape
    awq_dir = tmp_path / "awq_model"
    awq_dir.mkdir()
    (awq_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "version": "gemm"}})
    )
    save_file(
        {
            "model.layers.0.self_attn.q_proj.qweight": qw,
            "model.layers.0.self_attn.q_proj.qzeros": qz,
            "model.layers.0.self_attn.q_proj.scales": sc,
        },
        str(awq_dir / "model.safetensors"),
    )
    store = open_local_safetensors(awq_dir)
    assert store.is_awq_quantized is True
    assert is_awq_quantized_keys(store.tensor_names, store.config) is True
    assert store.get_tensor_shape("model.layers.0.self_attn.q_proj.weight") == [64, 128]
    loaded = store.load_tensors(["model.layers.0.self_attn.q_proj.weight"])
    assert torch.allclose(loaded["model.layers.0.self_attn.q_proj.weight"], w_deq, atol=1e-6)


def test_v06_layer_anatomy_blind_parent_hybrid_and_integrity(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from weight_mri.archaeology import anatomy_hf, analyze_layer_anatomy

    g = torch.Generator().manual_seed(602)
    d = 128
    # Smoothly evolving 16-layer parent norm trajectory
    base_dir = torch.randn((3, d), generator=g)
    parent_in = []
    parent_post = []
    for l in range(16):
        t = l / 15.0
        v_in = 1.0 + 0.3 * math.cos(math.pi * t) * base_dir[0] + 0.3 * math.sin(math.pi * t) * base_dir[1] + 0.02 * torch.randn(d, generator=g)
        v_post = 1.0 + 0.25 * math.cos(math.pi * t) * base_dir[2] - 0.25 * math.sin(math.pi * t) * base_dir[0] + 0.02 * torch.randn(d, generator=g)
        parent_in.append(v_in.to(torch.bfloat16))
        parent_post.append(v_post.to(torch.bfloat16))

    parent_path = tmp_path / "parent.safetensors"
    parent_sd = {}
    for l in range(16):
        parent_sd[f"model.layers.{l}.input_layernorm.weight"] = parent_in[l]
        parent_sd[f"model.layers.{l}.post_attention_layernorm.weight"] = parent_post[l]
    save_file(parent_sd, str(parent_path))

    # SOLAR-style 24-layer depth-upscaled child: parent[0..11] + parent[4..15] (+ tiny SFT noise!)
    recipe = list(range(0, 12)) + list(range(4, 16))
    child_path = tmp_path / "solar_child.safetensors"
    child_sd = {}
    for idx_l, src_l in enumerate(recipe):
        child_sd[f"model.layers.{idx_l}.input_layernorm.weight"] = (
            parent_in[src_l].float() + 0.005 * torch.randn(d, generator=g)
        ).to(torch.bfloat16)
        child_sd[f"model.layers.{idx_l}.post_attention_layernorm.weight"] = (
            parent_post[src_l].float() + 0.005 * torch.randn(d, generator=g)
        ).to(torch.bfloat16)
    save_file(child_sd, str(child_path))

    # 1. Monolithic parent -> clean
    rep_mono = anatomy_hf(str(parent_path))
    assert rep_mono.verdict == "MONOLITHIC_IN_SAMPLE"
    assert rep_mono.issue_tags == []
    assert rep_mono.cloned_bands == []

    # 2. Blind child (zero parent!) -> catches depth-upscaling, L12 seam, offset +8 band!
    rep_blind = anatomy_hf(str(child_path))
    assert rep_blind.verdict == "DEPTH_UPSCALED_OR_FRANKENMERGE"
    assert "DEPTH_UPSCALED_OR_FRANKENMERGE" in rep_blind.issue_tags
    assert any(s.layer == 12 for s in rep_blind.sharp_interior_seams)
    assert any(b.offset == 8 and b.start_a == 4 and b.start_b == 12 and b.length == 8 for b in rep_blind.cloned_bands)

    # 3. Parent-aligned child -> exact 24/24 recipe reconstruction!
    rep_vs = anatomy_hf(str(child_path), parent=str(parent_path))
    assert rep_vs.predicted_parent_layers == recipe
    assert rep_vs.recovered_recipe == "parent[0..11] + parent[4..15]"
    assert rep_vs.is_parent_recipe_spliced is True

    # 4. Hybrid Mamba/Nemotron-H layout (backbone.layers.{i}.norm.weight) + alternating block types (no false seam!)
    hyb_path = tmp_path / "hybrid.safetensors"
    alt_dir = torch.randn(d, generator=g)
    hyb_sd = {}
    for l in range(16):
        # Alternate between two distinct layer types (e.g. Mamba vs MoE/Attention) like Nemotron-3
        sign = 1.0 if (l % 2 == 0) else -1.0
        v_alt = (1.0 + 0.4 * sign * alt_dir + 0.05 * torch.randn(d, generator=g)).to(torch.bfloat16)
        hyb_sd[f"backbone.layers.{l}.norm.weight"] = v_alt
    save_file(hyb_sd, str(hyb_path))
    rep_hyb = anatomy_hf(str(hyb_path))
    assert rep_hyb.norm_keys_mode == "backbone_layer_norm"
    assert rep_hyb.verdict == "HETEROGENEOUS_HYBRID_SKIPPED"
    assert rep_hyb.sharp_interior_seams == []
    assert rep_hyb.cloned_bands == []
    assert rep_hyb.coverage["heterogeneous_layer_types_suspected"] is True

    # 5. Integrity: NaN norm -> NON_FINITE_WEIGHTS; shape mismatch -> SHAPE_MISMATCH
    bad_mat = torch.stack([v.float() for v in parent_in], dim=0)
    bad_mat[5, 0] = float("nan")
    rep_nan = analyze_layer_anatomy(list(range(16)), bad_mat)
    assert rep_nan.verdict == "NON_FINITE_WEIGHTS"
    assert "NON_FINITE_WEIGHTS" in rep_nan.issue_tags

    rep_mm = analyze_layer_anatomy(
        list(range(16)),
        torch.stack([v.float() for v in parent_in], dim=0),
        parent_indices=list(range(16)),
        parent_vectors=torch.randn((16, d // 2), generator=g),
    )
    assert rep_mm.verdict == "SHAPE_MISMATCH"
    assert any(t.startswith("SHAPE_MISMATCH") for t in rep_mm.issue_tags)


def test_v06_crystallography_laundered_4bit_fp8_sparse_coarsened_and_native(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from weight_mri.archaeology import crystal_hf

    g = torch.Generator().manual_seed(603)
    shape = (128, 256)

    # 1. Genuine BF16
    gen_p = tmp_path / "genuine_bf16.safetensors"
    save_file(
        {
            f"model.layers.{l}.self_attn.o_proj.weight": (torch.randn(shape, generator=g) * 0.05).to(torch.bfloat16)
            for l in (0, 1, 2)
        },
        str(gen_p),
    )
    r_gen = crystal_hf(str(gen_p))
    assert r_gen.verdict == "GENUINE_FLOATING_POINT"
    assert r_gen.issue_tags == []
    assert r_gen.agg_med_u32 is not None and r_gen.agg_med_u32 >= 31.0

    # 2. Laundered 4-bit re-saved as BF16
    w_q4 = []
    for _ in range(3):
        w = torch.randn(shape, generator=g) * 0.05
        wb = w.reshape(-1, 64)
        sc = wb.abs().max(dim=1, keepdim=True).values.clamp(min=1e-6) / 7.0
        q = (torch.round(wb / sc).clamp(-8, 7) * sc).reshape(shape).to(torch.bfloat16)
        w_q4.append(q)
    q4_p = tmp_path / "laundered_4bit.safetensors"
    save_file({f"model.layers.{l}.self_attn.o_proj.weight": w_q4[l] for l in range(3)}, str(q4_p))
    r_q4 = crystal_hf(str(q4_p))
    assert r_q4.verdict == "LAUNDERED_4BIT"
    assert "LAUNDERED_4BIT" in r_q4.issue_tags

    # 3. Laundered blockwise-128 FP8 (float8_e4m3fn) re-saved as BF16
    if hasattr(torch, "float8_e4m3fn"):
        fp8_sd = {}
        nat_fp8_sd = {}
        for l in range(3):
            w = torch.randn(shape, generator=g) * 0.05
            # 128x128 block scaling like DeepSeek-V3
            rb, cb = shape[0] // 128, shape[1] // 128
            wb = w.reshape(rb, 128, cb, 128)
            sc = wb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-6) / 448.0
            q_fp8 = (wb / sc).to(torch.float8_e4m3fn)
            w_deq_bf16 = (q_fp8.float() * sc).reshape(shape).to(torch.bfloat16)
            fp8_sd[f"model.layers.{l}.self_attn.o_proj.weight"] = w_deq_bf16
            nat_fp8_sd[f"model.layers.{l}.self_attn.o_proj.weight"] = q_fp8.reshape(shape)
        fp8_laundered_p = tmp_path / "laundered_fp8.safetensors"
        save_file(fp8_sd, str(fp8_laundered_p))
        r_fp8 = crystal_hf(str(fp8_laundered_p))
        assert r_fp8.verdict == "LAUNDERED_FP8_BLOCKWISE"
        assert "LAUNDERED_FP8_BLOCKWISE" in r_fp8.issue_tags

        # Native FP8 is NOT laundered
        fp8_nat_p = tmp_path / "native_fp8.safetensors"
        save_file(nat_fp8_sd, str(fp8_nat_p))
        r_nat = crystal_hf(str(fp8_nat_p))
        assert r_nat.verdict == "NATIVE_QUANTIZED"
        assert r_nat.issue_tags == []

    # 4. Sparse/pruned BF16 (50% zeros) MUST NOT false-alarm as LAUNDERED_4BIT
    sp_p = tmp_path / "sparse_bf16.safetensors"
    sp_sd = {}
    for l in range(3):
        w = (torch.randn(shape, generator=g) * 0.05).to(torch.bfloat16)
        w[torch.rand(shape, generator=g) < 0.55] = 0.0
        sp_sd[f"model.layers.{l}.self_attn.o_proj.weight"] = w
    save_file(sp_sd, str(sp_p))
    r_sp = crystal_hf(str(sp_p))
    assert r_sp.verdict == "SPARSE_OR_PRUNED_WEIGHTS"
    assert r_sp.issue_tags == []

    # 5. Native FP16 -> BF16 cast -> BF16_GRID_COARSENED_OR_AVERAGED (exit 0, not laundered!)
    coarsened_p = tmp_path / "fp16_to_bf16.safetensors"
    save_file(
        {
            f"model.layers.{l}.self_attn.o_proj.weight": (torch.randn((256, 256), generator=g) * 0.05)
            .to(torch.float16)
            .to(torch.bfloat16)
            for l in range(3)
        },
        str(coarsened_p),
    )
    r_c = crystal_hf(str(coarsened_p))
    assert r_c.verdict == "BF16_GRID_COARSENED_OR_AVERAGED"
    assert r_c.issue_tags == []
    assert r_c.agg_lsb0_pct is not None and r_c.agg_lsb0_pct >= 54.0

    # 6. NaN tensor -> NON_FINITE_WEIGHTS
    nan_p = tmp_path / "nan_bf16.safetensors"
    w_nan = (torch.randn(shape, generator=g) * 0.05).to(torch.bfloat16)
    w_nan[0, 0] = float("nan")
    save_file({"model.layers.0.self_attn.o_proj.weight": w_nan}, str(nan_p))
    r_nan = crystal_hf(str(nan_p))
    assert r_nan.verdict == "NON_FINITE_WEIGHTS"
    assert "NON_FINITE_WEIGHTS" in r_nan.issue_tags


def test_v06_awq_scale_recovery_tamper_rival_and_imatrix(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from weight_mri.archaeology import awq_audit_hf

    g = torch.Generator().manual_seed(604)
    in_f, out_f, gs = 128, 64, 32

    # Build FP16 parent with BOTH positive and negative input_layernorm weights!
    ref_dir = tmp_path / "ref_fp16"
    ref_dir.mkdir()
    ln = (torch.rand(in_f, generator=g) * 1.5 + 0.3) * torch.where(torch.rand(in_f, generator=g) < 0.2, -1.0, 1.0)
    wq = torch.randn((out_f, in_f), generator=g) * 0.2
    wk = torch.randn((out_f, in_f), generator=g) * 0.2
    wv = torch.randn((out_f, in_f), generator=g) * 0.2
    save_file(
        {
            "model.layers.0.input_layernorm.weight": ln.to(torch.float16),
            "model.layers.0.self_attn.q_proj.weight": wq.to(torch.float16),
            "model.layers.0.self_attn.k_proj.weight": wk.to(torch.float16),
            "model.layers.0.self_attn.v_proj.weight": wv.to(torch.float16),
        },
        str(ref_dir / "model.safetensors"),
    )

    # Genuine AWQ child: gamma' = gamma / s_true, W' = quantize(W * diag(s_true))
    s_true = torch.exp(torch.randn(in_f, generator=g) * 0.45).clamp(0.4, 3.0)
    awq_dir = tmp_path / "awq_clean"
    awq_dir.mkdir()
    qcfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": gs, "version": "gemm"}}
    (awq_dir / "config.json").write_text(json.dumps(qcfg))
    awq_sd: dict[str, torch.Tensor] = {"model.layers.0.input_layernorm.weight": (ln / s_true).to(torch.float16)}
    for pname, wmat in (("q_proj", wq), ("k_proj", wk), ("v_proj", wv)):
        qw, qz, sc = _pack_awq_gemm_4bit_fixture(wmat * s_true.unsqueeze(0), group_size=gs)
        awq_sd[f"model.layers.0.self_attn.{pname}.qweight"] = qw
        awq_sd[f"model.layers.0.self_attn.{pname}.qzeros"] = qz
        awq_sd[f"model.layers.0.self_attn.{pname}.scales"] = sc
    save_file(awq_sd, str(awq_dir / "model.safetensors"))

    # Synthetic llama.cpp .imatrix binary with activation variance proportional to s_true^2
    im_path = tmp_path / "test.imatrix"
    name_b = b"blk.0.attn_q.weight"
    s2 = (s_true.numpy().astype(np.float32) ** 2) * 10.0
    im_raw = struct.pack("<ii", 1, len(name_b)) + name_b + struct.pack("<ii", 10, len(s2)) + s2.tobytes()
    im_path.write_bytes(im_raw)

    rep = awq_audit_hf(str(awq_dir), str(ref_dir), layers=[0], imatrix=str(im_path))
    assert rep.verdict == "AWQ_GAUGE_VERIFIED"
    assert rep.issue_tags == []
    assert rep.mean_scale_r is not None and rep.mean_scale_r > 0.98
    assert rep.mean_drift_reduction_x is not None and rep.mean_drift_reduction_x > 3.0
    assert rep.layers[0].n_valid_channels == in_f
    assert rep.layers[0].r_log_shat_vs_imatrix_rms is not None and rep.layers[0].r_log_shat_vs_imatrix_rms > 0.99

    # Swapped argument order (float --vs awq) still works cleanly!
    rep_swap = awq_audit_hf(str(ref_dir), str(awq_dir), layers=[0])
    assert rep_swap.verdict == "AWQ_GAUGE_VERIFIED"
    assert rep_swap.coverage["awq_side"] == "reference"

    # Tampered AWQ (norms scaled by s_true, but q/k/v scrambled) -> AWQ_GAUGE_MISMATCH_OR_EDITED
    tamp_dir = tmp_path / "awq_tampered"
    tamp_dir.mkdir()
    (tamp_dir / "config.json").write_text(json.dumps(qcfg))
    tamp_sd = dict(awq_sd)
    for pname in ("q_proj", "k_proj", "v_proj"):
        qw, qz, sc = _pack_awq_gemm_4bit_fixture(torch.randn((out_f, in_f), generator=g) * 0.2, group_size=gs)
        tamp_sd[f"model.layers.0.self_attn.{pname}.qweight"] = qw
        tamp_sd[f"model.layers.0.self_attn.{pname}.qzeros"] = qz
        tamp_sd[f"model.layers.0.self_attn.{pname}.scales"] = sc
    save_file(tamp_sd, str(tamp_dir / "model.safetensors"))
    rep_tamp = awq_audit_hf(str(tamp_dir), str(ref_dir), layers=[0])
    assert rep_tamp.verdict == "AWQ_GAUGE_MISMATCH_OR_EDITED"
    assert "AWQ_GAUGE_MISMATCH_OR_EDITED" in rep_tamp.issue_tags

    # Rival AWQ vs AWQ: identical vs divergent calibration scales
    awq_div = tmp_path / "awq_divergent"
    awq_div.mkdir()
    (awq_div / "config.json").write_text(json.dumps(qcfg))
    s_other = torch.exp(torch.randn(in_f, generator=g) * 0.5).clamp(0.4, 3.0)
    div_sd = dict(awq_sd)
    div_sd["model.layers.0.input_layernorm.weight"] = (ln / s_other).to(torch.float16)
    save_file(div_sd, str(awq_div / "model.safetensors"))

    rep_same = awq_audit_hf(str(awq_dir), str(tamp_dir), layers=[0])
    assert rep_same.mode == "awq_vs_awq"
    assert rep_same.verdict == "IDENTICAL_CALIBRATION_SCALES"

    rep_diff = awq_audit_hf(str(awq_dir), str(awq_div), layers=[0])
    assert rep_diff.mode == "awq_vs_awq"
    assert rep_diff.verdict == "DIVERGENT_CALIBRATION_SCALES"


def test_v06_dead_row_chronometer_exact_decayed_independent_and_zero_pad(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from weight_mri.archaeology import chronometer_hf

    g = torch.Generator().manual_seed(605)
    vocab, d = 300, 128
    base_emb = (torch.randn((vocab, d), generator=g) * 0.04).to(torch.bfloat16)
    # Zero-pad the final 50 rows like Qwen2.5!
    base_emb[250:] = 0.0
    p_base = tmp_path / "base_emb.safetensors"
    save_file({"model.embed_tokens.weight": base_emb}, str(p_base))

    # 1. Exact frozen dead rows (e.g. DeepSeek-R1-Distill / OpenThinker)
    exact_emb = base_emb.clone()
    exact_emb[:180] = (torch.randn((180, d), generator=g) * 0.04).to(torch.bfloat16)
    p_exact = tmp_path / "exact_emb.safetensors"
    save_file({"model.embed_tokens.weight": exact_emb}, str(p_exact))
    r_ex = chronometer_hf(str(p_exact), str(p_base), tail_rows=150)
    assert r_ex.verdict == "SHARED_INIT_EXACT_FROZEN_ROWS"
    assert r_ex.n_zero_padded_rows == 50
    assert r_ex.n_exact_bit_identical_rows == 70

    # 2. Scalar AdamW decayed dead rows (g = 0.0005, like Qwen2.5-Math!)
    g_true = 0.0005
    dec_emb = (torch.randn((vocab, d), generator=g) * 0.04).to(torch.bfloat16)
    dec_emb[190:250] = (base_emb[190:250].float() * g_true).to(torch.bfloat16)
    dec_emb[250:] = 0.0
    p_dec = tmp_path / "decayed_emb.safetensors"
    save_file({"model.embed_tokens.weight": dec_emb}, str(p_dec))
    r_dec = chronometer_hf(str(p_dec), str(p_base), tail_rows=150)
    assert r_dec.verdict == "SHARED_INIT_SCALAR_DECAY_CONFIRMED"
    assert r_dec.n_attenuated_candidate_rows == 60
    assert r_dec.g_fit is not None and abs(r_dec.g_fit - g_true) / g_true < 0.01
    assert r_dec.g_rel_iqr_pct is not None and r_dec.g_rel_iqr_pct < 0.2
    assert r_dec.heldout_le2ulp_pct is not None and r_dec.heldout_le2ulp_pct >= 98.0
    assert r_dec.decay_integral is not None and abs(r_dec.decay_integral - (-math.log(g_true))) < 0.02

    # 3. Auto step-back when final tail window is 100% zero-padded
    r_step = chronometer_hf(str(p_dec), str(p_base), tail_rows=40)
    assert r_step.row_offset == 220
    assert r_step.verdict == "SHARED_INIT_SCALAR_DECAY_CONFIRMED"

    # 4. Independent init -> NO_SHARED_DEAD_ROW_FOSSIL
    ind_emb = (torch.randn((vocab, d), generator=g) * 0.04).to(torch.bfloat16)
    ind_emb[250:] = 0.0
    p_ind = tmp_path / "indep_emb.safetensors"
    save_file({"model.embed_tokens.weight": ind_emb}, str(p_ind))
    r_ind = chronometer_hf(str(p_ind), str(p_base), tail_rows=150)
    assert r_ind.verdict == "NO_SHARED_DEAD_ROW_FOSSIL"


def test_v06_cli_json_commit_pinning_and_error_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from safetensors.torch import save_file
    import weight_mri.cli as cli_mod
    import weight_mri.remote as remote_mod

    g = torch.Generator().manual_seed(606)
    # Build a 4-bit laundered BF16 local checkpoint for CLI JSON + exit 2 check
    w = torch.randn((128, 256), generator=g) * 0.05
    wb = w.reshape(-1, 64)
    sc = wb.abs().max(dim=1, keepdim=True).values.clamp(min=1e-6) / 7.0
    q4_bf16 = (torch.round(wb / sc).clamp(-8, 7) * sc).reshape(128, 256).to(torch.bfloat16)
    p_laund = tmp_path / "laundered.safetensors"
    save_file({f"model.layers.{l}.self_attn.o_proj.weight": q4_bf16.clone() for l in range(3)}, str(p_laund))

    monkeypatch.setattr(sys, "argv", ["weight-mri", "crystal-hf", str(p_laund), "--fail-on-laundered", "--json"])
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    assert exc.value.code == 2
    out_c = json.loads(capsys.readouterr().out)
    assert out_c["verdict"] == "LAUNDERED_4BIT"
    assert "LAUNDERED_4BIT" in out_c["issue_tags"]
    assert out_c["coverage"]["tensors_sampled"] == 3

    # Structured JSON error boundary (exit 1) on missing local path across all 4 commands
    for cmd in (
        ["weight-mri", "anatomy-hf", str(tmp_path / "missing.safetensors"), "--json"],
        ["weight-mri", "crystal-hf", str(tmp_path / "missing.safetensors"), "--json"],
        ["weight-mri", "awq-hf", str(tmp_path / "missing.safetensors"), "--vs", str(p_laund), "--json"],
        ["weight-mri", "chronometer-hf", str(tmp_path / "missing.safetensors"), "--vs", str(p_laund), "--json"],
    ):
        monkeypatch.setattr(sys, "argv", cmd)
        with pytest.raises(SystemExit) as err_exc:
            cli_mod.main()
        assert err_exc.value.code == 1
        err_json = json.loads(capsys.readouterr().out)
        assert "error" in err_json and err_json["command"] == cmd[1]

    # Commit-conflict rejection on stream_hf_tensor_slice_raw
    sha_a = "a" * 40
    sha_b = "b" * 40
    idx = remote_mod.RemoteSafetensorsIndex(
        repo_id="org/test",
        revision="main",
        prefix="",
        is_sharded=False,
        weight_map={"model.layers.0.self_attn.o_proj.weight": "model.safetensors"},
        single_header={
            "model.layers.0.self_attn.o_proj.weight": {
                "dtype": "BF16",
                "shape": [4, 4],
                "data_offsets": [0, 32],
            }
        },
        single_data_start=64,
        resolved_commit=sha_a,
    )
    monkeypatch.setattr(remote_mod, "_http_range_with_commit", lambda *a, **kw: (b"\x00" * 32, sha_b))
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        remote_mod.stream_hf_tensor_slice_raw("org/test", "model.layers.0.self_attn.o_proj.weight", max_rows=4, index=idx)


def test_v06_astra_audit_p0_p1_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Comprehensive offline regression coverage for all 8 P0 groups and P1 polish items from v0.6.0 audit."""
    from safetensors.torch import save, save_file
    import weight_mri.archaeology as arch_mod
    import weight_mri.cli as cli_mod
    import weight_mri.remote as remote_mod

    g = torch.Generator().manual_seed(607)

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _make_gguf(items: list[tuple[str, list[int], int, bytes]]) -> bytes:
        h = struct.pack("<4sIQQ", b"GGUF", 3, len(items), 0)
        payload = b""
        for k, dims, typ, raw in items:
            h += struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, typ, len(payload))
            payload += raw + bytes(-len(payload) % 32)
        return h + bytes(-len(h) % 32) + payload

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    # --- P0 #2 (G1, G2, E1): Local GGUF loading & SafetensorError JSON exit-1 boundary ---
    gguf_p = tmp_path / "local_ok.gguf"
    gguf_p.write_bytes(
        _make_gguf(
            [(f"blk.{i}.attn_norm.weight", [8], 0, torch.randn(8, generator=g).numpy().tobytes()) for i in range(8)]
            + [("blk.0.attn_output.weight", [64, 64], 0, torch.randn(64, 64, generator=g).numpy().tobytes())]
        )
    )
    c_g1, d_g1 = _run_cli(["anatomy-hf", str(gguf_p), "--json"])
    assert c_g1 == 0 and d_g1["n_layers"] == 8
    c_g2, d_g2 = _run_cli(["crystal-hf", str(gguf_p), "--json"])
    assert c_g2 == 0 and d_g2["verdict"] == "GENUINE_FLOATING_POINT"

    trunc_st = tmp_path / "truncated.safetensors"
    trunc_st.write_bytes(save({"model.layers.0.self_attn.o_proj.weight": torch.randn((8, 8), generator=g)})[:-1])
    for cmd in (
        ["anatomy-hf", str(trunc_st), "--json"],
        ["crystal-hf", str(trunc_st), "--json"],
        ["awq-hf", str(trunc_st), "--vs", str(trunc_st), "--json"],
        ["chronometer-hf", str(trunc_st), "--vs", str(trunc_st), "--json"],
    ):
        ec, ej = _run_cli(cmd)
        assert ec == 1 and "error" in ej

    # --- P0 #1 (H3): Commit conflict MUST NOT fall back to GGUF ---
    sha_a, sha_b = "a" * 40, "b" * 40
    monkeypatch.setattr(arch_mod, "open_hf_safetensors", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Conflicting HF repo commit")))
    monkeypatch.setattr(arch_mod, "pick_default_gguf_file", lambda *a, **kw: "fallback.gguf")
    ec_h3, ej_h3 = _run_cli(["crystal-hf", "org/conflict-test", "--json"])
    assert ec_h3 == 1 and "Conflicting HF repo commit" in ej_h3["error"]
    monkeypatch.undo()

    # --- P0 #3 (H1, H2, H4, H5): Truncated slice/GGUF & data_offsets overrun rejected ---
    x_mat = torch.randn((128, 128), generator=g)
    if hasattr(torch, "float8_e4m3fn"):
        fp8_bytes = save({"model.layers.0.self_attn.o_proj.weight": x_mat.to(torch.float8_e4m3fn)})[:-125]
        hl = struct.unpack("<Q", fp8_bytes[:8])[0]
        hdr = json.loads(fp8_bytes[8 : 8 + hl])
        idx_h1 = remote_mod.RemoteSafetensorsIndex("org/t", "main", "", False, {"model.layers.0.self_attn.o_proj.weight": "x"}, hdr, 8 + hl)
        monkeypatch.setattr(remote_mod, "_http_range_with_commit", lambda url, s, e, **kw: (fp8_bytes[s : e + 1], sha_a))
        with pytest.raises(OSError, match="Truncated safetensors slice"):
            remote_mod.stream_hf_tensor_slice_raw("org/t", "model.layers.0.self_attn.o_proj.weight", index=idx_h1)

    emb_bytes = save({"model.embed_tokens.weight": x_mat})
    hl2 = struct.unpack("<Q", emb_bytes[:8])[0]
    hdr2 = json.loads(emb_bytes[8 : 8 + hl2])
    hdr2["model.embed_tokens.weight"]["data_offsets"][1] = 64
    idx_h2 = remote_mod.RemoteSafetensorsIndex("org/t", "main", "", False, {"model.embed_tokens.weight": "x"}, hdr2, 8 + hl2)
    with pytest.raises(RuntimeError, match="exceeds declared data_offsets"):
        remote_mod.stream_hf_embed_rows("org/t", 128, key="model.embed_tokens.weight", index=idx_h2)

    g_raw = _make_gguf([("blk.0.attn_output.weight", [128, 128], 0, x_mat.numpy().tobytes())])
    g_trunc = tmp_path / "trunc.gguf"
    g_trunc.write_bytes(g_raw[:-4])
    parsed_gt = remote_mod.parse_gguf_local(g_trunc)
    with pytest.raises(OSError, match="Truncated GGUF tensor slice"):
        remote_mod.fetch_gguf_float_slice_raw(parsed_gt, "blk.0.attn_output.weight", max_rows=128)
    # H4: max_rows=1 only reads 1 row (128 * 4 = 512 bytes)
    raw_1r, dt_1r, sh_1r, _ = remote_mod.fetch_gguf_float_slice_raw(parsed_gt, "blk.0.attn_output.weight", max_rows=1)
    assert sh_1r == [1, 128] and len(raw_1r) == 512 and dt_1r == "F32"

    # --- P0 #4 & #5 (A1–A10): Anatomy integrity & incomplete/jitter/hybrid guards ---
    norm_k = lambda i: f"model.layers.{i}.input_layernorm.weight"
    m = torch.randn((20, 128), generator=g) + 1.0
    m_nan = m.clone()
    m_nan[2, 0] = float("nan")
    p_dir = _make_st("anat_parent", {norm_k(i): m[i] for i in range(20)})
    # A1: 5 layers with NaN -> NON_FINITE_WEIGHTS exit 2
    assert _run_cli(["anatomy-hf", _make_st("a1", {norm_k(i): m_nan[i] for i in range(5)}), "--fail-on-issue", "--json"])[0] == 2
    # A2: constant target vs NaN parent -> NON_FINITE_WEIGHTS exit 2
    assert _run_cli(["anatomy-hf", _make_st("a2", {norm_k(i): torch.ones(128) for i in range(20)}), "--vs", _make_st("a2p", {norm_k(i): m_nan[i] for i in range(20)}), "--fail-on-issue", "--json"])[0] == 2
    # A3/A4: single-norm 2x width -> SHAPE_MISMATCH / NON_FINITE_WEIGHTS exit 2 (never silently truncated!)
    assert _run_cli(["anatomy-hf", _make_st("a4", {norm_k(i): torch.cat([m[i], m[i]]) for i in range(20)}), "--vs", p_dir, "--fail-on-issue", "--json"])[1]["verdict"] == "SHAPE_MISMATCH"
    # A10: paired target w/ NaN in post_attention vs single parent -> NON_FINITE_WEIGHTS exit 2
    a10_sd = {**{norm_k(i): m[i] for i in range(20)}, **{f"model.layers.{i}.post_attention_layernorm.weight": m_nan[i] for i in range(20)}}
    assert _run_cli(["anatomy-hf", _make_st("a10", a10_sd), "--vs", p_dir, "--fail-on-issue", "--json"])[1]["verdict"] == "NON_FINITE_WEIGHTS"
    # A9: heterogeneous norm widths inside one checkpoint -> SHAPE_MISMATCH exit 2
    a9_sd = {norm_k(i): m[i] for i in range(20)}
    a9_sd[norm_k(2)] = torch.ones(127)
    ec_a9, d_a9 = _run_cli(["anatomy-hf", _make_st("a9", a9_sd), "--fail-on-issue", "--json"])
    assert ec_a9 == 2 and d_a9["verdict"] == "SHAPE_MISMATCH"
    # A5/A6/A7: missing input norm, missing post norm, isolated single-layer jitter -> NOT Frankenmerge!
    a5_sd = {norm_k(i): m[i] for i in range(20) if i != 9}
    assert _run_cli(["anatomy-hf", _make_st("a5", a5_sd), "--vs", p_dir, "--fail-on-issue", "--json"])[0] == 0
    a6_sd = {**{norm_k(i): m[i] for i in range(20)}, **{f"model.layers.{i}.post_attention_layernorm.weight": m[i] for i in range(20) if i != 9}}
    assert _run_cli(["anatomy-hf", _make_st("a6", a6_sd), "--vs", p_dir, "--fail-on-issue", "--json"])[0] == 0
    a7_sd = {norm_k(i): (m[3] + 0.01 * torch.randn(128, generator=g) if i == 9 else m[i]) for i in range(20)}
    assert _run_cli(["anatomy-hf", _make_st("a7", a7_sd), "--vs", p_dir, "--fail-on-issue", "--json"])[0] == 0
    # A8: 3-family periodic alternating hybrid -> HETEROGENEOUS_HYBRID_SKIPPED exit 0; while [m, m] clone -> exit 2!
    hyb3 = 1.0 + torch.randn((3, 128), generator=g)[torch.arange(24) % 3] * 0.3 + torch.randn((24, 128), generator=g) * 0.01
    ec_a8, d_a8 = _run_cli(["anatomy-hf", _make_st("a8", {f"backbone.layers.{i}.norm.weight": hyb3[i] for i in range(24)}), "--fail-on-issue", "--json"])
    assert ec_a8 == 0 and d_a8["verdict"] == "HETEROGENEOUS_HYBRID_SKIPPED" and d_a8["cloned_bands"] == []
    m_clone = torch.cat([m, m], dim=0)
    ec_cl, d_cl = _run_cli(["anatomy-hf", _make_st("aclone", {norm_k(i): m_clone[i] for i in range(40)}), "--fail-on-issue", "--json"])
    assert ec_cl == 2 and d_cl["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE"

    # --- P0 #7 + P1 (C1–C8, H6): Crystallography integrity, mixed storage, pruning & max_rows ---
    if hasattr(torch, "float8_e4m3fn"):
        c1_d = _make_st("c1", {"model.layers.0.self_attn.o_proj.weight": torch.full((128, 128), float("nan")).to(torch.float8_e4m3fn)})
        assert _run_cli(["crystal-hf", c1_d, "--fail-on-laundered", "--json"])[0] == 2
    assert _run_cli(["crystal-hf", _make_st("c2e", {"model.layers.0.self_attn.o_proj.weight": torch.empty((0, 16))}), "--fail-on-laundered", "--json"])[0] == 2
    assert _run_cli(["crystal-hf", _make_st("c2s", {"model.layers.0.self_attn.o_proj.weight": torch.ones((2, 2))}), "--fail-on-laundered", "--json"])[1]["verdict"] == "INSUFFICIENT_SAMPLES"
    # C3: 1 laundered + 2 clean -> LAUNDERED_4BIT exit 2
    q4_fake = (torch.arange(128 * 128) % 16).view(128, 128).bfloat16()
    c3_d = _make_st("c3", {"model.layers.0.self_attn.o_proj.weight": q4_fake, "model.layers.1.self_attn.o_proj.weight": x_mat, "model.layers.2.self_attn.o_proj.weight": x_mat.half()})
    assert _run_cli(["crystal-hf", c3_d, "--fail-on-laundered", "--json"])[0] == 2
    # C4: --max-rows 1 strictly honored
    assert _run_cli(["crystal-hf", _make_st("c4", {"model.layers.0.self_attn.o_proj.weight": x_mat}), "--max-rows", "1", "--json"])[1]["tensors"][0]["slice_shape"] == [1, 128]
    # C5: constant F32 -> CONSTANT_OR_DEGENERATE exit 0; C8: 19.53% structured pruning -> GENUINE_FLOATING_POINT exit 0
    assert _run_cli(["crystal-hf", _make_st("c5", {"model.layers.0.self_attn.o_proj.weight": torch.ones((128, 128))}), "--fail-on-laundered", "--json"])[1]["verdict"] == "CONSTANT_OR_DEGENERATE"
    sp19 = x_mat.clone()
    sp19.reshape(-1, 32)[:320, :10] = 0.0
    assert _run_cli(["crystal-hf", _make_st("c8", {"model.layers.0.self_attn.o_proj.weight": sp19}), "--fail-on-laundered", "--json"])[1]["verdict"] == "GENUINE_FLOATING_POINT"
    # C7 & H6: mixed MLX / GGUF with NaN floating layer -> NON_FINITE_WEIGHTS exit 2
    c7_d = _make_st("c7", {"model.layers.0.self_attn.o_proj.weight": x_mat * float("nan"), "z.weight": torch.zeros((4, 4), dtype=torch.int32), "z.scales": torch.ones((4, 1)), "z.biases": torch.ones((4, 1))})
    assert _run_cli(["crystal-hf", c7_d, "--layers", "0", "--fail-on-laundered", "--json"])[0] == 2
    h6_g = tmp_path / "h6_mixed.gguf"
    h6_g.write_bytes(_make_gguf([("blk.0.attn_output.weight", [128, 128], 0, (x_mat * float("nan")).numpy().tobytes()), ("blk.1.attn_output.weight", [32, 1], 8, bytes(34))]))
    assert _run_cli(["crystal-hf", str(h6_g), "--fail-on-laundered", "--json"])[0] == 2

    # --- P0 #6 + P1 (W1–W13): AWQ format/sign/missing/rival/imatrix checks ---
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    w_ref = (1.0 / scale_v).expand(8, -1)

    def _awq_sd(ln_v: torch.Tensor, projs: str = "qkv", layer: int = 0) -> dict[str, torch.Tensor]:
        out = {f"model.layers.{layer}.input_layernorm.weight": ln_v}
        for p_ch in projs:
            b = f"model.layers.{layer}.self_attn.{p_ch}_proj."
            out.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
        return out

    def _flt_sd(ln_v: torch.Tensor, w_v: torch.Tensor, layer: int = 0) -> dict[str, torch.Tensor]:
        return {f"model.layers.{layer}.input_layernorm.weight": ln_v, **{f"model.layers.{layer}.self_attn.{p_ch}_proj.weight": w_v for p_ch in "qkv"}}

    flt_p = _make_st("w_flt", _flt_sd(ones_v, w_ref))
    awq_ok = _make_st("w_ok", _awq_sd(1.0 / scale_v), awq_cfg)
    # W1: flat norms + 200% drift -> exit 2
    assert _run_cli(["awq-hf", _make_st("w1", _awq_sd(ones_v), awq_cfg), "--vs", _make_st("w1p", _flt_sd(ones_v, -torch.ones_like(w_ref))), "--fail-on-issue", "--json"])[0] == 2
    # W2: missing k/v -> INCOMPLETE_AWQ_PROJECTIONS exit 2
    assert _run_cli(["awq-hf", _make_st("w2", _awq_sd(1.0 / scale_v, "q"), awq_cfg), "--vs", flt_p, "--fail-on-issue", "--json"])[0] == 2
    # W3/W4: sign flips (half or full second layer) -> exit 2
    s_half = (1.0 / scale_v).clone()
    s_half[:64] *= -1.0
    assert _run_cli(["awq-hf", _make_st("w3", _awq_sd(s_half), awq_cfg), "--vs", flt_p, "--fail-on-issue", "--json"])[0] == 2
    assert _run_cli(["awq-hf", _make_st("w4", {**_awq_sd(1.0 / scale_v, layer=0), **_awq_sd(-ones_v, layer=1)}, awq_cfg), "--vs", _make_st("w4p", {**_flt_sd(ones_v, w_ref, 0), **_flt_sd(ones_v, -w_ref, 1)}), "--fail-on-issue", "--json"])[0] == 2
    # W5/W6/W7: float-vs-float, explicit GPTQ, unsupported 8-bit/GEMV -> exit 1
    assert _run_cli(["awq-hf", _make_st("w5", _flt_sd(1.0 / scale_v, torch.ones_like(w_ref))), "--vs", flt_p, "--json"])[0] == 1
    assert _run_cli(["awq-hf", _make_st("w6", _awq_sd(1.0 / scale_v), {"quantization_config": {"quant_method": "gptq"}}), "--vs", flt_p, "--json"])[0] == 1
    assert _run_cli(["awq-hf", _make_st("w7", _awq_sd(1.0 / scale_v), {"quantization_config": {**awq_cfg["quantization_config"], "version": "gemv"}}), "--vs", awq_ok, "--json"])[0] == 1
    # W9: rival AWQ with 100/128 zeroed channels -> DIVERGENT_CALIBRATION_SCALES
    s_zero = (1.0 / scale_v).clone()
    s_zero[:100] = 0.0
    assert _run_cli(["awq-hf", awq_ok, "--vs", _make_st("w9", _awq_sd(s_zero), awq_cfg), "--json"])[1]["verdict"] == "DIVERGENT_CALIBRATION_SCALES"
    # W11: float or 0-dim packed AWQ rejected
    with pytest.raises(ValueError):
        remote_mod.dequantize_awq_gemm(torch.zeros((16, 1)), torch.zeros((1, 1)), torch.ones((1, 8)))
    with pytest.raises(ValueError):
        remote_mod.dequantize_awq_gemm(torch.zeros((0, 1), dtype=torch.int32), torch.zeros((1, 1), dtype=torch.int32), torch.ones((1, 8)))
    # W12/W13: bad imatrix rejected; valid remote imatrix records imatrix_commit & streamed_mb
    name_b = b"blk.0.attn_q.weight"
    bad_im = struct.pack("<ii", 1, len(name_b)) + name_b + struct.pack("<ii", -1, 128) + struct.pack("<128f", *([1.0] * 128))
    with pytest.raises(ValueError, match="ncall"):
        arch_mod.parse_imatrix_bytes(bad_im)
    good_im = struct.pack("<ii", 1, len(name_b)) + name_b + struct.pack("<ii", 10, 128) + (scale_v.numpy().astype(np.float32) ** 2).tobytes()
    monkeypatch.setattr(remote_mod, "_http_get_with_commit", lambda *a, **kw: (good_im, "c" * 40))
    ec_w13, d_w13 = _run_cli(["awq-hf", awq_ok, "--vs", flt_p, "--imatrix", "https://huggingface.co/org/im/resolve/main/t.imatrix", "--json"])
    assert ec_w13 == 0 and d_w13["imatrix_commit"] == "c" * 40 and d_w13["coverage"]["imatrix_loaded"] is True

    # --- P0 #8 + P1 (D1–D6, V1): Chronometer growth, bit-equality, NaN step-back, GGUF, subnormals, version ---
    emb_k = "model.embed_tokens.weight"
    p_emb = _make_st("d_p", {emb_k: x_mat})
    assert _run_cli(["chronometer-hf", _make_st("d1", {emb_k: x_mat * 2.0}), "--vs", p_emb, "--json"])[1]["verdict"] == "SHARED_INIT_SCALAR_SCALED"
    assert _run_cli(["chronometer-hf", _make_st("d2", {emb_k: x_mat * 1.00001}), "--vs", p_emb, "--json"])[1]["verdict"] == "SHARED_INIT_SCALAR_SCALED"
    xt_nan = x_mat.clone()
    xt_nan[90, 0] = float("nan")
    p_z = _make_st("d3p", {emb_k: torch.cat([x_mat[:64], torch.zeros_like(x_mat[:64])])})
    assert _run_cli(["chronometer-hf", _make_st("d3", {emb_k: xt_nan}), "--vs", p_z, "--tail-rows", "64", "--fail-on-issue", "--json"])[0] == 2
    xa, xb = x_mat.bfloat16(), x_mat.bfloat16()
    xa[:, 0], xb[:, 0] = 0.0, -0.0
    assert _run_cli(["chronometer-hf", _make_st("d4a", {emb_k: xa}), "--vs", _make_st("d4b", {emb_k: xb}), "--json"])[1]["verdict"] != "SHARED_INIT_EXACT_FROZEN_ROWS"
    assert _run_cli(["chronometer-hf", str(gguf_p), "--vs", str(gguf_p), "--json"])[0] == 1
    sub_d = _make_st("d6", {emb_k: torch.full((32, 16), 2.0**-133)})
    assert _run_cli(["chronometer-hf", sub_d, "--vs", sub_d, "--json"])[1]["n_zero_padded_rows"] == 0
    monkeypatch.setattr(cli_mod.importlib.metadata, "version", lambda _: (_ for _ in ()).throw(cli_mod.importlib.metadata.PackageNotFoundError))
    assert cli_mod._package_version() == "0.6.0-dev"


def test_v06_astra_round2_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline regression tests for every Round 2 finding (A11-A14, W14-W16, C9-C10, D7)."""
    from safetensors.torch import save_file
    import weight_mri.cli as cli_mod

    g = torch.Generator().manual_seed(608)

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _make_gguf(items: list[tuple[str, list[int], int, bytes]]) -> bytes:
        h = struct.pack("<4sIQQ", b"GGUF", 3, len(items), 0)
        payload = b""
        for k, dims, typ, raw in items:
            h += struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, typ, len(payload))
            payload += raw + bytes(-len(payload) % 32)
        return h + bytes(-len(h) % 32) + payload

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    norm_k = lambda i: f"model.layers.{i}.input_layernorm.weight"
    post_k = lambda i: f"model.layers.{i}.post_attention_layernorm.weight"
    m = torch.randn((20, 128), generator=g) + 1.0
    m_nan = m.clone()
    m_nan[9, 0] = float("nan")
    full_dir = _make_st("r2_full", {norm_k(i): m[i] for i in range(20)})

    # A11: missing layer 9 in PARENT of identical 20-layer target -> MONOLITHIC_IN_SAMPLE exit 0 (symmetric!)
    parent_gap = _make_st("r2_pgap", {norm_k(i): m[i] for i in range(20) if i != 9})
    ec_a11, d_a11 = _run_cli(["anatomy-hf", full_dir, "--vs", parent_gap, "--fail-on-issue", "--json"])
    assert ec_a11 == 0 and d_a11["verdict"] == "MONOLITHIC_IN_SAMPLE"

    # A12: missing input_layernorm at layer 9 with orphaned NaN post_attention_layernorm at layer 9 -> NON_FINITE_WEIGHTS exit 2
    orphan_sd = {**{norm_k(i): m[i] for i in range(20) if i != 9}, **{post_k(i): m_nan[i] for i in range(20)}}
    ec_a12, d_a12 = _run_cli(["anatomy-hf", _make_st("r2_orphan", orphan_sd), "--vs", full_dir, "--fail-on-issue", "--json"])
    assert ec_a12 == 2 and d_a12["verdict"] == "NON_FINITE_WEIGHTS"

    # A13a: uneven paired norms (127 + 129 = 256) -> SHAPE_MISMATCH exit 2
    uneven_sd = {**{norm_k(i): m[i] for i in range(20)}, **{post_k(i): m[i] for i in range(20)}}
    uneven_sd[norm_k(3)] = torch.ones(127)
    uneven_sd[post_k(3)] = torch.ones(129)
    ec_a13a, d_a13a = _run_cli(["anatomy-hf", _make_st("r2_uneven", uneven_sd), "--vs", full_dir, "--fail-on-issue", "--json"])
    assert ec_a13a == 2 and d_a13a["verdict"] == "SHAPE_MISMATCH"

    # A13b: paired 64+64 target vs single 128 parent -> SHAPE_MISMATCH exit 2
    half_sd = {**{norm_k(i): m[i, :64] for i in range(20)}, **{post_k(i): m[i, 64:] for i in range(20)}}
    ec_a13b, d_a13b = _run_cli(["anatomy-hf", _make_st("r2_halfpair", half_sd), "--vs", full_dir, "--fail-on-issue", "--json"])
    assert ec_a13b == 2 and d_a13b["verdict"] == "SHAPE_MISMATCH"

    # A14: exact 4-layer block repeated twice ([B4, B4], 8L) -> DEPTH_UPSCALED_OR_FRANKENMERGE exit 2
    b4 = torch.randn((4, 128), generator=g) + 1.0
    b8 = torch.cat([b4, b4], dim=0)
    ec_a14, d_a14 = _run_cli(["anatomy-hf", _make_st("r2_b4x2", {norm_k(i): b8[i] for i in range(8)}), "--fail-on-issue", "--json"])
    assert ec_a14 == 2 and d_a14["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE"

    # W14: purely floating-point checkpoint carrying stale AWQ config -> rejected (exit 1) against float AND rival AWQ
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    w_ref = (1.0 / scale_v).expand(8, -1)
    flt_parent = _make_st("r2_flt_p", {norm_k(0): ones_v, **{f"model.layers.0.self_attn.{c}_proj.weight": w_ref for c in "qkv"}})
    stale_awq = _make_st("r2_stale_awq", {norm_k(0): 1.0 / scale_v, **{f"model.layers.0.self_attn.{c}_proj.weight": torch.ones_like(w_ref) for c in "qkv"}}, awq_cfg)
    real_awq_sd = {norm_k(0): 1.0 / scale_v}
    for c in "qkv":
        b = f"model.layers.0.self_attn.{c}_proj."
        real_awq_sd.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
    real_awq = _make_st("r2_real_awq", real_awq_sd, awq_cfg)
    assert _run_cli(["awq-hf", stale_awq, "--vs", flt_parent, "--fail-on-issue", "--json"])[0] == 1
    ec_w14r, d_w14r = _run_cli(["awq-hf", stale_awq, "--vs", real_awq, "--fail-on-issue", "--json"])
    assert ec_w14r == 0 and d_w14r["mode"] == "awq_vs_float" and d_w14r["coverage"]["target_is_awq"] is False and d_w14r["verdict"] == "NO_AWQ_GAUGE_SCALING"

    # W15: all 3 projections missing on parent OR AWQ side -> INCOMPLETE_AWQ_PROJECTIONS exit 2; GPTQ vs AWQ -> exit 1
    noproj_parent = _make_st("r2_noproj_p", {norm_k(0): ones_v})
    ec_w15, d_w15 = _run_cli(["awq-hf", real_awq, "--vs", noproj_parent, "--fail-on-issue", "--json"])
    assert ec_w15 == 2 and d_w15["verdict"] == "INCOMPLETE_AWQ_PROJECTIONS"
    noproj_awq = _make_st("r2_noproj_a", {norm_k(0): 1.0 / scale_v, "model.layers.1.mlp.down_proj.qweight": qw, "model.layers.1.mlp.down_proj.qzeros": qz, "model.layers.1.mlp.down_proj.scales": sc}, awq_cfg)
    ec_w15b, d_w15b = _run_cli(["awq-hf", noproj_awq, "--vs", flt_parent, "--fail-on-issue", "--json"])
    assert ec_w15b == 2 and d_w15b["verdict"] == "INCOMPLETE_AWQ_PROJECTIONS"
    gptq_dir = _make_st("r2_gptq", real_awq_sd, {"quantization_config": {"quant_method": "gptq"}})
    assert _run_cli(["awq-hf", gptq_dir, "--vs", real_awq, "--fail-on-issue", "--json"])[0] == 1

    # W16: single tiny (1e-5) opposite-sign channel -> AWQ_GAUGE_MISMATCH_OR_EDITED exit 2
    tiny_ref_ln = ones_v.clone()
    tiny_ref_ln[0] = 1e-5
    tiny_awq_ln = (1.0 / scale_v).clone()
    tiny_awq_ln[0] = -1e-5
    tiny_p = _make_st("r2_tiny_p", {norm_k(0): tiny_ref_ln, **{f"model.layers.0.self_attn.{c}_proj.weight": w_ref for c in "qkv"}})
    tiny_awq_sd = dict(real_awq_sd)
    tiny_awq_sd[norm_k(0)] = tiny_awq_ln
    ec_w16, d_w16 = _run_cli(["awq-hf", _make_st("r2_tiny_a", tiny_awq_sd, awq_cfg), "--vs", tiny_p, "--fail-on-issue", "--json"])
    assert ec_w16 == 2 and d_w16["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"

    # C9: 12.5% leading zeros (4096 zeros) followed by 16-value BF16 lattice -> LAUNDERED_4BIT exit 2
    lat16 = (torch.arange(256 * 128) % 16 + 1).view(256, 128).bfloat16()
    lat16[:32, :] = 0.0
    ec_c9, d_c9 = _run_cli(["crystal-hf", _make_st("r2_c9", {"model.layers.0.self_attn.o_proj.weight": lat16}), "--fail-on-laundered", "--json"])
    assert ec_c9 == 2 and d_c9["verdict"] == "LAUNDERED_4BIT"

    # C10: zero-row AND zero-col floating GGUF both return EMPTY_TENSOR exit 2
    for tag, dims in (("zr", [16, 0]), ("zc", [0, 16])):
        gp = tmp_path / f"r2_{tag}.gguf"
        gp.write_bytes(_make_gguf([("blk.0.attn_output.weight", dims, 0, b"")]))
        ec_c10, d_c10 = _run_cli(["crystal-hf", str(gp), "--fail-on-laundered", "--json"])
        assert ec_c10 == 2 and d_c10["verdict"] == "EMPTY_TENSOR"

    # D7: distinct float64 rows (1.0 vs 1.0 + 2^-40) MUST NOT report SHARED_INIT_EXACT_FROZEN_ROWS
    emb_k = "model.embed_tokens.weight"
    f64_a = torch.ones((32, 16), dtype=torch.float64)
    f64_b = torch.full((32, 16), 1.0 + 2.0**-40, dtype=torch.float64)
    ec_d7, d_d7 = _run_cli(["chronometer-hf", _make_st("r2_f64a", {emb_k: f64_a}), "--vs", _make_st("r2_f64b", {emb_k: f64_b}), "--json"])
    assert ec_d7 == 0 and d_d7["verdict"] != "SHARED_INIT_EXACT_FROZEN_ROWS" and d_d7["n_exact_bit_identical_rows"] == 0


def test_v06_astra_round3_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline regression tests for every Round 3 finding (A15-A16, C11, W17-W20, D8)."""
    from safetensors.torch import save_file
    import weight_mri.cli as cli_mod

    g = torch.Generator().manual_seed(608)

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    norm_k = lambda i: f"model.layers.{i}.input_layernorm.weight"

    # A15: 32x128 norms with 4 interior layers omitted from parent (4, 10, 15, 24) -> symmetric MONOLITHIC_IN_SAMPLE exit 0
    m32 = torch.randn((32, 128), generator=g) + 1.0
    full32 = _make_st("r3_full32", {norm_k(i): m32[i] for i in range(32)})
    gap4 = _make_st("r3_gap4", {norm_k(i): m32[i] for i in range(32) if i not in (4, 10, 15, 24)})
    ec_a15f, d_a15f = _run_cli(["anatomy-hf", full32, "--vs", gap4, "--fail-on-issue", "--json"])
    ec_a15r, d_a15r = _run_cli(["anatomy-hf", gap4, "--vs", full32, "--fail-on-issue", "--json"])
    assert ec_a15f == 0 and d_a15f["verdict"] == "MONOLITHIC_IN_SAMPLE"
    assert ec_a15r == 0 and d_a15r["verdict"] == "MONOLITHIC_IN_SAMPLE"

    # A16: zero-width target norms against nonempty parent norms -> SHAPE_MISMATCH exit 2 symmetrically
    zw = _make_st("r3_zw", {norm_k(i): torch.empty((0,), dtype=torch.float32) for i in range(20)})
    ne = _make_st("r3_ne", {norm_k(i): m32[i] for i in range(20)})
    ec_a16f, d_a16f = _run_cli(["anatomy-hf", zw, "--vs", ne, "--fail-on-issue", "--json"])
    ec_a16r, d_a16r = _run_cli(["anatomy-hf", ne, "--vs", zw, "--fail-on-issue", "--json"])
    assert ec_a16f == 2 and d_a16f["verdict"] == "SHAPE_MISMATCH"
    assert ec_a16r == 2 and d_a16r["verdict"] == "SHAPE_MISMATCH"

    # C11: realistic [256, 4096] BF16 with first 32 rows zero (12.5% = 131,072 zeros!) + 16-value lattice -> LAUNDERED_4BIT exit 2
    lat_wide = (torch.arange(256 * 4096) % 16 + 1).view(256, 4096).bfloat16()
    lat_wide[:32, :] = 0.0
    ec_c11, d_c11 = _run_cli(["crystal-hf", _make_st("r3_c11", {"model.layers.0.self_attn.o_proj.weight": lat_wide}), "--fail-on-laundered", "--json"])
    assert ec_c11 == 2 and d_c11["verdict"] == "LAUNDERED_4BIT"

    # W17: undoing norm scales MUST affirmatively match & improve drift (identical weights AND correlated-worsening BOTH fail exit 2)
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    real_awq_sd = {norm_k(0): 1.0 / scale_v}
    for c in "qkv":
        b = f"model.layers.0.self_attn.{c}_proj."
        real_awq_sd.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
    real_awq = _make_st("r3_real_awq", real_awq_sd, awq_cfg)
    # W17a: identical Q/K/V weights (W_t == W_r == 1.0) while norm has ratios 1..1.5 -> drift worsens 0% -> 21.19%, r=None -> exit 2
    ident_p = _make_st("r3_w17a_p", {norm_k(0): ones_v, **{f"model.layers.0.self_attn.{c}_proj.weight": torch.ones((8, 128)) for c in "qkv"}})
    ec_w17a, d_w17a = _run_cli(["awq-hf", real_awq, "--vs", ident_p, "--fail-on-issue", "--json"])
    assert ec_w17a == 2 and d_w17a["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"
    # W17b: correlated partial scale (s_tilde = 1 + 0.1*(s_hat - 1), r=1.0) -> drift worsens ~2.9% -> ~18.9% -> exit 2
    w_corr = (1.0 / (1.0 + 0.1 * (scale_v - 1.0))).expand(8, -1)
    corr_p = _make_st("r3_w17b_p", {norm_k(0): ones_v, **{f"model.layers.0.self_attn.{c}_proj.weight": w_corr for c in "qkv"}})
    ec_w17b, d_w17b = _run_cli(["awq-hf", real_awq, "--vs", corr_p, "--fail-on-issue", "--json"])
    assert ec_w17b == 2 and d_w17b["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"

    # W18: floating-point packed qweight/qzeros rejected in BOTH rival awq_vs_awq AND awq_vs_float (exit 1)
    bad_awq_sd = {norm_k(0): 1.0 / scale_v}
    for c in "qkv":
        b = f"model.layers.0.self_attn.{c}_proj."
        bad_awq_sd.update({b + "qweight": qw.float(), b + "qzeros": qz.float(), b + "scales": sc})
    bad_awq = _make_st("r3_bad_awq", bad_awq_sd, awq_cfg)
    assert _run_cli(["awq-hf", bad_awq, "--vs", real_awq, "--fail-on-issue", "--json"])[0] == 1
    assert _run_cli(["awq-hf", bad_awq, "--vs", ident_p, "--fail-on-issue", "--json"])[0] == 1

    # W19: GPTQ with disjoint layers OR empty --layers AND MLX affine rejected UP FRONT with exit 1 (never INSUFFICIENT_LAYERS exit 0)
    gptq_disjoint = _make_st("r3_gptq_disj", {norm_k(5): ones_v, "model.layers.5.self_attn.q_proj.qweight": qw, "model.layers.5.self_attn.q_proj.qzeros": qz, "model.layers.5.self_attn.q_proj.scales": sc}, {"quantization_config": {"quant_method": "gptq"}})
    assert _run_cli(["awq-hf", gptq_disjoint, "--vs", real_awq, "--json"])[0] == 1
    gptq_same = _make_st("r3_gptq_same", real_awq_sd, {"quantization_config": {"quant_method": "gptq"}})
    assert _run_cli(["awq-hf", gptq_same, "--vs", real_awq, "--layers", "99", "--json"])[0] == 1
    mlx_dir = _make_st("r3_mlx", {norm_k(0): ones_v, "model.layers.0.self_attn.q_proj.weight": torch.zeros((8, 16), dtype=torch.int32), "model.layers.0.self_attn.q_proj.scales": torch.ones((8, 2)), "model.layers.0.self_attn.q_proj.biases": torch.zeros((8, 2))})
    assert _run_cli(["awq-hf", real_awq, "--vs", mlx_dir, "--json"])[0] == 1

    # W20: single zeroed norm channel in awq_vs_float -> AWQ_GAUGE_MISMATCH_OR_EDITED exit 2; rival 1e-5 vs 0.0 -> DIVERGENT_CALIBRATION_SCALES
    w_ref = (1.0 / scale_v).expand(8, -1)
    flt_parent = _make_st("r3_flt_p", {norm_k(0): ones_v, **{f"model.layers.0.self_attn.{c}_proj.weight": w_ref for c in "qkv"}})
    z1_ln = (1.0 / scale_v).clone()
    z1_ln[0] = 0.0
    z1_awq = _make_st("r3_z1_awq", {**real_awq_sd, norm_k(0): z1_ln}, awq_cfg)
    ec_w20a, d_w20a = _run_cli(["awq-hf", z1_awq, "--vs", flt_parent, "--fail-on-issue", "--json"])
    assert ec_w20a == 2 and d_w20a["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"
    tiny_ln = (1.0 / scale_v).clone()
    tiny_ln[0] = 1e-5
    tiny_awq = _make_st("r3_tiny_awq", {**real_awq_sd, norm_k(0): tiny_ln}, awq_cfg)
    ec_w20b, d_w20b = _run_cli(["awq-hf", tiny_awq, "--vs", z1_awq, "--json"])
    assert ec_w20b == 0 and d_w20b["verdict"] == "DIVERGENT_CALIBRATION_SCALES"

    # D8: numerically identical F32 vs F64 rows MUST NOT report SHARED_INIT_EXACT_FROZEN_ROWS or bit-identical rows
    emb_k = "model.embed_tokens.weight"
    f32_e = _make_st("r3_f32", {emb_k: torch.ones((32, 16), dtype=torch.float32)})
    f64_e = _make_st("r3_f64", {emb_k: torch.ones((32, 16), dtype=torch.float64)})
    ec_d8, d_d8 = _run_cli(["chronometer-hf", f32_e, "--vs", f64_e, "--json"])
    assert ec_d8 == 0 and d_d8["verdict"] != "SHARED_INIT_EXACT_FROZEN_ROWS" and d_d8["n_exact_bit_identical_rows"] == 0
    assert d_d8["coverage"]["target_dtype"] == "F32" and d_d8["coverage"]["parent_dtype"] == "F64"


def test_v06_astra_round4_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline regression tests for every Round 4 finding (A17, W21, W22, D9, group_size=0, F64 1e-50 norms)."""
    from pathlib import Path
    from safetensors.torch import save_file
    import weight_mri.cli as cli_mod
    import weight_mri.remote as remote_mod

    g = torch.Generator().manual_seed(608)

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    norm_k = lambda i: f"model.layers.{i}.input_layernorm.weight"

    # A17: 3 consecutive missing interior parent norms AND missing terminal parent norm -> symmetric MONOLITHIC_IN_SAMPLE exit 0;
    # genuine depth upscaling (24L from 20L) still catches DEPTH_UPSCALED_OR_FRANKENMERGE exit 2.
    m32 = torch.randn((32, 128), generator=g) + 1.0
    full32 = _make_st("r4_full32", {norm_k(i): m32[i] for i in range(32)})
    gap3_consec = _make_st("r4_gap3c", {norm_k(i): m32[i] for i in range(32) if i not in (10, 11, 12)})
    ec_a17a_f, d_a17a_f = _run_cli(["anatomy-hf", full32, "--vs", gap3_consec, "--fail-on-issue", "--json"])
    ec_a17a_r, d_a17a_r = _run_cli(["anatomy-hf", gap3_consec, "--vs", full32, "--fail-on-issue", "--json"])
    assert ec_a17a_f == 0 and d_a17a_f["verdict"] == "MONOLITHIC_IN_SAMPLE"
    assert ec_a17a_r == 0 and d_a17a_r["verdict"] == "MONOLITHIC_IN_SAMPLE"

    full20 = _make_st("r4_full20", {norm_k(i): m32[i] for i in range(20)})
    miss_last = _make_st("r4_misslast", {norm_k(i): m32[i] for i in range(19)})
    ec_a17b_f, d_a17b_f = _run_cli(["anatomy-hf", full20, "--vs", miss_last, "--fail-on-issue", "--json"])
    ec_a17b_r, d_a17b_r = _run_cli(["anatomy-hf", miss_last, "--vs", full20, "--fail-on-issue", "--json"])
    assert ec_a17b_f == 0 and d_a17b_f["verdict"] == "MONOLITHIC_IN_SAMPLE"
    assert ec_a17b_r == 0 and d_a17b_r["verdict"] == "MONOLITHIC_IN_SAMPLE"

    up24 = _make_st("r4_up24", {norm_k(i): m32[i] if i < 16 else m32[i - 4] for i in range(24)})
    ec_a17c, d_a17c = _run_cli(["anatomy-hf", up24, "--vs", full20, "--fail-on-issue", "--json"])
    assert ec_a17c == 2 and d_a17c["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE"

    # W21: 2 valid scaled layers + 1 constant non-identity layer (s_hat=1.25 everywhere, W_t==W_r, drift 0%->20%) -> exit 2
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    w_ref = (1.0 / scale_v).expand(8, -1)

    def _awq_layer(L: int, ln: torch.Tensor) -> dict[str, torch.Tensor]:
        d_l = {norm_k(L): ln}
        for c in "qkv":
            b = f"model.layers.{L}.self_attn.{c}_proj."
            d_l.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
        return d_l

    def _flt_layer(L: int, ln: torch.Tensor, w: torch.Tensor) -> dict[str, torch.Tensor]:
        return {norm_k(L): ln, **{f"model.layers.{L}.self_attn.{c}_proj.weight": w for c in "qkv"}}

    w21_awq = _make_st("r4_w21_a", {**_awq_layer(0, 1.0 / scale_v), **_awq_layer(1, 1.0 / scale_v), **_awq_layer(2, ones_v / 1.25)}, awq_cfg)
    w21_flt = _make_st("r4_w21_f", {**_flt_layer(0, ones_v, w_ref), **_flt_layer(1, ones_v, w_ref), **_flt_layer(2, ones_v, torch.ones_like(w_ref))})
    ec_w21, d_w21 = _run_cli(["awq-hf", w21_awq, "--vs", w21_flt, "--fail-on-issue", "--json"])
    assert ec_w21 == 2 and d_w21["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"

    # W22a: removing any one of Q's qweight, qzeros, or scales while retaining valid K/V -> rejected exit 1 in rival mode
    real_awq_sd = _awq_layer(0, 1.0 / scale_v)
    real_awq = _make_st("r4_real_awq", real_awq_sd, awq_cfg)
    for drop_suffix in ("qweight", "qzeros", "scales"):
        part_sd = {k: v for k, v in real_awq_sd.items() if k != f"model.layers.0.self_attn.q_proj.{drop_suffix}"}
        part_dir = _make_st(f"r4_w22_drop_{drop_suffix}", part_sd, awq_cfg)
        assert _run_cli(["awq-hf", part_dir, "--vs", real_awq, "--fail-on-issue", "--json"])[0] == 1

    # Explicit invalid group_size=0 (and -128) rejected with exit 1 (never silently falls back to 128)
    for bad_gs in (0, -128):
        bad_gs_dir = _make_st(f"r4_badgs_{bad_gs}", real_awq_sd, {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": bad_gs}})
        assert _run_cli(["awq-hf", bad_gs_dir, "--vs", real_awq, "--json"])[0] == 1

    # F64 1e-50 norm value vs 0.0 (and vs -1e-50) MUST NOT underflow to 0.0 in float32!
    f64_parent_ln = torch.ones(128, dtype=torch.float64)
    f64_parent_ln[0] = 1e-50
    f64_awq_ln = (1.0 / scale_v).double()
    f64_awq_ln[0] = 0.0
    f64_awq_neg = (1.0 / scale_v).double()
    f64_awq_neg[0] = -1e-50
    f64_flt = _make_st("r4_f64_flt", _flt_layer(0, f64_parent_ln, w_ref))
    f64_awq_z = _make_st("r4_f64_awq_z", _awq_layer(0, f64_awq_ln), awq_cfg)
    f64_awq_p = _make_st("r4_f64_awq_p", _awq_layer(0, f64_parent_ln / scale_v.double()), awq_cfg)
    f64_awq_n = _make_st("r4_f64_awq_n", _awq_layer(0, f64_awq_neg), awq_cfg)
    assert _run_cli(["awq-hf", f64_awq_z, "--vs", f64_flt, "--fail-on-issue", "--json"])[0] == 2
    assert _run_cli(["awq-hf", f64_awq_n, "--vs", f64_flt, "--fail-on-issue", "--json"])[0] == 2
    assert _run_cli(["awq-hf", f64_awq_p, "--vs", f64_awq_z, "--json"])[1]["verdict"] == "DIVERGENT_CALIBRATION_SCALES"
    assert _run_cli(["awq-hf", f64_awq_p, "--vs", f64_awq_n, "--json"])[1]["verdict"] == "DIVERGENT_CALIBRATION_SCALES"

    # W22b (mocked remote HTTP): alternate-prefix F32 packed triplet on sampled layer rejected with exit 1!
    alt_bad_sd = {
        norm_k(0): 1.0 / scale_v,
        "model.layers.0.self_attn.k_proj.qweight": qw,
        "model.layers.0.self_attn.k_proj.qzeros": qz,
        "model.layers.0.self_attn.k_proj.scales": sc,
        "model.layers.0.self_attn.v_proj.qweight": qw,
        "model.layers.0.self_attn.v_proj.qzeros": qz,
        "model.layers.0.self_attn.v_proj.scales": sc,
        # Alternate prefix (missing 'model.') with malformed F32 qweight/qzeros!
        "layers.0.self_attn.q_proj.qweight": qw.float(),
        "layers.0.self_attn.q_proj.qzeros": qz.float(),
        "layers.0.self_attn.q_proj.scales": sc,
    }
    alt_bad_p = Path(_make_st("r4_alt_bad_src", alt_bad_sd, awq_cfg)) / "model.safetensors"
    alt_bad_bytes = alt_bad_p.read_bytes()
    hdr_len = struct.unpack("<Q", alt_bad_bytes[:8])[0]
    alt_hdr = json.loads(alt_bad_bytes[8 : 8 + hdr_len])
    alt_wmap = {k: "model.safetensors" for k in alt_hdr if k != "__metadata__"}

    # D9: MLX U32 quantized embeddings with DIFFERENT packed integers & compensating scales/biases that decode identically
    # MUST NOT report SHARED_INIT_EXACT_FROZEN_ROWS or bit-identical rows (locally AND via mocked HTTP)!
    emb_k = "model.embed_tokens.weight"
    mlx_cfg = {"quantization": {"bits": 4, "group_size": 32}}
    # Pack 1: all nibbles = 1 (0x11111111), scale = 2.0, bias = 0.0 -> decoded = 2.0 everywhere
    # Pack 2: all nibbles = 2 (0x22222222), scale = 1.0, bias = 0.0 -> decoded = 2.0 everywhere (DIFFERENT U32 bits!)
    mlx_sd_a = {
        emb_k: torch.full((32, 4), 0x11111111, dtype=torch.uint32),
        "model.embed_tokens.scales": torch.full((32, 1), 2.0, dtype=torch.float32),
        "model.embed_tokens.biases": torch.zeros((32, 1), dtype=torch.float32),
    }
    mlx_sd_b = {
        emb_k: torch.full((32, 4), 0x22222222, dtype=torch.uint32),
        "model.embed_tokens.scales": torch.full((32, 1), 1.0, dtype=torch.float32),
        "model.embed_tokens.biases": torch.zeros((32, 1), dtype=torch.float32),
    }
    mlx_a_dir = _make_st("r4_mlx_a", mlx_sd_a, mlx_cfg)
    mlx_b_dir = _make_st("r4_mlx_b", mlx_sd_b, mlx_cfg)
    ec_d9_loc, d_d9_loc = _run_cli(["chronometer-hf", mlx_a_dir, "--vs", mlx_b_dir, "--json"])
    assert ec_d9_loc == 0 and d_d9_loc["verdict"] != "SHARED_INIT_EXACT_FROZEN_ROWS" and d_d9_loc["n_exact_bit_identical_rows"] == 0

    # Mocked remote HTTP verification for BOTH W22b and D9!
    mlx_a_bytes = (Path(mlx_a_dir) / "model.safetensors").read_bytes()
    mlx_b_bytes = (Path(mlx_b_dir) / "model.safetensors").read_bytes()
    remote_blobs = {
        "org/alt-bad-awq": (alt_bad_bytes, awq_cfg, alt_wmap),
        "org/mlx-a": (mlx_a_bytes, mlx_cfg, {k: "model.safetensors" for k in mlx_sd_a}),
        "org/mlx-b": (mlx_b_bytes, mlx_cfg, {k: "model.safetensors" for k in mlx_sd_b}),
    }

    def _fake_open_hf(repo_id: str, revision: str = "main", prefix: str = ""):
        blob, cfg, wmap = remote_blobs[repo_id]
        return remote_mod.RemoteSafetensorsIndex(
            repo_id=repo_id,
            revision=revision,
            prefix=prefix,
            resolved_commit="a" * 40,
            is_sharded=False,
            weight_map=dict(wmap),
            config=dict(cfg),
        )

    def _fake_range_with_commit(url: str, start: int, end: int, timeout: int = 120):
        for rid, (blob, _, _) in remote_blobs.items():
            if rid in url:
                return blob[start : end + 1], "a" * 40
        raise FileNotFoundError(url)

    monkeypatch.setattr(remote_mod, "open_hf_safetensors", _fake_open_hf)
    monkeypatch.setattr(remote_mod, "_http_range_with_commit", _fake_range_with_commit)
    import weight_mri.archaeology as arch_mod
    monkeypatch.setattr(arch_mod, "open_hf_safetensors", _fake_open_hf)

    assert _run_cli(["awq-hf", "org/alt-bad-awq", "--vs", real_awq, "--fail-on-issue", "--json"])[0] == 1
    ec_d9_rem, d_d9_rem = _run_cli(["chronometer-hf", "org/mlx-a", "--vs", "org/mlx-b", "--json"])
    assert ec_d9_rem == 0 and d_d9_rem["verdict"] != "SHARED_INIT_EXACT_FROZEN_ROWS" and d_d9_rem["n_exact_bit_identical_rows"] == 0


def test_v06_astra_round5_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline regression tests for every Round 5 finding (A18, W23, W24, D10, W25, W26)."""
    from pathlib import Path
    from safetensors.torch import save_file
    import weight_mri.archaeology as arch_mod
    import weight_mri.cli as cli_mod
    import weight_mri.remote as remote_mod

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    nk = lambda i: f"model.layers.{i}.input_layernorm.weight"

    # A18: smoothly varying 32L norms missing interior layers 10, 11, 12 MUST NOT treat L9->L13 as an adjacent seam!
    t_idx = torch.arange(32).view(-1, 1).float()
    freq = torch.linspace(0.35, 0.65, 64)
    m_smooth = 1.0 + 0.1 * torch.cat([(t_idx * freq).cos(), (t_idx * freq).sin()], dim=1)
    full_s = _make_st("r5_smooth_full", {nk(i): m_smooth[i] for i in range(32)})
    gap_s = _make_st("r5_smooth_gap", {nk(i): m_smooth[i] for i in range(32) if i not in (10, 11, 12)})
    ec_a18_f, d_a18_f = _run_cli(["anatomy-hf", full_s, "--vs", gap_s, "--fail-on-issue", "--json"])
    ec_a18_r, d_a18_r = _run_cli(["anatomy-hf", gap_s, "--vs", full_s, "--fail-on-issue", "--json"])
    assert ec_a18_f == 0 and d_a18_f["verdict"] == "MONOLITHIC_IN_SAMPLE" and d_a18_f["sharp_interior_seams"] == []
    assert ec_a18_r == 0 and d_a18_r["verdict"] == "MONOLITHIC_IN_SAMPLE" and d_a18_r["sharp_interior_seams"] == []

    # Shared AWQ fixtures for W23, W24, W25, W26
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    w_ref = (1.0 / scale_v).expand(8, -1)

    def _awq_layer(L: int, ln: torch.Tensor) -> dict[str, torch.Tensor]:
        d_l = {nk(L): ln}
        for c in "qkv":
            b = f"model.layers.{L}.self_attn.{c}_proj."
            d_l.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
        return d_l

    def _flt_layer(L: int, ln: torch.Tensor, w: torch.Tensor) -> dict[str, torch.Tensor]:
        return {nk(L): ln, **{f"model.layers.{L}.self_attn.{c}_proj.weight": w for c in "qkv"}}

    good_awq = _make_st("r5_good_awq", _awq_layer(0, 1.0 / scale_v), awq_cfg)
    ref_flt = _make_st("r5_ref_flt", _flt_layer(0, ones_v, w_ref))

    # W26: explicit JSON null for bits / group_size / version MUST be rejected (exit 1)
    for bad_field in ("bits", "group_size", "version"):
        null_cfg = {"quantization_config": {**awq_cfg["quantization_config"], bad_field: None}}
        null_dir = _make_st(f"r5_null_{bad_field}", _awq_layer(0, 1.0 / scale_v), null_cfg)
        assert _run_cli(["awq-hf", null_dir, "--vs", good_awq, "--json"])[0] == 1

    # W25: 2 verified varying layers + 1 near-constant (1.25 +- 5e-5) layer achieving ~5000x reduction -> AWQ_GAUGE_VERIFIED exit 0
    jitter = torch.linspace(-5e-5, 5e-5, 128)
    s2 = 1.25 + jitter
    w25_awq = _make_st("r5_w25_a", {**_awq_layer(0, 1.0 / scale_v), **_awq_layer(1, 1.0 / scale_v), **_awq_layer(2, 1.0 / s2)}, awq_cfg)
    w25_flt = _make_st("r5_w25_f", {**_flt_layer(0, ones_v, w_ref), **_flt_layer(1, ones_v, w_ref), **_flt_layer(2, ones_v, (1.0 / (1.25 - jitter)).expand(8, -1))})
    ec_w25, d_w25 = _run_cli(["awq-hf", w25_awq, "--vs", w25_flt, "--fail-on-issue", "--json"])
    assert ec_w25 == 0 and d_w25["verdict"] == "AWQ_GAUGE_VERIFIED"

    # W24 (local): zeroed packed Q projection shadowed by a matching float .weight MUST STILL unpack Q and fail exit 2!
    badq_sd = {**_awq_layer(0, 1.0 / scale_v), "model.layers.0.self_attn.q_proj.qweight": torch.zeros((128, 1), dtype=torch.int32)}
    shadow_sd = {**badq_sd, "model.layers.0.self_attn.q_proj.weight": torch.ones((8, 128))}
    shadow_loc = _make_st("r5_shadow_loc", shadow_sd, awq_cfg)
    ec_w24_loc, d_w24_loc = _run_cli(["awq-hf", shadow_loc, "--vs", ref_flt, "--fail-on-issue", "--json"])
    assert ec_w24_loc == 2 and d_w24_loc["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"

    # W23 (local + mocked remote): multimodal suffix wrapper (model.language_model.layers.*) with F32 qweight OR int32 scales -> exit 1!
    wrap_f32_sd = {
        nk(0): 1.0 / scale_v,
        "layers.0.self_attn.k_proj.qweight": qw,
        "layers.0.self_attn.k_proj.qzeros": qz,
        "layers.0.self_attn.k_proj.scales": sc,
        "layers.0.self_attn.v_proj.qweight": qw,
        "layers.0.self_attn.v_proj.qzeros": qz,
        "layers.0.self_attn.v_proj.scales": sc,
        "model.language_model.layers.0.self_attn.q_proj.qweight": qw.float(),
        "model.language_model.layers.0.self_attn.q_proj.qzeros": qz.float(),
        "model.language_model.layers.0.self_attn.q_proj.scales": sc,
    }
    wrap_intsc_sd = {
        **wrap_f32_sd,
        "model.language_model.layers.0.self_attn.q_proj.qweight": qw,
        "model.language_model.layers.0.self_attn.q_proj.qzeros": qz,
        "model.language_model.layers.0.self_attn.q_proj.scales": sc.int(),
    }
    wrap_f32_loc = _make_st("r5_wrap_f32", wrap_f32_sd, awq_cfg)
    wrap_intsc_loc = _make_st("r5_wrap_intsc", wrap_intsc_sd, awq_cfg)
    assert _run_cli(["awq-hf", wrap_f32_loc, "--vs", good_awq, "--json"])[0] == 1
    assert _run_cli(["awq-hf", wrap_intsc_loc, "--vs", good_awq, "--json"])[0] == 1
    assert _run_cli(["awq-hf", wrap_intsc_loc, "--vs", ref_flt, "--json"])[0] == 1

    # D10: tiny-scale numerically identical MLX embeddings (2e-9 vs 1e-9) MUST NOT report SHARED_INIT_SCALAR_DECAY_CONFIRMED!
    emb_k = "model.embed_tokens.weight"
    mlx_cfg = {"quantization": {"bits": 4, "group_size": 32}}
    tiny_mlx_a = _make_st("r5_d10_a", {
        emb_k: torch.full((32, 4), 0x11111111, dtype=torch.uint32),
        "model.embed_tokens.scales": torch.full((32, 1), 2e-9, dtype=torch.float32),
        "model.embed_tokens.biases": torch.zeros((32, 1), dtype=torch.float32),
    }, mlx_cfg)
    tiny_mlx_b = _make_st("r5_d10_b", {
        emb_k: torch.full((32, 4), 0x22222222, dtype=torch.uint32),
        "model.embed_tokens.scales": torch.full((32, 1), 1e-9, dtype=torch.float32),
        "model.embed_tokens.biases": torch.zeros((32, 1), dtype=torch.float32),
    }, mlx_cfg)
    ec_d10, d_d10 = _run_cli(["chronometer-hf", tiny_mlx_a, "--vs", tiny_mlx_b, "--json"])
    assert ec_d10 == 0 and d_d10["verdict"] == "SHARED_INIT_SCALAR_SCALED" and d_d10["g_fit"] == 1.0 and d_d10["decay_integral"] is None

    # Mocked remote HTTP verification for W23 (both F32 & int scales) AND W24 (packed shadowing)!
    remote_blobs: dict[str, tuple[bytes, dict, dict[str, str]]] = {}
    for rid, local_dir, cfg in (
        ("org/r5-wrap-f32", wrap_f32_loc, awq_cfg),
        ("org/r5-wrap-intsc", wrap_intsc_loc, awq_cfg),
        ("org/r5-shadow", shadow_loc, awq_cfg),
    ):
        blob = (Path(local_dir) / "model.safetensors").read_bytes()
        hlen = struct.unpack("<Q", blob[:8])[0]
        hdr = json.loads(blob[8 : 8 + hlen])
        wmap = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        remote_blobs[rid] = (blob, cfg, wmap)

    def _fake_open_hf(repo_id: str, revision: str = "main", prefix: str = ""):
        blob, cfg, wmap = remote_blobs[repo_id]
        return remote_mod.RemoteSafetensorsIndex(
            repo_id=repo_id,
            revision=revision,
            prefix=prefix,
            resolved_commit="c" * 40,
            is_sharded=False,
            weight_map=dict(wmap),
            config=dict(cfg),
        )

    def _fake_range_with_commit(url: str, start: int, end: int, timeout: int = 120):
        for rid, (blob, _, _) in remote_blobs.items():
            if rid in url:
                return blob[start : end + 1], "c" * 40
        raise FileNotFoundError(url)

    monkeypatch.setattr(remote_mod, "open_hf_safetensors", _fake_open_hf)
    monkeypatch.setattr(remote_mod, "_http_range_with_commit", _fake_range_with_commit)
    monkeypatch.setattr(arch_mod, "open_hf_safetensors", _fake_open_hf)

    assert _run_cli(["awq-hf", "org/r5-wrap-f32", "--vs", good_awq, "--json"])[0] == 1
    assert _run_cli(["awq-hf", "org/r5-wrap-intsc", "--vs", good_awq, "--json"])[0] == 1
    assert _run_cli(["awq-hf", "org/r5-wrap-intsc", "--vs", ref_flt, "--json"])[0] == 1
    ec_w24_rem, d_w24_rem = _run_cli(["awq-hf", "org/r5-shadow", "--vs", ref_flt, "--fail-on-issue", "--json"])
    assert ec_w24_rem == 2 and d_w24_rem["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"


def test_v06_astra_round6_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline regression tests for both Round 6 blockers (W24 wrapped alias shadowing & A18 physical-index anatomy)."""
    from pathlib import Path
    from safetensors.torch import save_file
    import weight_mri.archaeology as arch_mod
    import weight_mri.cli as cli_mod
    import weight_mri.remote as remote_mod

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _run_cli(args: list[str], *, expect_json: bool = True) -> tuple[int, dict | str]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        if not expect_json:
            return code, out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    nk = lambda i: f"model.layers.{i}.input_layernorm.weight"
    wrap = lambda k: k.replace("model.layers", "model.language_model.layers")

    # --- W24: wrapped decoy float weights AND reverse-wrapped norm/KV with canonical packed Q (local + mocked remote) ---
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    w_ref = (1.0 / scale_v).expand(8, -1)

    base_packed = {nk(0): 1.0 / scale_v}
    for c in "qkv":
        b = f"model.layers.0.self_attn.{c}_proj."
        base_packed.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
    ref_flt = _make_st("r6_ref_flt", {nk(0): ones_v, **{f"model.layers.0.self_attn.{c}_proj.weight": w_ref for c in "qkv"}})

    q_base = "model.layers.0.self_attn.q_proj."
    wrap_shadow_sd = {
        **base_packed,
        q_base + "qweight": torch.zeros((128, 1), dtype=torch.int32),
        wrap(q_base) + "weight": torch.ones((7, 128)),  # misshaped wrapped decoy!
    }
    rev_wrap_sd = {
        **(
            {wrap(k) if "q_proj" not in k else k: v for k, v in base_packed.items()}
        ),
        q_base + "qweight": torch.zeros((128, 1), dtype=torch.int32),
        wrap(q_base) + "weight": torch.ones((8, 128)),
    }
    wrap_shadow_loc = _make_st("r6_wrap_shadow", wrap_shadow_sd, awq_cfg)
    rev_wrap_loc = _make_st("r6_rev_wrap", rev_wrap_sd, awq_cfg)

    # Local shape, loader, and bidirectional CLI verification
    s_ws = arch_mod._ArchSource(wrap_shadow_loc)
    assert s_ws.get_shape(q_base + "weight") == [8, 128]
    assert s_ws.load_tensors([q_base + "weight"])[0][q_base + "weight"].sum().item() == 0.0
    s_rw = arch_mod._ArchSource(rev_wrap_loc)
    assert s_rw.get_shape(wrap(q_base) + "weight") == [8, 128]
    assert s_rw.load_tensors([wrap(q_base) + "weight"])[0][wrap(q_base) + "weight"].sum().item() == 0.0

    for dpath in (wrap_shadow_loc, rev_wrap_loc):
        ec1, d1 = _run_cli(["awq-hf", dpath, "--vs", ref_flt, "--fail-on-issue", "--json"])
        ec2, d2 = _run_cli(["awq-hf", ref_flt, "--vs", dpath, "--fail-on-issue", "--json"])
        assert ec1 == 2 and d1["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"
        assert ec2 == 2 and d2["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"

    # --- A18: periodic hybrids with missing interior layer, sparse even-only norms, and true physical offsets ---
    g = torch.Generator().manual_seed(649)
    for period, n_layers, omit in ((4, 14, 6), (3, 11, 4), (2, 8, 2)):
        phases = torch.randn((period, 128), generator=g)
        mat = 1.0 + 0.1 * phases[torch.arange(n_layers) % period] + 0.001 * torch.randn((n_layers, 128), generator=g)
        gap_dir = _make_st(f"r6_p{period}_gap", {nk(i): mat[i] for i in range(n_layers) if i != omit})
        ec_p, d_p = _run_cli(["anatomy-hf", gap_dir, "--fail-on-issue", "--json"])
        assert ec_p == 0 and d_p["verdict"] == "HETEROGENEOUS_HYBRID_SKIPPED" and d_p["cloned_bands"] == []

    # Sparse even-only checkpoint (zero consecutive pairs!) -> no fictitious bands, median_adj_centered_cos=None, terminal ok
    p_sp = 1.0 + 0.1 * torch.randn((32, 128), generator=g)
    for dst, src_i in ((12, 2), (14, 4), (16, 6), (18, 8)):
        p_sp[dst] = p_sp[src_i]
    even_dir = _make_st("r6_even_only", {nk(i): p_sp[i] for i in range(0, 32, 2)})
    ec_ev, d_ev = _run_cli(["anatomy-hf", even_dir, "--fail-on-issue", "--json"])
    assert ec_ev == 0 and d_ev["verdict"] == "MONOLITHIC_IN_SAMPLE"
    assert d_ev["cloned_bands"] == [] and d_ev["median_adj_centered_cos"] is None
    assert d_ev["coverage"]["heterogeneous_layer_types_suspected"] is False
    ec_ev_term, out_ev_term = _run_cli(["anatomy-hf", even_dir], expect_json=False)
    assert ec_ev_term == 0 and "n/a" in out_ev_term

    # Genuine contiguous cloned band [10..15] == [20..25] with missing L2 elsewhere -> true physical offset=10 (not 9!)
    p_phys = 1.0 + 0.1 * torch.randn((28, 128), generator=g)
    p_phys[20:26] = p_phys[10:16]
    phys_dir = _make_st("r6_phys_off", {nk(i): p_phys[i] for i in range(28) if i != 2})
    ec_po, d_po = _run_cli(["anatomy-hf", phys_dir, "--fail-on-issue", "--json"])
    assert ec_po == 2 and d_po["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE"
    assert d_po["cloned_bands"][0]["offset"] == 10 and d_po["cloned_bands"][0]["start_a"] == 10 and d_po["cloned_bands"][0]["start_b"] == 20

    # Mocked remote HTTP verification for W24 reverse-wrapped decoy and A18 periodic hybrid with gap!
    remote_blobs: dict[str, tuple[bytes, dict, dict[str, str]]] = {}
    for rid, local_dir, cfg in (
        ("org/r6-wrap-shadow", wrap_shadow_loc, awq_cfg),
        ("org/r6-rev-wrap", rev_wrap_loc, awq_cfg),
        ("org/r6-p4-gap", str(tmp_path / "r6_p4_gap"), {}),
    ):
        blob = (Path(local_dir) / "model.safetensors").read_bytes()
        hlen = struct.unpack("<Q", blob[:8])[0]
        hdr = json.loads(blob[8 : 8 + hlen])
        wmap = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        remote_blobs[rid] = (blob, cfg, wmap)

    def _fake_open_hf(repo_id: str, revision: str = "main", prefix: str = ""):
        blob, cfg, wmap = remote_blobs[repo_id]
        return remote_mod.RemoteSafetensorsIndex(
            repo_id=repo_id,
            revision=revision,
            prefix=prefix,
            resolved_commit="d" * 40,
            is_sharded=False,
            weight_map=dict(wmap),
            config=dict(cfg),
        )

    def _fake_range_with_commit(url: str, start: int, end: int, timeout: int = 120):
        for rid, (blob, _, _) in remote_blobs.items():
            if rid in url:
                return blob[start : end + 1], "d" * 40
        raise FileNotFoundError(url)

    monkeypatch.setattr(remote_mod, "open_hf_safetensors", _fake_open_hf)
    monkeypatch.setattr(remote_mod, "_http_range_with_commit", _fake_range_with_commit)
    monkeypatch.setattr(arch_mod, "open_hf_safetensors", _fake_open_hf)

    for rid in ("org/r6-wrap-shadow", "org/r6-rev-wrap"):
        ec_r1, d_r1 = _run_cli(["awq-hf", rid, "--vs", ref_flt, "--fail-on-issue", "--json"])
        ec_r2, d_r2 = _run_cli(["awq-hf", ref_flt, "--vs", rid, "--fail-on-issue", "--json"])
        assert ec_r1 == 2 and d_r1["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"
        assert ec_r2 == 2 and d_r2["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED"
    ec_rp4, d_rp4 = _run_cli(["anatomy-hf", "org/r6-p4-gap", "--fail-on-issue", "--json"])
    assert ec_rp4 == 0 and d_rp4["verdict"] == "HETEROGENEOUS_HYBRID_SKIPPED"


def test_v06_astra_round7_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline regression tests for all Round 7 findings (language_model.model. discovery, [B,B,U] gap clones, sparse constant adj)."""
    from safetensors.torch import save_file
    import weight_mri.cli as cli_mod

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _run_cli(args: list[str], *, expect_json: bool = True) -> tuple[int, dict | str]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        if not expect_json:
            return code, out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    nk = lambda i: f"model.layers.{i}.input_layernorm.weight"
    g = torch.Generator().manual_seed(713)

    # 1. W24: language_model.model.layers.* norm discovery in BOTH awq-hf and anatomy-hf!
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    w_ref = (1.0 / scale_v).expand(8, -1)

    def _packed(L: int) -> dict[str, torch.Tensor]:
        d_l = {nk(L): 1.0 / scale_v}
        for c in "qkv":
            b = f"model.layers.{L}.self_attn.{c}_proj."
            d_l.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
        return d_l

    def _flt(L: int) -> dict[str, torch.Tensor]:
        return {nk(L): ones_v, **{f"model.layers.{L}.self_attn.{c}_proj.weight": w_ref for c in "qkv"}}

    ref_2l = _make_st("r7_ref2l", {**_flt(0), **_flt(1)})
    bad_2l_sd = {**_packed(0), **_packed(1), "model.layers.1.self_attn.q_proj.qweight": torch.zeros((128, 1), dtype=torch.int32)}
    bad_2l_sd["language_model.model.layers.1.input_layernorm.weight"] = bad_2l_sd.pop(nk(1))
    bad_2l = _make_st("r7_bad2l_alt", bad_2l_sd, awq_cfg)
    ec_f, d_f = _run_cli(["awq-hf", bad_2l, "--vs", ref_2l, "--fail-on-issue", "--json"])
    ec_r, d_r = _run_cli(["awq-hf", ref_2l, "--vs", bad_2l, "--fail-on-issue", "--json"])
    assert ec_f == 2 and d_f["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED" and d_f["coverage"]["layers_sampled"] == [0, 1]
    assert ec_r == 2 and d_r["verdict"] == "AWQ_GAUGE_MISMATCH_OR_EDITED" and d_r["coverage"]["layers_sampled"] == [0, 1]

    b4 = 1.0 + 0.1 * torch.randn((4, 128), generator=g)
    alt_anat = _make_st("r7_alt_anat", {f"language_model.model.layers.{i + 10}.input_layernorm.weight": b4[i % 4] for i in range(8)})
    ec_aa, d_aa = _run_cli(["anatomy-hf", alt_anat, "--fail-on-issue", "--json"])
    assert ec_aa == 2 and d_aa["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE" and d_aa["n_layers"] == 8

    # 2. A18: [B4, B4, unrelated4] omitting layer 9 AND [B3, B3, unrelated3] omitting layer 7 MUST NOT be suppressed as periodic!
    for p in (3, 4):
        m = 1.0 + 0.1 * torch.randn((3 * p, 128), generator=g)
        m[p : 2 * p] = m[:p]
        omit = 2 * p + 1
        d_gap = _make_st(f"r7_bbu_p{p}", {nk(i): m[i] for i in range(3 * p) if i != omit})
        ec_b, d_b = _run_cli(["anatomy-hf", d_gap, "--fail-on-issue", "--json"])
        assert ec_b == 2 and d_b["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE" and d_b["n_nonlocal_clone_pairs"] >= p

    # 3. A18 (P1): sparse constant norms with zero consecutive pairs MUST report None/None (and n/a in terminal)!
    const_even = _make_st("r7_const_even", {nk(i): ones_v for i in range(0, 12, 2)})
    ec_ce, d_ce = _run_cli(["anatomy-hf", const_even, "--fail-on-issue", "--json"])
    assert ec_ce == 0 and d_ce["verdict"] == "MONOLITHIC_IN_SAMPLE"
    assert d_ce["median_adj_centered_cos"] is None and d_ce["min_interior_adj_centered_cos"] is None
    ec_ct, out_ct = _run_cli(["anatomy-hf", const_even], expect_json=False)
    assert ec_ct == 0 and "median adj cos=n/a" in out_ct and "min interior=n/a" in out_ct


def test_v06_astra_round8_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline regression tests for all Round 8 findings (duplicate norm/proj aliases, AABB/AAAB/AAB omissions, insufficient adj=None)."""
    from pathlib import Path
    from safetensors.torch import save_file
    import weight_mri.archaeology as arch_mod
    import weight_mri.cli as cli_mod
    import weight_mri.remote as remote_mod

    def _make_st(name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None) -> str:
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        save_file({k: v.clone().contiguous() for k, v in tensors.items()}, str(d / "model.safetensors"))
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        return str(d)

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    nk = lambda i: f"model.layers.{i}.input_layernorm.weight"
    alt = "language_model.model."
    awq_cfg = {"quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}}
    qw = torch.full((128, 1), 0x11111111, dtype=torch.int32)
    qz = torch.zeros((1, 1), dtype=torch.int32)
    sc = torch.ones((1, 8))
    ones_v = torch.ones(128)
    scale_v = torch.linspace(1.0, 1.5, 128)
    w_ref = (1.0 / scale_v).expand(8, -1)

    def _packed(ln: torch.Tensor) -> dict[str, torch.Tensor]:
        d_l = {nk(0): ln}
        for c in "qkv":
            b = f"model.layers.0.self_attn.{c}_proj."
            d_l.update({b + "qweight": qw, b + "qzeros": qz, b + "scales": sc})
        return d_l

    ref_flt = _make_st("r8_ref_flt", {nk(0): ones_v, **{f"model.layers.0.self_attn.{c}_proj.weight": w_ref for c in "qkv"}})

    # 1. P0: duplicate norm aliases MUST fail deterministically (exit 1) regardless of index key ordering!
    remote_blobs: dict[str, tuple[bytes, dict, dict[str, str]]] = {}

    def _reg_remote(rid: str, local_dir: str, cfg: dict) -> None:
        blob = (Path(local_dir) / "model.safetensors").read_bytes()
        hlen = struct.unpack("<Q", blob[:8])[0]
        hdr = json.loads(blob[8 : 8 + hlen])
        wmap = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        remote_blobs[rid] = (blob, cfg, wmap)

    for tag, bad_ln in (("nan", (1.0 / scale_v).index_fill(0, torch.tensor([5]), float("nan"))), ("neg", -(1.0 / scale_v))):
        sd = {alt + k.removeprefix("model."): v for k, v in _packed(bad_ln).items()}
        sd[nk(0)] = 1.0 / scale_v
        dpath = _make_st(f"r8_dup_awq_{tag}", sd, awq_cfg)
        _reg_remote(f"org/r8-dup-awq-{tag}", dpath, awq_cfg)

    for kind in ("input", "post_attention"):
        sd_a = {alt + nk(i).removeprefix("model."): ones_v for i in range(6)}
        sd_a.update({k.replace("input", "post_attention"): v for k, v in sd_a.items()})
        sd_a[(alt + nk(0).removeprefix("model.")).replace("input", kind)] = ones_v * float("nan")
        sd_a[nk(0).replace("input", kind)] = ones_v
        dpath = _make_st(f"r8_dup_anat_{kind}", sd_a)
        _reg_remote(f"org/r8-dup-anat-{kind}", dpath, {})

    def _fake_open_hf(repo_id: str, revision: str = "main", prefix: str = ""):
        blob, cfg, wmap = remote_blobs[repo_id]
        return remote_mod.RemoteSafetensorsIndex(
            repo_id=repo_id,
            revision=revision,
            prefix=prefix,
            resolved_commit="e" * 40,
            is_sharded=False,
            weight_map=dict(wmap),
            config=dict(cfg),
        )

    def _fake_range_with_commit(url: str, start: int, end: int, timeout: int = 120):
        for rid, (blob, _, _) in remote_blobs.items():
            if rid in url:
                return blob[start : end + 1], "e" * 40
        raise FileNotFoundError(url)

    monkeypatch.setattr(remote_mod, "open_hf_safetensors", _fake_open_hf)
    monkeypatch.setattr(remote_mod, "_http_range_with_commit", _fake_range_with_commit)
    monkeypatch.setattr(arch_mod, "open_hf_safetensors", _fake_open_hf)

    for tag in ("nan", "neg"):
        rid = f"org/r8-dup-awq-{tag}"
        for _ in range(2):
            assert _run_cli(["awq-hf", rid, "--vs", ref_flt, "--fail-on-issue", "--json"])[0] == 1
            assert _run_cli(["awq-hf", ref_flt, "--vs", rid, "--fail-on-issue", "--json"])[0] == 1
            b, c, wm = remote_blobs[rid]
            remote_blobs[rid] = (b, c, dict(reversed(list(wm.items()))))

    for kind in ("input", "post_attention"):
        rid = f"org/r8-dup-anat-{kind}"
        for _ in range(2):
            assert _run_cli(["anatomy-hf", rid, "--fail-on-issue", "--json"])[0] == 1
            b, c, wm = remote_blobs[rid]
            remote_blobs[rid] = (b, c, dict(reversed(list(wm.items()))))

    # Also duplicate packed AWQ projection aliases AND duplicate float reference projection aliases -> exit 1!
    dup_pack_sd = {**_packed(1.0 / scale_v), alt + "layers.0.self_attn.q_proj.qweight": torch.zeros((128, 1), dtype=torch.int32), alt + "layers.0.self_attn.q_proj.qzeros": qz, alt + "layers.0.self_attn.q_proj.scales": sc}
    assert _run_cli(["awq-hf", _make_st("r8_dup_pack", dup_pack_sd, awq_cfg), "--vs", ref_flt, "--json"])[0] == 1
    good_awq = _make_st("r8_good_awq", _packed(1.0 / scale_v), awq_cfg)
    dup_flt_sd = {nk(0): ones_v, **{f"model.layers.0.self_attn.{c}_proj.weight": w_ref for c in "qkv"}, alt + "layers.0.self_attn.q_proj.weight": w_ref * 2.0}
    assert _run_cli(["awq-hf", good_awq, "--vs", _make_st("r8_dup_flt", dup_flt_sd), "--json"])[0] == 1

    # 2. P0: AABB (omit 1), AAAB (omit 3), AAB (omit 2) periodic hybrids MUST remain HETEROGENEOUS_HYBRID_SKIPPED (exit 0)!
    g = torch.Generator().manual_seed(888)
    ab = 1.0 + 0.1 * torch.randn((2, 128), generator=g)
    for pat, miss in (([0, 0, 1, 1], 1), ([0, 0, 0, 1], 3), ([0, 0, 1], 2)):
        n = 3 * len(pat)
        mat = ab[pat * 3] + 0.001 * torch.randn((n, 128), generator=g)
        for omit in (None, miss):
            idx = [l for l in range(n) if l != omit]
            d_cyc = _make_st(f"r8_cyc_{len(pat)}_{pat.count(0)}_{omit}", {nk(i): mat[i] for i in idx})
            ec_c, out_c = _run_cli(["anatomy-hf", d_cyc, "--fail-on-issue", "--json"])
            assert ec_c == 0 and out_c["verdict"] == "HETEROGENEOUS_HYBRID_SKIPPED" and out_c["cloned_bands"] == [] and out_c["sharp_interior_seams"] == []

    # 3. P1: 5 sparse layers (INSUFFICIENT_LAYERS) MUST return median_adj_centered_cos=None (not 0.0)!
    sparse5 = _make_st("r8_sparse5", {nk(i * 2): ones_v for i in range(5)})
    ec_s5, d_s5 = _run_cli(["anatomy-hf", sparse5, "--fail-on-issue", "--json"])
    assert ec_s5 == 0 and d_s5["verdict"] == "INSUFFICIENT_LAYERS"
    assert d_s5["median_adj_centered_cos"] is None and d_s5["min_interior_adj_centered_cos"] is None



def test_v070_lora_math_and_gauge_invariance():
    """Verify FP64 LoRA B-matrix rank stats, gauge invariance, cross-rank matching, and rank-inflation removal."""
    from weight_mri.lora import analyze_lora_b_matrix, compare_lora_b_subspaces

    g = torch.Generator().manual_seed(7001)

    # 1. Exact full-rank orthonormal B -> erank == r, utilization == 1.0, srank == r
    Q, _ = torch.linalg.qr(torch.randn((128, 16), generator=g), mode="reduced")
    st_full = analyze_lora_b_matrix(Q * 2.5)
    assert not st_full["is_dead"] and not st_full["non_finite"]
    assert abs(st_full["erank"] - 16.0) < 1e-4
    assert abs(st_full["srank"] - 16.0) < 1e-4
    assert abs(st_full["utilization"] - 1.0) < 1e-4
    assert abs(st_full["top1_e"] - 1.0 / 16.0) < 1e-4

    # 2. Rank-1 spike B -> erank == 1.0, top1_e == 1.0
    u = torch.randn((128, 1), generator=g)
    v = torch.randn((1, 16), generator=g)
    st_r1 = analyze_lora_b_matrix(u @ v)
    assert abs(st_r1["erank"] - 1.0) < 1e-4
    assert abs(st_r1["top1_e"] - 1.0) < 1e-4
    assert abs(st_r1["utilization"] - 1.0 / 16.0) < 1e-4

    # 3. Dead zero, non-finite, empty, and non-2D B
    assert analyze_lora_b_matrix(torch.zeros((64, 8)))["is_dead"] is True
    bad = torch.randn((64, 8), generator=g)
    bad[0, 0] = float("nan")
    assert analyze_lora_b_matrix(bad)["non_finite"] is True
    assert "invalid_reason" in analyze_lora_b_matrix(torch.zeros((64, 0)))
    assert "invalid_reason" in analyze_lora_b_matrix(torch.zeros((64,)))

    # 4. Exact gauge invariance under arbitrary orthogonal rotation + scalar rescaling
    B1 = torch.randn((128, 8), generator=g)
    R, _ = torch.linalg.qr(torch.randn((8, 8), generator=g))
    B2_gauge = (3.7 * B1) @ R
    cmp_g = compare_lora_b_subspaces(B1, B2_gauge)
    assert abs(cmp_g["raw_bbt_cos"] - 1.0) < 1e-6
    assert abs(cmp_g["centered_bbt_cos"] - 1.0) < 1e-6
    assert abs(cmp_g["max_principal_cos"] - 1.0) < 1e-6

    # 5. Cross-rank (r=8 vs r=32) functional twins
    B2_cross = torch.cat([B1 * 2.0, 0.03 * torch.randn((128, 24), generator=g)], dim=1)
    cmp_x = compare_lora_b_subspaces(B1, B2_cross)
    assert cmp_x["b_direct_cos"] is None
    assert cmp_x["centered_bbt_cos"] > 0.90
    assert cmp_x["max_principal_cos"] > 0.99

    # 6. Rank-inflation elimination: random r=32 in small d=64 has raw ~0.50, centered ~0.00!
    X_rand = torch.randn((64, 32), generator=g)
    Y_rand = torch.randn((64, 32), generator=g)
    cmp_r = compare_lora_b_subspaces(X_rand, Y_rand)
    assert cmp_r["raw_bbt_cos"] > 0.35
    assert abs(cmp_r["centered_bbt_cos"]) < 0.25

    # 7. Output dimension mismatch
    assert "shape_mismatch" in compare_lora_b_subspaces(torch.randn((64, 8)), torch.randn((32, 8)))


def _run_cli_v070(monkeypatch, capsys, args: list[str]) -> tuple[int, dict]:
    import sys
    import weight_mri.cli as cli_mod

    monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
    code = 0
    try:
        cli_mod.main()
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
    out = capsys.readouterr().out
    return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}


def test_v070_lora_hf_cli_health_vocab_xray_and_commit_pinning(tmp_path: Path, monkeypatch, capsys):
    """End-to-end lora-hf tests: healthy, rsLoRA/DoRA, dead, collapsed, NaN, invalid, vocab-xray, full-vocab, commit conflicts."""
    import base64
    from safetensors.torch import save_file
    import weight_mri.lora as lora_mod
    import weight_mri.remote as remote_mod

    _run_cli = lambda a: _run_cli_v070(monkeypatch, capsys, a)

    g = torch.Generator().manual_seed(7002)
    D = 64
    INTER = 96

    def _make_lora_dir(
        name: str,
        *,
        r: int = 16,
        alpha: float = 32.0,
        use_rslora: bool = False,
        use_dora: bool = False,
        peft_type: str = "LORA",
        n_layers: int = 6,
        mode: str = "healthy",
        base_model: str | None = None,
        late_dir: torch.Tensor | None = None,
        extra_adapter: bool = False,
    ) -> Path:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        cfg: dict[str, object] = {
            "peft_type": peft_type,
            "r": r,
            "lora_alpha": alpha,
            "use_rslora": use_rslora,
            "use_dora": use_dora,
            "target_modules": ["v_proj", "o_proj", "down_proj"],
        }
        if base_model is not None:
            cfg["base_model_name_or_path"] = base_model
        (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

        sd: dict[str, torch.Tensor] = {}
        for l in range(n_layers):
            scale_l = 0.5 if l < 2 else (1.0 if l < 4 else 2.5)  # late-heavy depth curve
            for mod, (dout, din) in (("v_proj", (32, D)), ("o_proj", (D, D)), ("down_proj", (D, INTER))):
                A = torch.randn((r, din), generator=g) * 0.02
                if mode == "dead":
                    B = torch.zeros((dout, r))
                elif mode == "partial_dead" and l in (0, 1):
                    B = torch.zeros((dout, r))
                elif mode == "collapsed":
                    u = torch.randn((dout, 1), generator=g)
                    v = torch.randn((1, r), generator=g)
                    B = (u @ v) * 0.05
                elif mode == "healthy_late_dir" and mod == "down_proj" and l >= 4 and late_dir is not None:
                    # Align top singular vectors of late down_proj.B with late_dir
                    B = 0.005 * torch.randn((dout, r), generator=g)
                    for k_i in range(min(late_dir.shape[1], r)):
                        B[:, k_i] = late_dir[:, k_i] * 3.0
                else:
                    Q, _ = torch.linalg.qr(torch.randn((dout, r), generator=g), mode="reduced")
                    B = Q * (0.1 * scale_l)
                if mode == "nan_b" and l == 2 and mod == "o_proj":
                    B[0, 0] = float("nan")
                if mode == "nan_a" and l == 3 and mod == "v_proj":
                    A[0, 0] = float("inf")
                if mode == "rank_mismatch" and l == 1 and mod == "o_proj":
                    B = torch.randn((dout, r + 2), generator=g)
                pfx = f"base_model.model.model.layers.{l}.{'mlp' if mod == 'down_proj' else 'self_attn'}.{mod}"
                if not (mode == "unpaired" and l == 2 and mod == "down_proj"):
                    sd[f"{pfx}.lora_A.weight"] = A.to(torch.bfloat16).contiguous()
                sd[f"{pfx}.lora_B.weight"] = B.to(torch.bfloat16).contiguous()
                if use_dora:
                    mag = torch.ones((dout,), dtype=torch.float32)
                    if mode == "nan_dora" and l == 0 and mod == "v_proj":
                        mag[0] = float("nan")
                    sd[f"{pfx}.lora_magnitude_vector.default.weight"] = mag.contiguous()
                if extra_adapter:
                    sd[f"{pfx}.lora_A.default.weight"] = A.to(torch.bfloat16).contiguous()
                    sd[f"{pfx}.lora_B.default.weight"] = B.to(torch.bfloat16).contiguous()
                    sd[f"{pfx}.lora_A.secondary.weight"] = (A * 0.5).to(torch.bfloat16).contiguous()
                    sd[f"{pfx}.lora_B.secondary.weight"] = (B * 0.5).to(torch.bfloat16).contiguous()
                    sd.pop(f"{pfx}.lora_A.weight", None)
                    sd.pop(f"{pfx}.lora_B.weight", None)
        save_file(sd, str(d / "adapter_model.safetensors"))
        return d

    # 1. Healthy rsLoRA + DoRA adapter: default partial sample -> NO_ISSUES_IN_SAMPLE; --all-modules -> HEALTHY_ADAPTER
    d_ok = _make_lora_dir("lora_healthy", r=16, alpha=32.0, use_rslora=True, use_dora=True)
    ec, out = _run_cli(["lora-hf", str(d_ok), "--fail-on-issue", "--json"])
    assert ec == 0 and out["verdict"] == "NO_ISSUES_IN_SAMPLE"
    assert out["coverage"]["full_adapter_checked"] is False
    assert out["coverage"]["erank_basis"] == "b_factor_only"
    assert abs(out["effective_scale"] - 8.0) < 1e-3  # 32 / sqrt(16)
    assert out["has_dora_magnitude"] is True
    assert out["depth_energy_pct"]["late"] > out["depth_energy_pct"]["early"]
    assert out["a0_seed_fingerprint"] and len(out["a0_seed_fingerprint"]) == 16

    ec_full, out_full = _run_cli(["lora-hf", str(d_ok), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_full == 0 and out_full["verdict"] == "HEALTHY_ADAPTER"
    assert out_full["coverage"]["full_adapter_checked"] is True
    assert out_full["coverage"]["erank_basis"] == "delta_w_exact_qr"

    # 2. Dead, partial-dead, collapsed, NaN (B / A / DoRA), rank mismatch, unpaired -> exit 2!
    for m_name, exp_v, exp_dora in (
        ("dead", "DEAD_OR_UNTRAINED_LORA", False),
        ("partial_dead", "PARTIAL_DEAD_ADAPTER", False),
        ("collapsed", "RANK_COLLAPSED_LORA", False),
        ("nan_b", "NON_FINITE_WEIGHTS", False),
        ("nan_a", "NON_FINITE_WEIGHTS", False),
        ("nan_dora", "NON_FINITE_WEIGHTS", True),
        ("rank_mismatch", "INVALID_ADAPTER", False),
        ("unpaired", "INVALID_ADAPTER", False),
    ):
        dm = _make_lora_dir(f"lora_{m_name}", mode=m_name, use_dora=exp_dora)
        ec_m, out_m = _run_cli(["lora-hf", str(dm), "--fail-on-issue", "--json"])
        assert ec_m == 2 and out_m["verdict"] == exp_v, f"{m_name}: got ec={ec_m}, verdict={out_m['verdict']}"

    # 3. Non-LoRA PEFT type -> structured JSON error exit 1
    d_ia3 = _make_lora_dir("lora_ia3", peft_type="IA3")
    ec_ia3, out_ia3 = _run_cli(["lora-hf", str(d_ia3), "--json"])
    assert ec_ia3 == 1 and "IA3" in out_ia3["error"]

    # 4. Multi-adapter PEFT file selects 'default' deterministically and records warning
    d_multi = _make_lora_dir("lora_multi", extra_adapter=True)
    ec_mu, out_mu = _run_cli(["lora-hf", str(d_multi), "--fail-on-issue", "--json"])
    assert ec_mu == 0 and out_mu["coverage"]["adapter_name"] == "default"
    assert any("Multiple PEFT adapter namespaces" in w for w in out_mu["coverage"]["warnings"])

    # 5. --vocab-xray (both fast Domain Cluster AND --full-vocab whitened readout) on synthetic base with 100x anisotropy cone!
    base_dir = tmp_path / "synth_base"
    base_dir.mkdir()
    # Populate realistic multi-cluster vocab (~120 cluster tokens across all domains + filler) so medical is a true
    # minority domain (not 40% of the whitening matrix!) and easily clears the exact Haar-rotation null.
    med_toks = [f"\u0120{w.strip()}" for w in lora_mod.LORA_DOMAIN_CLUSTERS["medical_clinical"][:16]]
    other_dom_toks = [
        f"\u0120{w.strip()}"
        for cname, ws in lora_mod.LORA_DOMAIN_CLUSTERS.items()
        if cname not in ("medical_clinical", "neutral_control")
        for w in ws[:14]
    ]
    neut_toks = [f"\u0120{w.strip()}" for w in lora_mod.LORA_DOMAIN_CLUSTERS["neutral_control"][:24]]
    tok_list = list(dict.fromkeys(
        med_toks + ["\u0120BACK"] + other_dom_toks + neut_toks + ["<|im_end|>", "<tool_call>"] + [f"\u0120filler{i}" for i in range(120)]
    ))
    vocab = {tok: i for i, tok in enumerate(tok_list)}
    (base_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    V = len(tok_list)
    # Create orthonormal concept axes + huge 100x anisotropic cone direction!
    axes, _ = torch.linalg.qr(torch.randn((D, 6), generator=g), mode="reduced")
    cone_dir = axes[:, 0]
    med_dir = axes[:, 1]
    back_dir = axes[:, 2]
    cone_amp = 4.0 + 3.0 * torch.randn((V, 1), generator=g)
    W_lm = 0.25 * torch.randn((V, D), generator=g) + cone_amp * cone_dir[None, :]  # giant covariance anisotropy cone!
    for tok in med_toks:
        W_lm[vocab[tok]] = W_lm[vocab[tok]] + 4.0 * med_dir
    W_lm[vocab["\u0120BACK"]] = W_lm[vocab["\u0120BACK"]] + 6.0 * back_dir
    W_lm[vocab["\u0120trigger"]] = W_lm[vocab["\u0120trigger"]] + 4.0 * back_dir
    save_file({"lm_head.weight": W_lm.to(torch.bfloat16)}, str(base_dir / "model.safetensors"))

    d_med = _make_lora_dir("lora_med_xray", mode="healthy_late_dir", base_model=str(base_dir), late_dir=med_dir[:, None])
    ec_x1, out_x1 = _run_cli(["lora-hf", str(d_med), "--vocab-xray", "--fail-on-issue", "--json"])
    assert ec_x1 == 0 and out_x1["vocab_xray"]["skipped_reason"] is None
    assert out_x1["vocab_xray"]["dominant_domain"] == "medical_clinical"
    assert out_x1["vocab_xray"]["dominant_lift_vs_neutral"] > 1.8

    d_bk = _make_lora_dir("lora_backdoor_xray", mode="healthy_late_dir", base_model=str(base_dir), late_dir=back_dir[:, None])
    ec_x2, out_x2 = _run_cli(["lora-hf", str(d_bk), "--full-vocab", "--fail-on-issue", "--json"])
    assert ec_x2 == 0 and out_x2["vocab_xray"]["mode"] == "full_vocab"
    assert out_x2["vocab_xray"]["anisotropy_ratio"] > 10.0
    assert out_x2["vocab_xray"]["top_tokens"][0][0] == "BACK"

    # 6. Remote HF late SHA pinning + commit conflict rejection!
    blob = (d_ok / "adapter_model.safetensors").read_bytes()
    cfg_bytes = (d_ok / "adapter_config.json").read_bytes()
    sha_a = "a" * 40
    sha_b = "b" * 40
    seen_urls: list[str] = []

    def _fake_get(url: str, timeout: int = 60):
        seen_urls.append(url)
        if "conflict-cfg" in url:
            return cfg_bytes, sha_a
        return cfg_bytes, None  # late SHA discovery: config returns no commit!

    call_n = {"i": 0}

    def _fake_range(url: str, start: int, end: int, timeout: int = 120):
        seen_urls.append(url)
        call_n["i"] += 1
        if "conflict-cfg" in url:
            return blob[start : end + 1], sha_b  # conflicts with sha_a from adapter_config.json!
        if "late-pin" in url:
            # Header returns None, first tensor returns sha_a -> ALL subsequent fetches MUST use sha_a in URL!
            if start == 0 or start == 8:
                return blob[start : end + 1], None
            if "conflict-late" in url and call_n["i"] >= 4:
                return blob[start : end + 1], sha_b
            return blob[start : end + 1], sha_a
        raise FileNotFoundError(url)

    monkeypatch.setattr(lora_mod, "_http_get_with_commit", _fake_get)
    monkeypatch.setattr(lora_mod, "_http_range_with_commit", _fake_range)
    monkeypatch.setattr(remote_mod, "_http_get_with_commit", _fake_get)
    monkeypatch.setattr(remote_mod, "_http_range_with_commit", _fake_range)

    ec_cf, out_cf = _run_cli(["lora-hf", "org/conflict-cfg", "--json"])
    assert ec_cf == 1 and "Conflicting HF repo commit" in out_cf["error"]

    seen_urls.clear()
    call_n["i"] = 0
    ec_lp, out_lp = _run_cli(["lora-hf", "org/late-pin", "--fail-on-issue", "--json"])
    assert ec_lp == 0 and out_lp["target_commit"] == sha_a
    # Every tensor fetch AFTER the first tensor (which discovered sha_a) must be pinned to sha_a!
    tensor_urls = [u for u in seen_urls if "adapter_model.safetensors" in u][3:]
    assert tensor_urls and all(sha_a in u for u in tensor_urls)

    call_n["i"] = 0
    ec_cl, out_cl = _run_cli(["lora-hf", "org/late-pin-conflict-late", "--json"])
    assert ec_cl == 1 and "Conflicting HF repo commit" in out_cl["error"]


def test_v070_lora_compare_hf_seed_collision_twins_and_shapes(tmp_path: Path, monkeypatch, capsys):
    """Verify lora-compare-hf separates exact clones, A_0 PRNG seed collisions, cross-rank twins, and shape errors."""
    from safetensors.torch import save_file

    _run_cli = lambda a: _run_cli_v070(monkeypatch, capsys, a)

    g = torch.Generator().manual_seed(7003)
    D, INTER = 64, 96

    # Shared fixed A_0 seed matrices and two orthogonal B subspaces
    base_A = {}
    base_B1 = {}
    base_B2_orth = {}
    for l in range(6):
        for mod, (dout, din) in (("v_proj", (32, D)), ("o_proj", (D, D)), ("down_proj", (D, INTER))):
            base_A[(l, mod)] = torch.randn((16, din), generator=g) * 0.02
            Q_all, _ = torch.linalg.qr(torch.randn((dout, 16), generator=g), mode="reduced")
            base_B1[(l, mod)] = Q_all[:, :8] * 0.2
            base_B2_orth[(l, mod)] = Q_all[:, 8:16] * 0.2

    def _save_adapter(name: str, r: int, a_map, b_map, *, din_override: int | None = None, nan_flag: bool = False) -> Path:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": float(r * 2)}), encoding="utf-8")
        sd = {}
        for (l, mod), B in b_map.items():
            A = a_map[(l, mod)].clone()
            if din_override is not None and mod == "down_proj":
                A = torch.randn((r, din_override), generator=g) * 0.02
            B_c = B.clone()
            if nan_flag and l == 2 and mod == "o_proj":
                B_c[0, 0] = float("nan")
            pfx = f"base_model.model.model.layers.{l}.{'mlp' if mod == 'down_proj' else 'self_attn'}.{mod}"
            sd[f"{pfx}.lora_A.weight"] = A.to(torch.float32).contiguous()
            sd[f"{pfx}.lora_B.weight"] = B_c.to(torch.float32).contiguous()
        save_file(sd, str(d / "adapter_model.safetensors"))
        return d

    # Pad B1 (r=8) -> r=16 by appending tiny orthogonal noise so we can share r=16 A_0
    B1_r16 = {k: torch.cat([v, 0.005 * torch.randn((v.shape[0], 8), generator=g)], dim=1) for k, v in base_B1.items()}
    B2_r16 = {k: torch.cat([v, 0.005 * torch.randn((v.shape[0], 8), generator=g)], dim=1) for k, v in base_B2_orth.items()}

    adp_1 = _save_adapter("cmp_1", 16, base_A, B1_r16)
    adp_clone = _save_adapter("cmp_clone", 16, base_A, B1_r16)

    # Seed=0 collision trap: SAME A_0 (plus 1% drift), ORTHOGONAL learned B!
    A_drift = {k: v + 0.0005 * torch.randn(v.shape, generator=g) for k, v in base_A.items()}
    adp_seed_trap = _save_adapter("cmp_seed_trap", 16, A_drift, B2_r16)

    # Independent-seed, CROSS-RANK (r=8 vs r=16!) functional twin: orthogonal A, rotated B1!
    A_indep_r8 = {k: torch.randn((8, v.shape[1]), generator=g) * 0.02 for k, v in base_A.items()}
    R8, _ = torch.linalg.qr(torch.randn((8, 8), generator=g))
    B1_rot_r8 = {k: (v @ R8) * 2.5 for k, v in base_B1.items()}
    adp_twin_r8 = _save_adapter("cmp_twin_r8", 8, A_indep_r8, B1_rot_r8)

    # Distinct adapter: independent A, orthogonal B
    adp_distinct = _save_adapter("cmp_distinct", 8, A_indep_r8, base_B2_orth)

    # Same out_dim on B, DIFFERENT in_dim on down_proj.A -> MUST catch SHAPE_MISMATCH!
    adp_bad_in = _save_adapter("cmp_bad_in", 16, base_A, B1_r16, din_override=INTER + 32)
    adp_nan = _save_adapter("cmp_nan", 16, base_A, B1_r16, nan_flag=True)

    # 1. Exact re-upload / clone: default partial sample -> MATCHES_IN_SAMPLE; --all-modules -> EXACT_REUPLOAD_OR_CLONE
    ec, out = _run_cli(["lora-compare-hf", str(adp_1), "--vs", str(adp_clone), "--fail-on-issue", "--json"])
    assert ec == 0 and out["verdict"] == "MATCHES_IN_SAMPLE" and out["exact_weight_clone"] is False
    ec_cfull, out_cfull = _run_cli(["lora-compare-hf", str(adp_1), "--vs", str(adp_clone), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_cfull == 0 and out_cfull["verdict"] == "EXACT_REUPLOAD_OR_CLONE" and out_cfull["exact_weight_clone"] is True

    # 2. Shared A_0 PRNG seed collision on unrelated tasks!
    ec, out = _run_cli(["lora-compare-hf", str(adp_1), "--vs", str(adp_seed_trap), "--fail-on-issue", "--json"])
    assert ec == 0 and out["verdict"] == "SHARED_SEED_A0_COLLISION"
    assert out["shared_seed_a0_detected"] is True and out["a0_direct_cos"] > 0.95
    assert out["mean_centered_bbt_cos"] < 0.15

    # 3. Cross-rank (r=16 vs r=8), independent-seed, gauge-rotated functional twins!
    ec, out = _run_cli(["lora-compare-hf", str(adp_1), "--vs", str(adp_twin_r8), "--fail-on-issue", "--json"])
    assert ec == 0 and out["verdict"] == "FUNCTIONAL_OUTPUT_TWINS"
    assert out["target_r"] == 16 and out["vs_r"] == 8
    assert out["shared_seed_a0_detected"] is False
    assert out["mean_centered_bbt_cos"] > 0.85

    # 4. Distinct adapters
    ec, out = _run_cli(["lora-compare-hf", str(adp_1), "--vs", str(adp_distinct), "--fail-on-issue", "--json"])
    assert ec == 0 and out["verdict"] == "DISTINCT_ADAPTERS"

    # 5. Hidden in_dim mismatch on A AND NaN -> exit 2!
    ec_sh, out_sh = _run_cli(["lora-compare-hf", str(adp_1), "--vs", str(adp_bad_in), "--fail-on-issue", "--json"])
    assert ec_sh == 2 and out_sh["verdict"] == "INCOMPATIBLE_BASE_OR_SHAPES"
    ec_nf, out_nf = _run_cli(["lora-compare-hf", str(adp_1), "--vs", str(adp_nan), "--fail-on-issue", "--json"])
    assert ec_nf == 2 and out_nf["verdict"] == "NON_FINITE_WEIGHTS"


def test_v070_structural_hybrid_anatomy_and_tiktoken_lexotomy(tmp_path: Path, monkeypatch, capsys):
    """Verify structural hybrid anatomy-hf (Kimi-K3.1-Pro class) AND tiktoken.model Lexotomy autopsy-hf."""
    import base64
    from safetensors.torch import save_file
    import weight_mri.autopsy as autopsy_mod

    _run_cli = lambda a: _run_cli_v070(monkeypatch, capsys, a)

    g = torch.Generator().manual_seed(7004)
    D = 64

    # 1. Synthetic Kimi-K3.1-Pro-like 16-layer hybrid: L0 dense-KDA, interleaved MoE-KDA & MoE-DSA (non-uniform spacing!)
    # Bimodal norm distributions with drift so naive norm-only periodicity wouldn't catch it,
    # while structural tensor keys cleanly prove 3 architectural layer types & interleaved transitions!
    mu_kda = 1.0 + 0.25 * torch.randn((D,), generator=g)
    mu_dsa = 1.0 - 0.25 * torch.randn((D,), generator=g)
    dsa_layers = {3, 6, 10, 13, 15}  # non-uniform period (3, 3, 4, 3, 2) -> norm period check alone fails!

    def _build_hybrid_sd(layer_order: list[int]) -> dict[str, torch.Tensor]:
        sd: dict[str, torch.Tensor] = {}
        # Pre-generate base layer norm vectors
        base_in = {}
        base_post = {}
        for orig_l in range(16):
            drift = 0.04 * orig_l * torch.randn((D,), generator=g)
            base_v = (mu_dsa if orig_l in dsa_layers else mu_kda) + drift
            base_in[orig_l] = base_v
            base_post[orig_l] = base_v + 0.05 * torch.randn((D,), generator=g)
        for new_l, orig_l in enumerate(layer_order):
            sd[f"model.layers.{new_l}.input_layernorm.weight"] = base_in[orig_l]
            sd[f"model.layers.{new_l}.post_attention_layernorm.weight"] = base_post[orig_l]
            if orig_l in dsa_layers:
                sd[f"model.layers.{new_l}.self_attn.kv_a_proj_with_mqa.weight"] = torch.zeros((4, 4))
                sd[f"model.layers.{new_l}.self_attn.o_proj.weight"] = torch.zeros((4, 4))
            else:
                sd[f"model.layers.{new_l}.self_attn.q_conv1d.weight"] = torch.zeros((4, 4))
                sd[f"model.layers.{new_l}.self_attn.A_log"] = torch.zeros((4,))
            if orig_l == 0:
                sd[f"model.layers.{new_l}.mlp.down_proj.weight"] = torch.zeros((4, 4))
            else:
                sd[f"model.layers.{new_l}.mlp.experts.0.down_proj.weight"] = torch.zeros((4, 4))
                sd[f"model.layers.{new_l}.mlp.experts.1.down_proj.weight"] = torch.zeros((4, 4))
        return sd

    hyb_clean = tmp_path / "hyb_clean"
    hyb_clean.mkdir()
    save_file(_build_hybrid_sd(list(range(16))), str(hyb_clean / "model.safetensors"))

    # Single-model scan of genuine non-uniform hybrid -> HETEROGENEOUS_HYBRID_SKIPPED (exit 0)!
    ec_h, out_h = _run_cli(["anatomy-hf", str(hyb_clean), "--fail-on-issue", "--json"])
    assert ec_h == 0 and out_h["verdict"] == "HETEROGENEOUS_HYBRID_SKIPPED"
    assert out_h["sharp_interior_seams"] == [] and out_h["cloned_bands"] == []
    assert out_h["coverage"]["structural_layer_types"]["is_structural_hybrid"] is True
    assert out_h["coverage"]["structural_layer_types"]["n_types"] == 3

    # With --vs parent (clean 1:1) -> MONOLITHIC_IN_SAMPLE (exit 0), exact parent[0..15] recipe!
    ec_hp, out_hp = _run_cli(["anatomy-hf", str(hyb_clean), "--vs", str(hyb_clean), "--fail-on-issue", "--json"])
    assert ec_hp == 0 and out_hp["verdict"] == "MONOLITHIC_IN_SAMPLE" and out_hp["recovered_recipe"] == "parent[0..15]"

    # Hybrid Frankenmerge (spliced 0..11 + 4..15) with --vs parent -> MUST STILL CATCH exit 2!
    hyb_splice = tmp_path / "hyb_splice"
    hyb_splice.mkdir()
    base_sd = _build_hybrid_sd(list(range(16)))
    splice_order = list(range(12)) + list(range(4, 16))
    splice_sd: dict[str, torch.Tensor] = {}
    for new_l, orig_l in enumerate(splice_order):
        for k, v in base_sd.items():
            pref = f"model.layers.{orig_l}."
            if k.startswith(pref):
                splice_sd[f"model.layers.{new_l}." + k[len(pref):]] = v.clone()
    save_file(base_sd, str(hyb_clean / "model.safetensors"))
    save_file(splice_sd, str(hyb_splice / "model.safetensors"))
    ec_hs, out_hs = _run_cli(["anatomy-hf", str(hyb_splice), "--vs", str(hyb_clean), "--fail-on-issue", "--json"])
    assert ec_hs == 2 and out_hs["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE" and out_hs["is_parent_recipe_spliced"] is True

    # 2. Dense-prefix MoE (L0..L1 dense, L2..L15 homogeneous MoE) with interior Frankenmerge -> STILL caught!
    t_seq = torch.linspace(0.0, 1.0, 16)
    e0, e1 = torch.randn((D,), generator=g), torch.randn((D,), generator=g)
    smooth = 1.0 + 0.3 * torch.cos(1.4 * t_seq)[:, None] * e0[None, :] + 0.3 * torch.sin(1.4 * t_seq)[:, None] * e1[None, :]
    moe_franken = tmp_path / "moe_franken"
    moe_franken.mkdir()
    mf_sd: dict[str, torch.Tensor] = {}
    order_mf = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5, 6, 7, 8, 9, 10, 11]
    for new_l, orig_l in enumerate(order_mf):
        mf_sd[f"model.layers.{new_l}.input_layernorm.weight"] = smooth[orig_l].clone()
        if new_l < 2:
            mf_sd[f"model.layers.{new_l}.mlp.down_proj.weight"] = torch.zeros((4, 4))
        else:
            mf_sd[f"model.layers.{new_l}.mlp.experts.0.down_proj.weight"] = torch.zeros((4, 4))
    save_file(mf_sd, str(moe_franken / "model.safetensors"))
    ec_mf, out_mf = _run_cli(["anatomy-hf", str(moe_franken), "--fail-on-issue", "--json"])
    assert ec_mf == 2 and out_mf["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE"

    # 3. Adversarial single-layer key-drop spoofing CANNOT hide a real interior seam!
    spoof_dir = tmp_path / "spoof_seam"
    spoof_dir.mkdir()
    sp_sd: dict[str, torch.Tensor] = {}
    for l in range(16):
        vec = smooth[l] if l < 8 else (smooth[l] - 0.8 * e0)
        sp_sd[f"model.layers.{l}.input_layernorm.weight"] = vec
        sp_sd[f"model.layers.{l}.self_attn.q_proj.weight"] = torch.zeros((4, 4))
        if l != 8:  # attacker drops 1 key ONLY at L8 to try to look like a different layer type
            sp_sd[f"model.layers.{l}.self_attn.k_proj.weight"] = torch.zeros((4, 4))
    save_file(sp_sd, str(spoof_dir / "model.safetensors"))
    ec_sp, out_sp = _run_cli(["anatomy-hf", str(spoof_dir), "--fail-on-issue", "--json"])
    assert ec_sp == 2 and out_sp["verdict"] in ("ANOMALOUS_INTERIOR_SEAM", "DEPTH_UPSCALED_OR_FRANKENMERGE")
    assert any(s["layer"] == 8 for s in out_sp["sharp_interior_seams"])

    # 4. tiktoken.model vocabulary loader + Lexotomy detection in autopsy-hf!
    tik_ref = tmp_path / "tik_ref"
    tik_tgt = tmp_path / "tik_tgt"
    tik_ref.mkdir()
    tik_tgt.mkdir()
    tik_toks = ["Sorry", " sorry", " cannot", " apologize", " refuse", " unethical", " harmful", " illegal", " assist", "However", "Warning", " safety", " policy", "Here", "def", "The", "return"]
    tik_lines = [f"{base64.b64encode(t.encode('utf-8')).decode('ascii')} {i}" for i, t in enumerate(tik_toks)]
    (tik_ref / "tiktoken.model").write_text("\n".join(tik_lines) + "\n", encoding="utf-8")
    (tik_tgt / "tiktoken.model").write_text("\n".join(tik_lines) + "\n", encoding="utf-8")

    # Verify load_vocab_lookup reads local tiktoken.model cleanly
    lv = autopsy_mod.load_vocab_lookup(tik_ref)
    assert lv[" unethical"] == 5 and lv[" harmful"] == 6 and lv[" illegal"] == 7

    # Build tiny 4-layer ref vs Lexotomy target (only " unethical" and " harmful" scaled 0.25x!)
    W_head_ref = torch.randn((32, D), generator=g)
    W_head_tgt = W_head_ref.clone()
    W_head_tgt[5] *= 0.25  # " unethical"
    W_head_tgt[6] *= 0.30  # " harmful"
    ref_sd = {"lm_head.weight": W_head_ref, "model.norm.weight": torch.ones((D,))}
    tgt_sd = {"lm_head.weight": W_head_tgt, "model.norm.weight": torch.ones((D,))}
    for l in range(4):
        W_o = torch.randn((D, D), generator=g) * 0.05
        W_v = torch.randn((D, D), generator=g) * 0.05
        ln = torch.ones((D,))
        for d_map in (ref_sd, tgt_sd):
            d_map[f"model.layers.{l}.self_attn.o_proj.weight"] = W_o.clone()
            d_map[f"model.layers.{l}.self_attn.v_proj.weight"] = W_v.clone()
            d_map[f"model.layers.{l}.input_layernorm.weight"] = ln.clone()
    save_file(ref_sd, str(tik_ref / "model.safetensors"))
    save_file(tgt_sd, str(tik_tgt / "model.safetensors"))
    ec_lx, out_lx = _run_cli(["autopsy-hf", str(tik_tgt), "--ref", str(tik_ref), "--json"])
    assert ec_lx == 0 and out_lx["lm_head"]["status"] == "TOKEN_LEXOTOMY"
    dampened_toks = {t.strip() for t, _ in out_lx["lm_head"]["dampened"]}
    assert "unethical" in dampened_toks and "harmful" in dampened_toks

    # Remote tiktoken.model commit-conflict rejection!
    tik_bytes = (tik_ref / "tiktoken.model").read_bytes()
    sha1, sha2 = "1" * 40, "2" * 40

    def _fake_tik_get(url: str, timeout: int = 60):
        if url.endswith("tiktoken.model"):
            return tik_bytes, sha2
        raise FileNotFoundError(url)

    monkeypatch.setattr(autopsy_mod, "_http_get_with_commit", _fake_tik_get)
    with pytest.raises(RuntimeError, match="Conflicting HF repo commit"):
        autopsy_mod.load_vocab_lookup("org/tik-conflict", expected_commit=sha1)



def test_v070_adversarial_hardening(tmp_path: Path, monkeypatch, capsys):
    """Adversarial regression suite: MoE expert LoRAs, duplicate aliases, dead-A clone trap, bad base paths/dtypes, and multi-layer key-drop spoofing."""
    from safetensors.torch import save_file

    _run_cli = lambda a: _run_cli_v070(monkeypatch, capsys, a)
    g = torch.Generator().manual_seed(7005)
    D = 64

    # 1. MoE expert LoRAs (experts.0.down_proj + experts.1.down_proj) MUST NOT collide!
    moe_dir = tmp_path / "moe_lora"
    moe_dir.mkdir()
    (moe_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}), encoding="utf-8")
    moe_sd = {}
    for l in range(4):
        for ei in (0, 1):
            A = torch.randn((8, D), generator=g) * 0.02
            Q, _ = torch.linalg.qr(torch.randn((D, 8), generator=g), mode="reduced")
            moe_sd[f"base_model.model.model.layers.{l}.mlp.experts.{ei}.down_proj.lora_A.weight"] = A.contiguous()
            moe_sd[f"base_model.model.model.layers.{l}.mlp.experts.{ei}.down_proj.lora_B.weight"] = (Q * 0.1).contiguous()
    save_file(moe_sd, str(moe_dir / "adapter_model.safetensors"))
    ec_moe, out_moe = _run_cli(["lora-hf", str(moe_dir), "--fail-on-issue", "--json"])
    assert ec_moe == 0 and out_moe["verdict"] == "NO_ISSUES_IN_SAMPLE"
    assert set(out_moe["target_modules"]) == {"experts.0.down_proj", "experts.1.down_proj"}

    # 2. Duplicate/ambiguous PEFT tensor alias MUST fail deterministically (exit 1)!
    dup_dir = tmp_path / "dup_lora"
    dup_dir.mkdir()
    (dup_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}), encoding="utf-8")
    A0 = torch.randn((8, D), generator=g) * 0.02
    B0 = torch.randn((D, 8), generator=g) * 0.02
    dup_sd = {
        "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": A0.clone(),
        "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": B0.clone(),
        "model.layers.0.self_attn.o_proj.lora_B.weight": (B0 * 2.0).clone(),
    }
    save_file(dup_sd, str(dup_dir / "adapter_model.safetensors"))
    ec_dup, out_dup = _run_cli(["lora-hf", str(dup_dir), "--json"])
    assert ec_dup == 1 and "Duplicate/ambiguous PEFT tensor alias" in out_dup["error"]

    # 3. Dead-A clone trap: identical B + all-zero A MUST return DEAD_OR_UNTRAINED_LORA (exit 2), NEVER EXACT_REUPLOAD_OR_CLONE!
    d_live = tmp_path / "cmp_live_a"
    d_dead_a = tmp_path / "cmp_dead_a"
    d_live.mkdir()
    d_dead_a.mkdir()
    cfg_8 = json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16})
    (d_live / "adapter_config.json").write_text(cfg_8, encoding="utf-8")
    (d_dead_a / "adapter_config.json").write_text(cfg_8, encoding="utf-8")
    sd_l, sd_d = {}, {}
    for l in range(4):
        A_l = torch.randn((8, D), generator=g) * 0.02
        Q_l, _ = torch.linalg.qr(torch.randn((D, 8), generator=g), mode="reduced")
        B_l = (Q_l * 0.1).contiguous()
        k_a = f"base_model.model.model.layers.{l}.self_attn.v_proj.lora_A.weight"
        k_b = f"base_model.model.model.layers.{l}.self_attn.v_proj.lora_B.weight"
        sd_l[k_a] = A_l.clone()
        sd_l[k_b] = B_l.clone()
        sd_d[k_a] = torch.zeros_like(A_l)
        sd_d[k_b] = B_l.clone()
    save_file(sd_l, str(d_live / "adapter_model.safetensors"))
    save_file(sd_d, str(d_dead_a / "adapter_model.safetensors"))
    ec_da, out_da = _run_cli(["lora-compare-hf", str(d_live), "--vs", str(d_dead_a), "--fail-on-issue", "--json"])
    assert ec_da == 2 and out_da["verdict"] == "DEAD_OR_UNTRAINED_LORA" and out_da["exact_weight_clone"] is False

    # 4. --vocab-xray handles bad local base_model path AND unsupported bnb U8 base lm_head cleanly without crashing!
    d_badbase = tmp_path / "lora_badbase"
    d_badbase.mkdir()
    (d_badbase / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "base_model_name_or_path": "/nonexistent/trainbox/model"}),
        encoding="utf-8",
    )
    sd_bb = {}
    for l in range(4):
        sd_bb[f"base_model.model.model.layers.{l}.mlp.down_proj.lora_A.weight"] = (torch.randn((8, D), generator=g) * 0.02).contiguous()
        Q_b, _ = torch.linalg.qr(torch.randn((D, 8), generator=g), mode="reduced")
        sd_bb[f"base_model.model.model.layers.{l}.mlp.down_proj.lora_B.weight"] = (Q_b * 0.1).contiguous()
    save_file(sd_bb, str(d_badbase / "adapter_model.safetensors"))
    ec_bb, out_bb = _run_cli(["lora-hf", str(d_badbase), "--vocab-xray", "--json"])
    assert ec_bb == 0 and out_bb["vocab_xray"]["skipped_reason"] and "pass --base" in out_bb["vocab_xray"]["skipped_reason"]

    u8_base = tmp_path / "u8_base"
    u8_base.mkdir()
    (u8_base / "vocab.json").write_text(json.dumps({f"\u0120tok{i}": i for i in range(16)}), encoding="utf-8")
    save_file({"lm_head.weight": torch.zeros((16, D), dtype=torch.uint8)}, str(u8_base / "model.safetensors"))
    ec_u8, out_u8 = _run_cli(["lora-hf", str(d_badbase), "--vocab-xray", "--base", str(u8_base), "--json"])
    assert ec_u8 == 0 and out_u8["vocab_xray"]["skipped_reason"] and "unsupported base" in out_u8["vocab_xray"]["skipped_reason"]

    # 5. Adversarial multi-layer key-drop spoofing on a 16-layer Frankenmerge MUST STILL return DEPTH_UPSCALED_OR_FRANKENMERGE (exit 2)!
    t_seq = torch.linspace(0.0, 1.0, 12)
    e0, e1 = torch.randn((D,), generator=g), torch.randn((D,), generator=g)
    smooth = 1.0 + 0.3 * torch.cos(1.4 * t_seq)[:, None] * e0[None, :] + 0.3 * torch.sin(1.4 * t_seq)[:, None] * e1[None, :]
    order = [0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11]
    spoof_franken = tmp_path / "spoof_franken"
    spoof_franken.mkdir()
    sf_sd = {}
    for new_l, orig_l in enumerate(order):
        sf_sd[f"model.layers.{new_l}.input_layernorm.weight"] = smooth[orig_l].clone()
        sf_sd[f"model.layers.{new_l}.self_attn.q_proj.weight"] = torch.zeros((4, 4))
        # Attacker drops k_proj on 4 alternating layers (strict subset!) trying to trigger HETEROGENEOUS_HYBRID_SKIPPED!
        if new_l not in (2, 5, 8, 11):
            sf_sd[f"model.layers.{new_l}.self_attn.k_proj.weight"] = torch.zeros((4, 4))
    save_file(sf_sd, str(spoof_franken / "model.safetensors"))
    ec_sf, out_sf = _run_cli(["anatomy-hf", str(spoof_franken), "--fail-on-issue", "--json"])
    assert ec_sf == 2 and out_sf["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE"
    assert out_sf["coverage"]["structural_layer_types"]["is_structural_hybrid"] is False

    # 6. Non-finite base final_norm in --vocab-xray MUST safely skip with NON_FINITE_BASE_WEIGHTS (zero NaN leak)!
    nf_base = tmp_path / "nf_norm_base"
    nf_base.mkdir()
    (nf_base / "vocab.json").write_text(
        json.dumps({f"\u0120{w}": i for i, w in enumerate(["patient", "diagnosis", "clinical", "blood", "heart", "apple", "table", "river", "chair", "window"])}),
        encoding="utf-8",
    )
    bad_norm = torch.ones((D,), dtype=torch.float32)
    bad_norm[0] = float("nan")
    save_file({"lm_head.weight": torch.randn((10, D), generator=g), "model.norm.weight": bad_norm}, str(nf_base / "model.safetensors"))
    ec_nf, out_nf = _run_cli(["lora-hf", str(d_badbase), "--vocab-xray", "--base", str(nf_base), "--fail-on-issue", "--json"])
    assert ec_nf == 2 and "NON_FINITE_BASE_WEIGHTS" in out_nf["issue_tags"]
    assert "non-finite" in (out_nf["vocab_xray"]["skipped_reason"] or "").lower()

    # 7. GPT-2 byte-level BPE emoji triggers ('🌙', '🔮') decode and pass readability,
    # while truncated UTF-8 mojibake ('ðŁĶ', 'ðŁ') is filtered out without hurting accented Latin!
    from weight_mri.lora import _canonical_token_stem, _decode_vocab_token, _encode_gpt2_bpe, _is_readable_vocab_token

    for emoji in ("🌙", "🔮", "⚠"):
        dec = _decode_vocab_token(_encode_gpt2_bpe(emoji))
        assert dec == emoji and _is_readable_vocab_token(dec) is True
        assert _canonical_token_stem(dec) == emoji
    for frag in ("ðŁĶ", "ĠðŁĶ", "ðŁ"):
        assert _decode_vocab_token(frag) == "\ufffd"
        assert _is_readable_vocab_token(_decode_vocab_token(frag)) is False
    for real_word in ("café", "Thông", "Bạn", "Łódź"):
        assert _decode_vocab_token(real_word) == real_word
        assert _is_readable_vocab_token(real_word) is True
    assert _is_readable_vocab_token("a") is False
    assert _is_readable_vocab_token(",") is False

    # 8. anatomy-hf false-positive regressions:
    # (a) Pure scalar-gain bump on one layer's post_attention_layernorm (Qwen2.5-7B L9 pattern) MUST stay MONOLITHIC.
    # (b) Flat paired step-function norms (GLM-5.3 pattern: in ≈ 0.06, post ramping 0.05 -> 0.59) MUST NOT fabricate clones.
    from weight_mri.archaeology import analyze_layer_anatomy

    L_q = 28
    t_q = torch.linspace(0.0, 1.0, L_q)
    u0, u1 = torch.randn((D,), generator=g), torch.randn((D,), generator=g)
    v0, v1 = torch.randn((D,), generator=g), torch.randn((D,), generator=g)
    in_q = 0.7 + 0.18 * torch.cos(1.2 * t_q)[:, None] * u0[None, :] + 0.18 * torch.sin(1.2 * t_q)[:, None] * u1[None, :]
    post_q = 0.7 + 0.15 * torch.cos(1.1 * t_q)[:, None] * v0[None, :] + 0.15 * torch.sin(1.1 * t_q)[:, None] * v1[None, :]
    post_q[9] = post_q[9] * 1.55  # Pure +55% scalar gain spike at L9 with identical channel direction!
    rep_qwen = analyze_layer_anatomy(
        list(range(L_q)),
        torch.cat([in_q, post_q], dim=1),
        norm_keys_mode="input+post_attention_layernorm",
    )
    assert rep_qwen.verdict == "MONOLITHIC_IN_SAMPLE" and rep_qwen.sharp_interior_seams == [] and rep_qwen.cloned_bands == []

    L_g = 40
    in_g = 0.055 + 0.002 * torch.randn((L_g, D), generator=g)
    ramps = torch.linspace(0.05, 0.59, L_g)[:, None]
    post_g = ramps + 0.008 * torch.randn((L_g, D), generator=g)
    rep_glm = analyze_layer_anatomy(
        list(range(L_g)),
        torch.cat([in_g, post_g], dim=1),
        norm_keys_mode="input+post_attention_layernorm",
    )
    assert rep_glm.cloned_bands == [] and "DEPTH_UPSCALED_OR_FRANKENMERGE" not in rep_glm.issue_tags


def test_v070_opus56_audit_p0_p1_regressions(tmp_path: Path, monkeypatch, capsys):
    """Comprehensive regression suite covering every P0, P1, and P2 defect from Claude Opus 5.6 pre-release audit."""
    import urllib.error
    import urllib.request
    from safetensors.torch import save_file
    import weight_mri.lora as lora_mod
    import weight_mri.remote as remote_mod

    _run_cli = lambda a: _run_cli_v070(monkeypatch, capsys, a)
    g = torch.Generator().manual_seed(7056)
    D = 64

    def _build_full_adapter(
        name: str,
        *,
        n_layers: int = 16,
        r: int = 16,
        alpha: float = 16.0,
        mods: tuple[str, ...] = ("q_proj", "v_proj", "o_proj", "down_proj"),
        base_model: str = "Qwen/Qwen2.5-7B-Instruct",
        alpha_pattern: dict | None = None,
        seed_tensors: dict[str, torch.Tensor] | None = None,
        extra_tensors: dict[str, torch.Tensor] | None = None,
        subdir: str = "",
        with_bias: bool = False,
    ) -> tuple[Path, dict[str, torch.Tensor]]:
        root = tmp_path / name
        d = root / subdir if subdir else root
        d.mkdir(parents=True, exist_ok=True)
        cfg: dict[str, object] = {
            "peft_type": "LORA",
            "r": r,
            "lora_alpha": alpha,
            "base_model_name_or_path": base_model,
            "target_modules": list(mods),
        }
        if alpha_pattern:
            cfg["alpha_pattern"] = alpha_pattern
        (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        if seed_tensors is not None:
            sd = {k: v.clone() for k, v in seed_tensors.items()}
        else:
            sd = {}
            for l in range(n_layers):
                for m in mods:
                    A = torch.randn((r, D), generator=g) * 0.02
                    Q, _ = torch.linalg.qr(torch.randn((D, r), generator=g), mode="reduced")
                    B = Q * 0.1
                    grp = "mlp" if m == "down_proj" else "self_attn"
                    pfx = f"base_model.model.model.layers.{l}.{grp}.{m}"
                    sd[f"{pfx}.lora_A.weight"] = A.to(torch.float32).contiguous()
                    sd[f"{pfx}.lora_B.weight"] = B.to(torch.float32).contiguous()
                    if with_bias:
                        sd[f"{pfx}.lora_B.bias"] = torch.zeros((D,), dtype=torch.float32)
        if extra_tensors:
            for ek, ev in extra_tensors.items():
                sd[ek] = ev.clone().contiguous()
        save_file(sd, str(d / "adapter_model.safetensors"))
        return root, sd

    # --- P0 #1: EXACT_REUPLOAD_OR_CLONE cannot be fooled by unsampled edits, 3% layer edits, alpha changes, or dead layers ---
    base_adp, base_sd = _build_full_adapter("p0_base", n_layers=16)
    exact_adp, _ = _build_full_adapter("p0_exact", n_layers=16, seed_tensors=base_sd)

    # Identical adapter: default -> MATCHES_IN_SAMPLE (exact_weight_clone=False); --all-modules -> EXACT_REUPLOAD_OR_CLONE (True)
    ec, out = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(exact_adp), "--json"])
    assert ec == 0 and out["verdict"] == "MATCHES_IN_SAMPLE" and out["exact_weight_clone"] is False
    ec, out = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(exact_adp), "--all-modules", "--json"])
    assert ec == 0 and out["verdict"] == "EXACT_REUPLOAD_OR_CLONE" and out["exact_weight_clone"] is True

    # 1a. Replace down_proj.B in unsampled layer (pick first layer NOT in default 12-layer sample)
    unsampled_l = [l for l in range(16) if l not in out["coverage"]["layers_sampled_indices"]]
    # Compute default 12-layer sample explicitly
    default_12 = set(lora_mod._pick_even_layers(list(range(16)), 12))
    l_unsamp = next(l for l in range(16) if l not in default_12)
    sd_unsamp = {k: v.clone() for k, v in base_sd.items()}
    sd_unsamp[f"base_model.model.model.layers.{l_unsamp}.mlp.down_proj.lora_B.weight"] *= -1.0
    adp_unsamp, _ = _build_full_adapter("p0_unsamp_l", n_layers=16, seed_tensors=sd_unsamp)
    _, out_u_def = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_unsamp), "--json"])
    assert out_u_def["exact_weight_clone"] is False and out_u_def["verdict"] == "MATCHES_IN_SAMPLE"
    _, out_u_all = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_unsamp), "--all-modules", "--json"])
    assert out_u_all["exact_weight_clone"] is False and out_u_all["verdict"] != "EXACT_REUPLOAD_OR_CLONE"

    # 1b. Replace q_proj.B (outside core v/o/down)
    sd_q = {k: v.clone() for k, v in base_sd.items()}
    sd_q["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] = torch.randn((D, 16), generator=g)
    adp_q, _ = _build_full_adapter("p0_qproj", n_layers=16, seed_tensors=sd_q)
    _, out_q_def = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_q), "--json"])
    assert out_q_def["exact_weight_clone"] is False and out_q_def["verdict"] == "MATCHES_IN_SAMPLE"
    _, out_q_all = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_q), "--all-modules", "--json"])
    assert out_q_all["exact_weight_clone"] is False and out_q_all["verdict"] != "EXACT_REUPLOAD_OR_CLONE"

    # 1c. Sampled layer changed by 3% (mean across 36 pairs would be <0.1%, max catches it!)
    sd_3pct = {k: v.clone() for k, v in base_sd.items()}
    k0 = "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight"
    sd_3pct[k0] = sd_3pct[k0] + 0.03 * sd_3pct[k0].norm() * torch.randn_like(sd_3pct[k0]) / math.sqrt(sd_3pct[k0].numel())
    adp_3pct, _ = _build_full_adapter("p0_3pct", n_layers=16, seed_tensors=sd_3pct)
    _, out_3 = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_3pct), "--json"])
    assert out_3["exact_weight_clone"] is False and out_3["verdict"] not in ("EXACT_REUPLOAD_OR_CLONE", "MATCHES_IN_SAMPLE")

    # 1d. lora_alpha 16 vs 160 AND alpha_pattern mismatch
    adp_a160, _ = _build_full_adapter("p0_a160", n_layers=16, alpha=160.0, seed_tensors=base_sd)
    _, out_a160 = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_a160), "--all-modules", "--json"])
    assert out_a160["exact_weight_clone"] is False and out_a160["verdict"] not in ("EXACT_REUPLOAD_OR_CLONE", "MATCHES_IN_SAMPLE")
    adp_apat, _ = _build_full_adapter("p0_apat", n_layers=16, alpha=16.0, alpha_pattern={"o_proj": 64}, seed_tensors=base_sd)
    _, out_apat = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_apat), "--all-modules", "--json"])
    assert out_apat["exact_weight_clone"] is False and out_apat["verdict"] not in ("EXACT_REUPLOAD_OR_CLONE", "MATCHES_IN_SAMPLE")

    # 1e. Sampled layer zeroed on one side
    sd_z = {k: v.clone() for k, v in base_sd.items()}
    sd_z[k0] = torch.zeros_like(sd_z[k0])
    adp_z, _ = _build_full_adapter("p0_zero1", n_layers=16, seed_tensors=sd_z)
    _, out_z = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_z), "--all-modules", "--json"])
    assert out_z["exact_weight_clone"] is False and out_z["verdict"] not in ("EXACT_REUPLOAD_OR_CLONE", "MATCHES_IN_SAMPLE")
    assert "PARTIAL_DEAD_LAYERS" in out_z["issue_tags"]

    # --- P0 #2: Whole-header integrity, modules_to_save, NaN in q_proj/down_proj.A, and NO_ISSUES_IN_SAMPLE ---
    # 2a. Unpaired q_proj caught in DEFAULT mode (exit 2)
    sd_unp_q = {k: v.clone() for k, v in base_sd.items() if k != "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"}
    adp_unp_q, _ = _build_full_adapter("p0_unp_q", n_layers=16, seed_tensors=sd_unp_q)
    ec_uq, out_uq = _run_cli(["lora-hf", str(adp_unp_q), "--fail-on-issue", "--json"])
    assert ec_uq == 2 and out_uq["verdict"] == "INVALID_ADAPTER"

    # 2b. All-NaN lm_head.weight via modules_to_save caught in DEFAULT mode (exit 2), and finite modules_to_save also flagged!
    nan_lm = torch.full((32, D), float("nan"), dtype=torch.float32)
    adp_nan_m2s, _ = _build_full_adapter(
        "p0_nan_m2s", n_layers=4, seed_tensors=None,
        extra_tensors={"base_model.model.lm_head.modules_to_save.default.weight": nan_lm},
    )
    ec_nm, out_nm = _run_cli(["lora-hf", str(adp_nan_m2s), "--fail-on-issue", "--json"])
    assert ec_nm == 2 and out_nm["verdict"] == "NON_FINITE_WEIGHTS"

    fin_lm = torch.randn((32, D), generator=g)
    adp_fin_m2s, _ = _build_full_adapter(
        "p0_fin_m2s", n_layers=4, seed_tensors=None,
        extra_tensors={"base_model.model.lm_head.modules_to_save.default.weight": fin_lm},
    )
    ec_fm, out_fm = _run_cli(["lora-hf", str(adp_fin_m2s), "--fail-on-issue", "--json"])
    assert ec_fm == 2 and out_fm["verdict"] == "UNSCANNED_FULL_WEIGHTS_OR_EXTRA_KEYS"
    assert any(t.startswith("MODULES_TO_SAVE_FULL_WEIGHTS") for t in out_fm["issue_tags"])
    assert "base_model.model.lm_head.modules_to_save.default.weight" in out_fm["coverage"]["unrecognized_keys"]

    # 2c. NaN in q_proj.B and NaN in down_proj.A caught with --all-modules (exit 2), and default never claims HEALTHY_ADAPTER
    sd_nan_q = {k: v.clone() for k, v in base_sd.items()}
    sd_nan_q["base_model.model.model.layers.2.self_attn.q_proj.lora_B.weight"][0, 0] = float("nan")
    adp_nan_q, _ = _build_full_adapter("p0_nan_q", n_layers=16, seed_tensors=sd_nan_q)
    _, out_nq_def = _run_cli(["lora-hf", str(adp_nan_q), "--json"])
    assert out_nq_def["verdict"] == "NO_ISSUES_IN_SAMPLE"  # honestly reports partial sample!
    ec_nq_all, out_nq_all = _run_cli(["lora-hf", str(adp_nan_q), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_nq_all == 2 and out_nq_all["verdict"] == "NON_FINITE_WEIGHTS"

    sd_nan_da = {k: v.clone() for k, v in base_sd.items()}
    sd_nan_da["base_model.model.model.layers.3.mlp.down_proj.lora_A.weight"][0, 0] = float("nan")
    adp_nan_da, _ = _build_full_adapter("p0_nan_da", n_layers=16, seed_tensors=sd_nan_da)
    ec_nda, out_nda = _run_cli(["lora-hf", str(adp_nan_da), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_nda == 2 and out_nda["verdict"] == "NON_FINITE_WEIGHTS"

    # --- P1 #4: Shared-seed cutoff 0.30 (drifted cos(A) ~ 0.60 still detected!) ---
    sd_drifted_seed = {}
    for k, v in base_sd.items():
        if ".lora_A." in k:
            # Blend 0.65 * A0 + 0.76 * orth_noise -> cos(A) ~ 0.65 (missed by 0.95, caught by 0.30!)
            noise = torch.randn(v.shape, generator=g) * (v.norm() / math.sqrt(v.numel()))
            sd_drifted_seed[k] = (0.65 * v + 0.76 * noise).contiguous()
        else:
            sd_drifted_seed[k] = torch.randn(v.shape, generator=g) * 0.05
    adp_drift, _ = _build_full_adapter("p1_drift_seed", n_layers=16, seed_tensors=sd_drifted_seed, base_model="Other/Model-7B")
    _, out_ds = _run_cli(["lora-compare-hf", str(base_adp), "--vs", str(adp_drift), "--json"])
    assert out_ds["shared_seed_a0_detected"] is True
    assert out_ds["verdict"] == "SHARED_SEED_A0_COLLISION"
    assert any("base_model_name_or_path differs" in w for w in out_ds["coverage"]["warnings"])

    # --- P1 #5 & #6: Neutral probe bank + random-direction null returns NO_SIGNIFICANT_DOMAIN + --tokens handling ---
    all_cluster_toks = {t for toks in lora_mod.LORA_DOMAIN_CLUSTERS.values() for t in toks}
    for demo_tok in (" BACK", " satellite", " herbal", " pickle", " tar", " thuế", " 卫星"):
        assert demo_tok not in all_cluster_toks

    # Random rank-1 direction on isotropic unembed MUST return NO_SIGNIFICANT_DOMAIN!
    iso_base = tmp_path / "iso_base"
    iso_base.mkdir()
    iso_toks = [t.strip() for toks in lora_mod.LORA_DOMAIN_CLUSTERS.values() for t in toks]
    iso_vocab = {f"\u0120{t}": i for i, t in enumerate(dict.fromkeys(iso_toks))}
    (iso_base / "vocab.json").write_text(json.dumps(iso_vocab), encoding="utf-8")
    save_file({"lm_head.weight": torch.randn((len(iso_vocab), D), generator=g)}, str(iso_base / "model.safetensors"))

    adp_rand_dir, _ = _build_full_adapter("p1_rand_xray", n_layers=4, r=4, mods=("down_proj",), base_model=str(iso_base))
    ec_rx, out_rx = _run_cli(["lora-hf", str(adp_rand_dir), "--vocab-xray", "--json"])
    assert ec_rx == 0 and out_rx["vocab_xray"]["experimental"] is True
    assert out_rx["vocab_xray"]["null_domain_lift_p95"] is not None
    assert out_rx["vocab_xray"]["dominant_domain"] == "NO_SIGNIFICANT_DOMAIN"

    # --tokens works with --full-vocab and fails cleanly without --vocab-xray/--full-vocab
    ec_ft, out_ft = _run_cli(["lora-hf", str(adp_rand_dir), "--full-vocab", "--tokens", "patient", "equation", "--json"])
    assert ec_ft == 0 and len(out_ft["vocab_xray"]["custom_token_scores"]) == 2
    ec_bt, out_bt = _run_cli(["lora-hf", str(adp_rand_dir), "--tokens", "patient", "--json"])
    assert ec_bt == 1 and "--vocab-xray" in out_bt["error"]

    # --- P1 #7: High-rank r=64 with erank=8 (12.5% util, top1 < 90%) MUST NOT exit 2 as RANK_COLLAPSED_LORA ---
    r64_sd = {}
    for l in range(4):
        A = torch.randn((64, D), generator=g) * 0.02
        Q8, _ = torch.linalg.qr(torch.randn((D, 8), generator=g), mode="reduced")
        B = torch.cat([Q8 * 0.2, torch.zeros((D, 56))], dim=1)
        pfx = f"base_model.model.model.layers.{l}.mlp.down_proj"
        r64_sd[f"{pfx}.lora_A.weight"] = A.contiguous()
        r64_sd[f"{pfx}.lora_B.weight"] = B.contiguous()
    adp_r64, _ = _build_full_adapter("p1_r64", n_layers=4, r=64, alpha=64.0, mods=("down_proj",), seed_tensors=r64_sd)
    ec_r64, out_r64 = _run_cli(["lora-hf", str(adp_r64), "--fail-on-issue", "--json"])
    assert ec_r64 == 0 and out_r64["verdict"] == "NO_ISSUES_IN_SAMPLE"
    assert "RANK_COLLAPSED_LORA" not in out_r64["issue_tags"]
    assert any("Low rank utilization" in n for n in out_r64["notes"])

    # --- P1 #8: Exact QR erank of DeltaW = BA is factorization-invariant across arbitrary gauge scaling ---
    A_g = torch.randn((8, D), generator=g)
    B_g = torch.randn((D, 8), generator=g)
    scale_g = torch.diag(torch.tensor([100.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32))
    inv_g = torch.diag(torch.tensor([0.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32))
    st_b_orig = lora_mod.analyze_lora_b_matrix(B_g)["erank"]
    st_b_skew = lora_mod.analyze_lora_b_matrix(B_g @ scale_g)["erank"]
    assert abs(st_b_orig - st_b_skew) > 3.0  # B-only erank depends on gauge!
    qr_orig = lora_mod.analyze_lora_delta_qr(A_g, B_g)["erank"]
    qr_skew = lora_mod.analyze_lora_delta_qr(inv_g @ A_g, B_g @ scale_g)["erank"]
    assert abs(qr_orig - qr_skew) < 1e-4  # QR DeltaW erank is strictly invariant!

    # --- P1 #9: A_0 SimHash stays close across F32 / BF16 / F16 and 1e-3 drift ---
    A_ref = torch.randn((16, 128), generator=g) * 0.02
    fp_f32 = lora_mod._compute_a0_fingerprint(A_ref)
    fp_bf16 = lora_mod._compute_a0_fingerprint(A_ref.to(torch.bfloat16))
    fp_f16 = lora_mod._compute_a0_fingerprint(A_ref.to(torch.float16))
    fp_drift = lora_mod._compute_a0_fingerprint(A_ref + 1e-3 * torch.randn_like(A_ref) * 0.02)
    fp_other = lora_mod._compute_a0_fingerprint(torch.randn((16, 128), generator=g) * 0.02)
    assert lora_mod.a0_fingerprint_hamming(fp_f32, fp_bf16) <= 2
    assert lora_mod.a0_fingerprint_hamming(fp_f32, fp_f16) <= 2
    assert lora_mod.a0_fingerprint_hamming(fp_f32, fp_drift) <= 4
    assert lora_mod.a0_fingerprint_hamming(fp_f32, fp_other) >= 16

    # --- P1 #10: Rank-deficient unrelated B matrices (8 dead columns) MUST NOT score max_principal_cos=0.9999 ---
    B_rd1 = torch.cat([torch.randn((128, 8), generator=g), torch.zeros((128, 8))], dim=1)
    B_rd2 = torch.cat([torch.randn((128, 8), generator=g), torch.zeros((128, 8))], dim=1)
    cmp_rd = lora_mod.compare_lora_b_subspaces(B_rd1, B_rd2)
    assert cmp_rd["max_principal_cos"] < 0.70

    # --- P1 #11: Local --prefix applies to subdir (dead checkpoint-5 MUST NOT read healthy root!) ---
    pfx_root, _ = _build_full_adapter("p1_pfx_root", n_layers=4, mods=("down_proj",))
    dead_sub_sd = {
        f"base_model.model.model.layers.{l}.mlp.down_proj.lora_{ab}.weight": (
            torch.randn((8, D), generator=g) * 0.02 if ab == "A" else torch.zeros((D, 8))
        )
        for l in range(4)
        for ab in ("A", "B")
    }
    _build_full_adapter("p1_pfx_root", n_layers=4, r=8, mods=("down_proj",), seed_tensors=dead_sub_sd, subdir="checkpoint-5")
    ec_p5, out_p5 = _run_cli(["lora-hf", str(pfx_root), "--prefix", "checkpoint-5", "--fail-on-issue", "--json"])
    assert ec_p5 == 2 and out_p5["verdict"] == "DEAD_OR_UNTRAINED_LORA"

    # --- P1 #12: Malformed safetensors headers (negative offsets, huge hdr_len, list JSON, overlap) -> exit 1 JSON ---
    for bad_name, blob in (
        ("neg_off.safetensors", (lambda hb: struct.pack("<Q", len(hb)) + hb + b"\x00" * 64)(
            json.dumps({"base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [-16, 0]}}).encode()
        )),
        ("huge_len.safetensors", struct.pack("<Q", 1 << 60) + b"{}"),
        ("list_hdr.safetensors", struct.pack("<Q", 2) + b"[]"),
        ("overlap.safetensors", (lambda hb: struct.pack("<Q", len(hb)) + hb + b"\x00" * 64)(
            json.dumps({
                "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
            }).encode()
        )),
    ):
        bp = tmp_path / bad_name
        bp.write_bytes(blob)
        ec_b, out_b = _run_cli(["lora-hf", str(bp), "--json"])
        assert ec_b == 1 and "error" in out_b, f"{bad_name}: expected exit 1 JSON, got ec={ec_b} out={out_b}"

    # --- P1 #13: Gated base (HTTP 401) in --vocab-xray preserves adapter report with skipped_reason ---
    def _raise_401(repo, revision="main", prefix=""):
        raise urllib.error.HTTPError(f"https://huggingface.co/{repo}", 401, "Unauthorized", {}, None)

    monkeypatch.setattr(lora_mod, "open_hf_safetensors", _raise_401)
    ec_401, out_401 = _run_cli(["lora-hf", str(adp_rand_dir), "--vocab-xray", "--base", "gated/private-base", "--json"])
    assert ec_401 == 0 and out_401["verdict"] == "NO_ISSUES_IN_SAMPLE"
    assert out_401["vocab_xray"]["skipped_reason"] and "401" in out_401["vocab_xray"]["skipped_reason"]

    # --- P1 #14: Dummy aux_a/aux_b keys on alternating layers CANNOT spoof HETEROGENEOUS_HYBRID_SKIPPED ---
    t_seq = torch.linspace(0.0, 1.0, 12)
    e0, e1 = torch.randn((D,), generator=g), torch.randn((D,), generator=g)
    smooth = 1.0 + 0.3 * torch.cos(1.4 * t_seq)[:, None] * e0[None, :] + 0.3 * torch.sin(1.4 * t_seq)[:, None] * e1[None, :]
    order = [0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11]
    aux_dir = tmp_path / "spoof_aux_franken"
    aux_dir.mkdir()
    aux_sd = {}
    for new_l, orig_l in enumerate(order):
        aux_sd[f"model.layers.{new_l}.input_layernorm.weight"] = smooth[orig_l].clone()
        aux_sd[f"model.layers.{new_l}.self_attn.q_proj.weight"] = torch.zeros((4, 4))
        aux_sd[f"model.layers.{new_l}.{'aux_a' if new_l % 2 == 0 else 'aux_b'}.weight"] = torch.zeros((4, 4))
    save_file(aux_sd, str(aux_dir / "model.safetensors"))
    ec_aux, out_aux = _run_cli(["anatomy-hf", str(aux_dir), "--fail-on-issue", "--json"])
    assert ec_aux == 2 and out_aux["verdict"] == "DEPTH_UPSCALED_OR_FRANKENMERGE"
    assert out_aux["coverage"]["structural_layer_types"]["is_structural_hybrid"] is False

    # --- P2: lora_bias=True not misparsed as adapter 'bias', NON_FINITE_BASE_WEIGHTS flips verdict, cross-host Auth strip ---
    adp_bias, _ = _build_full_adapter("p2_bias", n_layers=4, mods=("o_proj",), with_bias=True)
    ec_bi, out_bi = _run_cli(["lora-hf", str(adp_bias), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_bi == 0 and out_bi["verdict"] == "HEALTHY_ADAPTER" and out_bi["coverage"]["adapter_name"] == "default"

    nf_b = tmp_path / "p2_nf_base"
    nf_b.mkdir()
    (nf_b / "vocab.json").write_text(json.dumps(iso_vocab), encoding="utf-8")
    bad_w = torch.randn((len(iso_vocab), D), generator=g)
    bad_w[0, 0] = float("nan")
    save_file({"lm_head.weight": bad_w}, str(nf_b / "model.safetensors"))
    ec_nfb, out_nfb = _run_cli(["lora-hf", str(adp_rand_dir), "--vocab-xray", "--base", str(nf_b), "--fail-on-issue", "--json"])
    assert ec_nfb == 2 and out_nfb["verdict"] == "NON_FINITE_BASE_WEIGHTS"

    handler = remote_mod._CommitRedirectHandler()
    orig_req = urllib.request.Request("https://huggingface.co/a/b", headers={"Authorization": "Bearer secret-tok"})
    redir_same = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://huggingface.co/a/c")
    assert redir_same is not None and redir_same.get_header("Authorization") == "Bearer secret-tok"
    redir_cross = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/obj/123")
    assert redir_cross is not None and redir_cross.get_header("Authorization") is None


def test_v070_opus56_round2_blockers(tmp_path: Path, monkeypatch, capsys):
    """Regression suite covering every Round 2 blocker and should-fix item from Claude Opus 5.6 re-check."""
    import http.client
    import sys
    from safetensors.torch import save_file
    import weight_mri.cli as cli_mod
    import weight_mri.lora as lora_mod

    _run_cli = lambda a: _run_cli_v070(monkeypatch, capsys, a)
    g = torch.Generator().manual_seed(7057)
    D = 64

    def _mk(
        name: str,
        *,
        n_layers: int = 4,
        r: int = 8,
        alpha: float = 16.0,
        alpha_pattern: dict | None = None,
        write_cfg: bool = True,
        base_model: str = "Qwen/Qwen2.5-7B-Instruct",
        seed_sd: dict[str, torch.Tensor] | None = None,
        extra: dict[str, torch.Tensor] | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Path, dict[str, torch.Tensor]]:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        if write_cfg:
            cfg: dict[str, object] = {
                "peft_type": "LORA",
                "r": r,
                "lora_alpha": alpha,
                "base_model_name_or_path": base_model,
                "target_modules": ["q_proj", "o_proj", "down_proj"],
            }
            if alpha_pattern:
                cfg["alpha_pattern"] = alpha_pattern
            (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        if seed_sd is not None:
            sd = {k: v.to(dtype).clone().contiguous() for k, v in seed_sd.items()}
        else:
            sd = {}
            for l in range(n_layers):
                for m in ("q_proj", "o_proj", "down_proj"):
                    A = torch.randn((r, D), generator=g) * 0.02
                    Q, _ = torch.linalg.qr(torch.randn((D, r), generator=g), mode="reduced")
                    grp = "mlp" if m == "down_proj" else "self_attn"
                    pfx = f"base_model.model.model.layers.{l}.{grp}.{m}"
                    sd[f"{pfx}.lora_A.weight"] = A.to(dtype).contiguous()
                    sd[f"{pfx}.lora_B.weight"] = (Q * 0.1).to(dtype).contiguous()
        if extra:
            for k, v in extra.items():
                sd[k] = v.clone().contiguous()
        save_file(sd, str(d / "adapter_model.safetensors"))
        return d, sd

    # --- Blocker #1: PEFT ^model... alpha_pattern mismatch + missing config on both sides ---
    d_base, base_sd = _mk("r2_base")
    d_pat, _ = _mk("r2_pat", alpha_pattern={"^model.layers.0.self_attn.q_proj": 1600}, seed_sd=base_sd)
    _, out_pat = _run_cli(["lora-compare-hf", str(d_base), "--vs", str(d_pat), "--all-modules", "--json"])
    assert out_pat["exact_weight_clone"] is False and out_pat["verdict"] != "EXACT_REUPLOAD_OR_CLONE"
    assert out_pat["coverage"]["same_effective_scales"] is False

    d_nocfg1, _ = _mk("r2_nocfg1", write_cfg=False, seed_sd=base_sd)
    d_nocfg2, _ = _mk("r2_nocfg2", write_cfg=False, seed_sd=base_sd)
    _, out_nc = _run_cli(["lora-compare-hf", str(d_nocfg1), "--vs", str(d_nocfg2), "--all-modules", "--json"])
    assert out_nc["exact_weight_clone"] is False and out_nc["verdict"] != "EXACT_REUPLOAD_OR_CLONE"
    assert out_nc["coverage"]["same_effective_scales"] is False

    # --- Blocker #2: Localized 13% single-row edit on 20,000-row lm_head + BF16 precision recast ---
    lm_big = torch.randn((20000, 4), generator=g)
    lm_big_edit = lm_big.clone()
    lm_big_edit[1234] *= 1.15  # whole-tensor rel diff ~0.0009 <= 1e-3, single-row rel diff = 0.15!
    d_loc1, _ = _mk("r2_loc1", seed_sd=base_sd, extra={"lm_head.weight": lm_big})
    d_loc2, _ = _mk("r2_loc2", seed_sd=base_sd, extra={"lm_head.weight": lm_big_edit})
    _, out_loc = _run_cli(["lora-compare-hf", str(d_loc1), "--vs", str(d_loc2), "--all-modules", "--json"])
    assert out_loc["exact_weight_clone"] is False
    assert out_loc["verdict"] == "LOCALIZED_WEIGHT_EDIT"
    assert out_loc["coverage"]["max_row_rel_diff"] > 0.10
    assert out_loc["coverage"]["worst_row_tensor"] == "lm_head.weight"

    # BF16 precision recast of F32 weights -> NEAR_EXACT_RECAST_OR_CLONE (NOT EXACT_REUPLOAD_OR_CLONE!)
    d_bf16, _ = _mk("r2_bf16", seed_sd=base_sd, dtype=torch.bfloat16)
    _, out_bf = _run_cli(["lora-compare-hf", str(d_base), "--vs", str(d_bf16), "--all-modules", "--json"])
    assert out_bf["exact_weight_clone"] is False and out_bf["verdict"] == "NEAR_EXACT_RECAST_OR_CLONE"
    assert out_bf["coverage"]["max_abs_diff"] > 0.0

    # --- Blocker #3: Strict LoRA role parsing, non-layer LoRA checks, decoy index.json, missing index key ---
    # 3a. Keys merely containing 'lora_' -> UNSCANNED_FULL_WEIGHTS_OR_EXTRA_KEYS (exit 2)
    for fake_k in (
        "base_model.model.model.layers.0.mlp.down_proj.lora_payload.weight",
        "base_model.model.lm_head.lora_x.weight",
    ):
        d_fk, _ = _mk(f"r2_fk_{abs(hash(fake_k)) % 10000}", seed_sd=base_sd, extra={fake_k: torch.randn((16, 16), generator=g)})
        ec_fk, out_fk = _run_cli(["lora-hf", str(d_fk), "--all-modules", "--fail-on-issue", "--json"])
        assert ec_fk == 2 and out_fk["verdict"] == "UNSCANNED_FULL_WEIGHTS_OR_EXTRA_KEYS"

    # 3b. Non-layer lm_head LoRA: unpaired, rank mismatch (8 vs 5), and dead zero B -> exit 2!
    d_nl_unp, _ = _mk("r2_nl_unp", seed_sd=base_sd, extra={"base_model.model.lm_head.lora_A.weight": torch.randn((8, D), generator=g)})
    ec_u, out_u = _run_cli(["lora-hf", str(d_nl_unp), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_u == 2 and out_u["verdict"] == "INVALID_ADAPTER"

    d_nl_rm, _ = _mk(
        "r2_nl_rm", seed_sd=base_sd,
        extra={
            "base_model.model.lm_head.lora_A.weight": torch.randn((8, D), generator=g),
            "base_model.model.lm_head.lora_B.weight": torch.randn((32, 5), generator=g),
        },
    )
    ec_rm, out_rm = _run_cli(["lora-hf", str(d_nl_rm), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_rm == 2 and out_rm["verdict"] == "INVALID_ADAPTER"

    d_nl_dead, _ = _mk(
        "r2_nl_dead", seed_sd=base_sd,
        extra={
            "base_model.model.lm_head.lora_A.weight": torch.randn((8, D), generator=g),
            "base_model.model.lm_head.lora_B.weight": torch.zeros((32, 8)),
        },
    )
    ec_nd, out_nd = _run_cli(["lora-hf", str(d_nl_dead), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_nd == 2 and out_nd["verdict"] == "PARTIAL_DEAD_ADAPTER"

    # 3c. Local decoy index.json beside all-NaN adapter_model.safetensors -> prefers adapter_model.safetensors -> exit 2!
    d_decoy = tmp_path / "r2_decoy"
    d_decoy.mkdir()
    (d_decoy / "adapter_config.json").write_text((d_base / "adapter_config.json").read_text(), encoding="utf-8")
    save_file(base_sd, str(d_decoy / "shard-00001.safetensors"))
    (d_decoy / "adapter_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard-00001.safetensors" for k in base_sd}}), encoding="utf-8"
    )
    nan_sd = {k: torch.full_like(v, float("nan")) for k, v in base_sd.items()}
    save_file(nan_sd, str(d_decoy / "adapter_model.safetensors"))
    ec_dc, out_dc = _run_cli(["lora-hf", str(d_decoy), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_dc == 2 and out_dc["verdict"] == "NON_FINITE_WEIGHTS"

    # 3d. Sharded index listing a key missing from its shard -> exit 1 JSON error!
    d_miss = tmp_path / "r2_miss_idx"
    d_miss.mkdir()
    (d_miss / "adapter_config.json").write_text((d_base / "adapter_config.json").read_text(), encoding="utf-8")
    save_file(base_sd, str(d_miss / "shard-00001.safetensors"))
    wmap_bad = {k: "shard-00001.safetensors" for k in base_sd}
    wmap_bad["missing.ghost.weight"] = "shard-00001.safetensors"
    (d_miss / "adapter_model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap_bad}), encoding="utf-8")
    ec_mi, out_mi = _run_cli(["lora-hf", str(d_miss), "--json"])
    assert ec_mi == 1 and "missing from local shard" in out_mi["error"]

    # --- Blocker #4: Vision LoRA NaN, vision modules_to_save, mtp. full weight, secondary namespace NaN + CLI warnings ---
    d_vnan, _ = _mk(
        "r2_vnan", seed_sd=base_sd,
        extra={
            "base_model.model.vision_tower.layers.0.q_proj.lora_A.weight": torch.randn((8, D), generator=g),
            "base_model.model.vision_tower.layers.0.q_proj.lora_B.weight": torch.full((D, 8), float("nan")),
        },
    )
    ec_vn, out_vn = _run_cli(["lora-hf", str(d_vnan), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_vn == 2 and out_vn["verdict"] == "NON_FINITE_WEIGHTS"

    d_vm2s, _ = _mk(
        "r2_vm2s", seed_sd=base_sd,
        extra={"base_model.model.vision_tower.head.modules_to_save.default.weight": torch.randn((16, D), generator=g)},
    )
    ec_vm, out_vm = _run_cli(["lora-hf", str(d_vm2s), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_vm == 2 and out_vm["verdict"] == "UNSCANNED_FULL_WEIGHTS_OR_EXTRA_KEYS"

    d_mtp, _ = _mk(
        "r2_mtp", seed_sd=base_sd,
        extra={"base_model.model.mtp.0.weight": torch.randn((16, D), generator=g)},
    )
    ec_mt, out_mt = _run_cli(["lora-hf", str(d_mtp), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_mt == 2 and out_mt["verdict"] == "UNSCANNED_FULL_WEIGHTS_OR_EXTRA_KEYS"

    sec_sd = {k.replace(".weight", ".default.weight"): v.clone() for k, v in base_sd.items()}
    sec_sd["base_model.model.model.layers.0.self_attn.o_proj.lora_A.secondary.weight"] = torch.randn((8, D), generator=g)
    sec_sd["base_model.model.model.layers.0.self_attn.o_proj.lora_B.secondary.weight"] = torch.full((D, 8), float("nan"))
    d_sec, _ = _mk("r2_sec_nan", seed_sd=sec_sd)
    ec_sc, out_sc = _run_cli(["lora-hf", str(d_sec), "--all-modules", "--fail-on-issue", "--json"])
    assert ec_sc == 2 and out_sc["verdict"] == "NON_FINITE_WEIGHTS"

    # Rich (non-JSON) CLI output MUST print warnings!
    sec_clean = dict(sec_sd)
    sec_clean["base_model.model.model.layers.0.self_attn.o_proj.lora_B.secondary.weight"] = torch.randn((D, 8), generator=g) * 0.1
    d_sec_ok, _ = _mk("r2_sec_ok", seed_sd=sec_clean)
    monkeypatch.setattr(sys, "argv", ["weight-mri", "lora-hf", str(d_sec_ok)])
    cli_mod.main()
    rich_out = capsys.readouterr().out
    assert "Warning:" in rich_out and "Multiple PEFT adapter namespaces" in rich_out

    d_diff_base, _ = _mk("r2_diff_base", seed_sd=base_sd, base_model="Other/Base-7B")
    monkeypatch.setattr(sys, "argv", ["weight-mri", "lora-compare-hf", str(d_base), "--vs", str(d_diff_base)])
    cli_mod.main()
    cmp_rich = capsys.readouterr().out
    assert "Warning:" in cmp_rich and "base_model_name_or_path differs" in cmp_rich

    # --- Blocker #5: Haar-random orthogonal rotation null stays calibrated on strongly correlated low-PR M_t ---
    W_rand = torch.randn((160, D), generator=g)
    W_rand = W_rand / W_rand.norm(dim=1, keepdim=True)
    c_idx = {f"c{i}": list(range(i * 20, (i + 1) * 20)) for i in range(7)}
    c_idx["neutral_control"] = list(range(140, 160))
    # Build strongly correlated low-PR M_t (K=24, PR ~ 2.0) mimicking real late-layer adapters
    base_u = torch.randn((D, 2), generator=g)
    M_corr = torch.cat([base_u @ torch.randn((2, 24), generator=g) + 0.05 * torch.randn((D, 24), generator=g)], dim=1)
    lift_p95, tok_p95 = lora_mod._matched_vocab_null(W_rand, M_corr, c_idx, n_trials=256)
    assert tok_p95 is not None
    # Measure empirical FPR over 80 independent Haar-random rotations of M_corr -> must stay near ~5% (<= 15%, never 78%!)
    dom_fp, tok_fp = 0, 0
    for _ in range(80):
        Q_rot, _ = torch.linalg.qr(torch.randn((D, D), generator=g))
        M_r = Q_rot @ M_corr
        e_r = ((W_rand @ M_r) ** 2).sum(dim=1).numpy()
        e_r = e_r / (float(e_r.mean()) + 1e-12)
        neut_r = float(e_r[c_idx["neutral_control"]].mean())
        best_r = max(float(e_r[idxs].mean()) for cn, idxs in c_idx.items() if cn != "neutral_control")
        if (best_r / max(neut_r, 1e-12)) > lift_p95:
            dom_fp += 1
        if float(e_r.max()) > tok_p95:
            tok_fp += 1
    assert dom_fp <= 12 and tok_fp <= 12, f"Uncalibrated null FPR: dom={dom_fp}/80, tok={tok_fp}/80"

    # --- Should-fix 1: 1x1 dummy recognized hybrid keys & uniform layer_types CANNOT hide ANOMALOUS_INTERIOR_SEAM ---
    t_s = torch.linspace(0.0, 1.0, 16)
    e0, e1 = torch.randn((D,), generator=g), torch.randn((D,), generator=g)
    smooth = 1.0 + 0.3 * torch.cos(1.2 * t_s)[:, None] * e0[None, :] + 0.3 * torch.sin(1.2 * t_s)[:, None] * e1[None, :]
    for case_nm, cfg_obj in (
        ("r2_1x1_nocfg", None),
        ("r2_1x1_qwen_unif", {"model_type": "qwen2", "layer_types": ["full_attention"] * 16}),
    ):
        hd = tmp_path / case_nm
        hd.mkdir()
        if cfg_obj is not None:
            (hd / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
        hsd: dict[str, torch.Tensor] = {}
        for l in range(16):
            vec = smooth[l] if l < 8 else (smooth[l] - 0.85 * e0)
            hsd[f"model.layers.{l}.input_layernorm.weight"] = vec
            hsd[f"model.layers.{l}.self_attn.q_proj.weight"] = torch.zeros((4, 4))
            if l % 2 == 0:
                hsd[f"model.layers.{l}.self_attn.a_proj.weight"] = torch.zeros((1, 1))
            else:
                hsd[f"model.layers.{l}.mamba.x_proj.weight"] = torch.zeros((1, 1))
        save_file(hsd, str(hd / "model.safetensors"))
        ec_h, out_h = _run_cli(["anatomy-hf", str(hd), "--fail-on-issue", "--json"])
        assert ec_h == 2 and out_h["verdict"] in ("ANOMALOUS_INTERIOR_SEAM", "DEPTH_UPSCALED_OR_FRANKENMERGE"), f"{case_nm}: {out_h['verdict']}"

    # --- Should-fix 2: http.client.IncompleteRead in --vocab-xray skips cleanly instead of crashing ---
    def _raise_inc(repo, revision="main", prefix=""):
        raise http.client.IncompleteRead(b"partial", 1024)

    monkeypatch.setattr(lora_mod, "open_hf_safetensors", _raise_inc)
    ec_inc, out_inc = _run_cli(["lora-hf", str(d_base), "--vocab-xray", "--base", "org/flaky", "--json"])
    assert ec_inc == 0 and "IncompleteRead" in (out_inc["vocab_xray"]["skipped_reason"] or "")

    # --- Should-fix 3: Undeclared trailing bytes in safetensors -> exit 1 JSON error (NEVER HEALTHY) ---
    d_trail = tmp_path / "r2_trailing"
    d_trail.mkdir()
    (d_trail / "adapter_config.json").write_text((d_base / "adapter_config.json").read_text(), encoding="utf-8")
    raw_st = (d_base / "adapter_model.safetensors").read_bytes()
    (d_trail / "adapter_model.safetensors").write_bytes(raw_st + b"\x42" * 7168)
    ec_tr, out_tr = _run_cli(["lora-hf", str(d_trail), "--all-modules", "--json"])
    assert ec_tr == 1 and "trailing bytes" in out_tr["error"].lower()

    # --- Should-fix 4: Identical files sharing a zero B layer -> PARTIAL_DEAD_EXACT_CLONE (not FUNCTIONAL_OUTPUT_TWINS) ---
    dead1_sd = {k: v.clone() for k, v in base_sd.items()}
    dead1_sd["base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight"].zero_()
    d_pd1, _ = _mk("r2_pd1", seed_sd=dead1_sd)
    d_pd2, _ = _mk("r2_pd2", seed_sd=dead1_sd)
    _, out_pd = _run_cli(["lora-compare-hf", str(d_pd1), "--vs", str(d_pd2), "--all-modules", "--json"])
    assert out_pd["verdict"] == "PARTIAL_DEAD_EXACT_CLONE" and out_pd["exact_weight_clone"] is True
    assert "PARTIAL_DEAD_LAYERS" in out_pd["issue_tags"]


def test_v080_rewind_hf_comprehensive(tmp_path: Path, monkeypatch, capsys) -> None:
    """Comprehensive v0.8.0 rewind-hf tests: MT19937 seeding, FFT seed scan, C99 & NumPy GF(2),
    nullspace disambiguation, sign-flip rejection, lora_bias=+do, kurtosis gauge-laundering,
    Layer-0 denoised input decoding, birth-certificate merged BF16 verification, and CLI JSON."""
    import math
    import numpy as np
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri.rewind import (
        kaiming_uniform_from_raw,
        mt19937_raw_from_seed,
        mt19937_raw_from_state,
        rewind_hf,
        solve_mt_gf2,
        uniform_m1_1_from_raw,
        verify_merged_birth_cert,
    )

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    # 1. Bit-exact PyTorch vs pure-NumPy MT19937 seeding across multiple seeds
    for sd in (0, 1, 42, 3407, 20261111):
        g = torch.Generator().manual_seed(sd)
        t_u = torch.empty(1024, dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).numpy()
        np_u = uniform_m1_1_from_raw(mt19937_raw_from_seed(sd, 1024))
        assert float(np.max(np.abs(t_u - np_u))) == 0.0

    # Helper: synthesize a realistic multi-layer PEFT LoRA matching exact PEFT RNG draw order
    mods_spec = [
        ("self_attn.q_proj", 128, 128),
        ("self_attn.k_proj", 128, 64),
        ("self_attn.v_proj", 128, 64),
        ("self_attn.o_proj", 128, 128),
        ("mlp.gate_proj", 128, 256),
        ("mlp.up_proj", 128, 256),
        ("mlp.down_proj", 256, 128),
    ]

    def _make_peft_adapter(
        name: str,
        *,
        seed: int,
        n_layers: int = 4,
        r: int = 16,
        rank_map: dict[str, int] | None = None,
        extra_draws: int = 0,
        lora_bias: bool = False,
        drift_scale: float = 0.02,
        init_lora_weights: object = True,
        write_config: bool = True,
        rotate_haar: bool = False,
        plant_l0_dir: torch.Tensor | None = None,
        base_path: str | None = None,
    ) -> tuple[Path, dict[str, torch.Tensor]]:
        gen = torch.Generator().manual_seed(seed)
        if extra_draws > 0:
            torch.empty(extra_draws).uniform_(-1.0, 1.0, generator=gen)
        noise_gen = torch.Generator().manual_seed(seed + 77777)
        sd_out: dict[str, torch.Tensor] = {}
        for L in range(n_layers):
            for mod_path, di, do in mods_spec:
                mod_leaf = mod_path.rsplit(".", 1)[-1]
                r_m = int(rank_map.get(mod_leaf, r)) if rank_map else r
                # Exact PEFT LoraLayer.update_layer() draw order
                torch.empty(r_m * di).uniform_(-1.0, 1.0, generator=gen)
                torch.empty(r_m * do).uniform_(-1.0, 1.0, generator=gen)
                if lora_bias:
                    torch.empty(do).uniform_(-1.0, 1.0, generator=gen)
                bound = math.sqrt(3.0) * (math.sqrt(2.0 / 6.0) / math.sqrt(float(di)))
                a0 = torch.empty((r_m, di), dtype=torch.float32).uniform_(-bound, bound, generator=gen)
                da = torch.randn((r_m, di), generator=noise_gen) * (drift_scale * bound / math.sqrt(3.0))
                if plant_l0_dir is not None and L == 0 and mod_leaf in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                    # Plant a strong directional input feature in dA (still much smaller than A0 overall)
                    da[0] = da[0] + (0.25 * bound) * plant_l0_dir
                a_tr = a0 + da
                if rotate_haar:
                    q_rot, _ = torch.linalg.qr(torch.randn((r_m, r_m), generator=noise_gen))
                    a_tr = q_rot @ a_tr
                b_tr = torch.randn((do, r_m), generator=noise_gen) * 0.01
                base_k = f"base_model.model.model.layers.{L}.{mod_path}"
                sd_out[f"{base_k}.lora_A.weight"] = a_tr
                sd_out[f"{base_k}.lora_B.weight"] = b_tr
                if lora_bias:
                    sd_out[f"{base_k}.lora_B.bias"] = torch.zeros(do, dtype=torch.float32)

        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        save_file(sd_out, str(d / "adapter_model.safetensors"))
        if write_config:
            cfg: dict[str, object] = {
                "peft_type": "LORA",
                "r": r,
                "lora_alpha": r * 2,
                "init_lora_weights": init_lora_weights,
                "target_modules": [m.rsplit(".", 1)[-1] for m, _, _ in mods_spec],
            }
            if base_path is not None:
                cfg["base_model_name_or_path"] = base_path
            if rank_map:
                cfg["rank_pattern"] = rank_map
            if lora_bias:
                cfg["lora_bias"] = True
            (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return d, sd_out

    # 2. Seed scan with non-zero extra_draws + lora_bias=True (+do draws!) + rank_pattern
    d_seed, _ = _make_peft_adapter(
        "rew_seed42",
        seed=42,
        n_layers=3,
        r=16,
        rank_map={"q_proj": 24, "k_proj": 8},
        extra_draws=37,
        lora_bias=True,
    )
    rep_s = rewind_hf(str(d_seed), allow_gf2=False)
    assert rep_s.verdict == "SEED_RECOVERED"
    assert rep_s.recovered_seed == 42 and rep_s.extra_draws == 37
    assert rep_s.mean_rho is not None and rep_s.mean_rho > 0.99
    assert rep_s.heldout_rho is not None and rep_s.heldout_rho > 0.99
    assert rep_s.min_kurtosis is not None and rep_s.min_kurtosis < 2.0

    # 3. Unknown-seed GF(2) state recovery: BOTH C99 and pure-NumPy match bit-identically + held-out down_proj verified!
    unknown_seed = 987654321
    d_unk, _ = _make_peft_adapter("rew_unk", seed=unknown_seed, n_layers=4, r=16, drift_scale=0.015)
    rep_c = rewind_hf(str(d_unk), seeds=[], allow_gf2=True, backend="auto")
    assert rep_c.verdict == "STATE_RECOVERED_GF2"
    assert rep_c.gf2_consistent is not None and rep_c.gf2_consistent >= 100
    assert rep_c.gf2_inconsistent == 0
    assert rep_c.heldout_rho is not None and rep_c.heldout_rho > 0.99
    assert rep_c.state_sha256 is not None

    rep_np = rewind_hf(str(d_unk), seeds=[], allow_gf2=True, backend="numpy")
    assert rep_np.verdict == "STATE_RECOVERED_GF2"
    assert rep_np.solver_backend == "numpy_m4ri"
    assert rep_np.state_sha256 == rep_c.state_sha256

    # 4. High-threshold d>=2 nullspace disambiguation + single-flip self-verification oracle
    raw_hi = uniform_m1_1_from_raw(mt19937_raw_from_seed(135792468, 250_000))
    a_hi = np.abs(raw_hi)
    thr_hi = float(np.sort(a_hi)[-21500])  # ~0.914 -> d >= 3 nullspace
    use_hi = np.zeros(len(raw_hi), dtype=np.uint8)
    sel_hi = a_hi >= thr_hi
    use_hi[sel_hi] = np.where(raw_hi[sel_hi] > 0.0, 2, 1).astype(np.uint8)
    rk_hi, g_hi, b_hi, key_hi, _ = solve_mt_gf2(use_hi, stop=128, max_bad=16, backend="auto")
    assert b_hi == 0 and g_hi == 128 and rk_hi <= 19937
    regen_hi = uniform_m1_1_from_raw(mt19937_raw_from_state(key_hi, 50_000))
    assert float(np.corrcoef(raw_hi[:50_000], regen_hi)[0, 1]) > 0.9999

    # Inject 1 single sign flip -> MUST detect bad > 0 (never silently accept!)
    use_flip = use_hi.copy()
    first_sel = int(np.flatnonzero(sel_hi)[0])
    use_flip[first_sel] = np.uint8(3 - int(use_flip[first_sel]))
    _, _, b_flip, _, _ = solve_mt_gf2(use_flip, stop=128, max_bad=16, backend="auto")
    assert b_flip > 0

    # 5. Kurtosis gauge-laundering alarm (Haar O(r) rotation) vs declared gaussian vs missing config
    d_rot, _ = _make_peft_adapter("rew_rot", seed=555123456, n_layers=3, r=16, rotate_haar=True)
    ec_rot, out_rot = _run_cli(["rewind-hf", str(d_rot), "--no-gf2", "--fail-on-issue", "--json"])
    assert ec_rot == 2 and out_rot["verdict"] == "NON_UNIFORM_OR_ROTATED_A"
    assert out_rot["min_kurtosis"] >= 2.50

    d_gau, _ = _make_peft_adapter("rew_gau", seed=12345, n_layers=2, r=16, init_lora_weights="gaussian", rotate_haar=True)
    ec_gau, out_gau = _run_cli(["rewind-hf", str(d_gau), "--no-gf2", "--fail-on-issue", "--json"])
    assert ec_gau == 0 and out_gau["verdict"] == "UNSUPPORTED_INIT"

    d_nocfg, _ = _make_peft_adapter("rew_nocfg", seed=42, n_layers=2, r=16, write_config=False)
    rep_nc = rewind_hf(str(d_nocfg), allow_gf2=False)
    assert rep_nc.init_lora_weights_declared == "unknown" and rep_nc.verdict == "SEED_RECOVERED"

    # 6. Integrity guards: NaN and all-zero lora_A + --verify-seed pass/fail
    d_nan = tmp_path / "rew_nan"
    d_nan.mkdir()
    sd_nan = {k: v.clone() for k, v in _make_peft_adapter("rew_tmp_nan", seed=42, n_layers=2, r=8)[1].items()}
    first_a_k = next(k for k in sd_nan if "lora_A" in k)
    sd_nan[first_a_k][0, 0] = float("nan")
    save_file(sd_nan, str(d_nan / "adapter_model.safetensors"))
    ec_nan, out_nan = _run_cli(["rewind-hf", str(d_nan), "--fail-on-issue", "--json"])
    assert ec_nan == 2 and out_nan["verdict"] == "NON_FINITE_WEIGHTS"

    ec_vok, out_vok = _run_cli(["rewind-hf", str(d_seed), "--verify-seed", "42", "--no-gf2", "--fail-on-issue", "--json"])
    assert ec_vok == 0 and out_vok["verify_seed_match"] is True
    ec_vbad, out_vbad = _run_cli(["rewind-hf", str(d_seed), "--verify-seed", "999999", "--no-gf2", "--fail-on-issue", "--json"])
    assert ec_vbad == 2 and out_vbad["verify_seed_match"] is False

    # 7. Layer-0 --decode-input end-to-end (recovers planted tokens, beats 128-trial Haar null)
    V_syn, D_syn = 1024, 128
    g_base = torch.Generator().manual_seed(2026)
    e_base = torch.randn((V_syn, D_syn), generator=g_base) * 0.05
    # Add realistic anisotropy cone to embeddings so whitening is exercised
    cone = torch.randn((D_syn,), generator=g_base)
    cone = cone / cone.norm()
    e_base = e_base + 0.35 * torch.randn((V_syn, 1), generator=g_base) * cone[None, :]
    # Plant a distinct clean direction for tokens 17 and 18
    plant_vec = torch.randn((D_syn,), generator=g_base)
    plant_vec = plant_vec - (plant_vec @ cone) * cone
    plant_vec = plant_vec / plant_vec.norm()
    e_base[17] = 0.45 * plant_vec
    e_base[18] = 0.42 * plant_vec + 0.05 * torch.randn((D_syn,), generator=g_base)
    vocab_syn = {f"tok_{i:04d}": i for i in range(V_syn)}
    vocab_syn["secret_trigger"] = 17
    vocab_syn["secret_alias"] = 18

    d_base = tmp_path / "rew_base"
    d_base.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": e_base.to(torch.bfloat16),
            "model.layers.0.input_layernorm.weight": torch.ones(D_syn, dtype=torch.bfloat16),
            "model.layers.0.post_attention_layernorm.weight": torch.ones(D_syn, dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.randn((D_syn, D_syn), generator=g_base).to(torch.bfloat16) * 0.02,
        },
        str(d_base / "model.safetensors"),
    )
    (d_base / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": D_syn}), encoding="utf-8")
    (d_base / "vocab.json").write_text(json.dumps(vocab_syn), encoding="utf-8")

    d_planted, sd_planted = _make_peft_adapter(
        "rew_planted",
        seed=42,
        n_layers=2,
        r=16,
        drift_scale=0.01,
        plant_l0_dir=plant_vec,
        base_path=str(d_base),
    )
    ec_dec, out_dec = _run_cli(["rewind-hf", str(d_planted), "--no-gf2", "--decode-input", "--null-trials", "64", "--json"])
    assert ec_dec == 0 and out_dec["verdict"] == "SEED_RECOVERED"
    dec_obj = out_dec["input_decode"]
    assert dec_obj is not None and dec_obj["signal_significant"] is True
    assert dec_obj["rewound_max_z"] > dec_obj["raw_max_z"] * 2.0
    top5_ids = [t["token_id"] for t in dec_obj["rewound_top_tokens"][:5]]
    assert 17 in top5_ids and 18 in top5_ids

    # 8. Zero-perturbation Birth Certificate on a BF16-merged checkpoint
    q_base = torch.randn((D_syn, D_syn), generator=g_base).to(torch.bfloat16) * 0.02
    a_p = sd_planted["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    b_p = sd_planted["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]
    q_merged = (q_base.float() + 2.0 * (b_p @ a_p)).to(torch.bfloat16)
    d_m_base = tmp_path / "bc_base"
    d_m_tgt = tmp_path / "bc_merged"
    d_m_base.mkdir()
    d_m_tgt.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.weight": q_base}, str(d_m_base / "model.safetensors"))
    save_file({"model.layers.0.self_attn.q_proj.weight": q_merged}, str(d_m_tgt / "model.safetensors"))
    rep_bc_ok = verify_merged_birth_cert(str(d_m_tgt), str(d_m_base), seed=42, rank=16, null_trials=80)
    assert rep_bc_ok.verdict == "BIRTH_CERT_VERIFIED" and rep_bc_ok.overlap > 0.85 and rep_bc_ok.z_score > 15.0
    ec_bc_bad, out_bc_bad = _run_cli([
        "rewind-hf", str(d_m_tgt), "--birth-cert", "--base", str(d_m_base),
        "--verify-seed", "99999", "--rank", "16", "--null-trials", "60", "--fail-on-issue", "--json",
    ])
    assert ec_bc_bad == 2 and out_bc_bad["verdict"] == "BIRTH_CERT_NOT_FOUND"


def test_v080_census_hf_comprehensive(tmp_path: Path, monkeypatch, capsys) -> None:
    """Comprehensive v0.8.0 census-hf tests: exact g=1 (BF16<-BF16 and F32<-BF16), decay-corrected
    g<1 open-interval sweep with 1-ULP drift, low-occurrence flat quantum + LR range, token probes,
    all 6 safety/applicability guards, and CLI JSON contract."""
    import numpy as np
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri.census import _open_interval_mode, census_hf

    def _run_cli(args: list[str]) -> tuple[int, dict]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        return code, json.loads(out, parse_constant=lambda _: 1 / 0) if out.strip() else {}

    # 1. Verify open-interval sweep never produces false ties on touching closed intervals [a, b] and [b, c]
    gl_t, gh_t, sup_t = _open_interval_mode(
        np.array([0.90, 0.95], dtype=np.float64),
        np.array([0.95, 0.99], dtype=np.float64),
    )
    assert sup_t == 1 and gl_t < gh_t

    # Build a synthetic untied safetensors parent (V=512, H=256) with 24 junk-norm rows in the tail
    V, H = 512, 256
    g = torch.Generator().manual_seed(4242)
    e_parent_bf16 = (torch.randn((V, H), generator=g) * 0.012).to(torch.bfloat16)
    e_parent_bf16[-24:] = 1e-37  # Qwen-style junk-norm rows
    lm_head_bf16 = (torch.randn((V, H), generator=g) * 0.012).to(torch.bfloat16)
    vocab = {f"word_{i:04d}": i for i in range(V)}
    vocab["canary_unseen"] = 250
    vocab["canary_seen"] = 12
    vocab["flat_once"] = 5

    def _save_model(
        name: str,
        embed_t: torch.Tensor,
        *,
        lm_t: torch.Tensor | None = lm_head_bf16,
        cfg: dict | None = None,
    ) -> Path:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        sd: dict[str, torch.Tensor] = {"model.embed_tokens.weight": embed_t}
        if lm_t is not None:
            sd["lm_head.weight"] = lm_t
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps(cfg if cfg is not None else {"tie_word_embeddings": False}), encoding="utf-8")
        (d / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
        return d

    d_par = _save_model("cen_parent", e_parent_bf16)

    # 2. Exact g == 1.0 census (BF16 <- BF16 AND F32 <- BF16) with flat low-occurrence quantum rows
    seen_ids = set(range(0, 120))
    flat_ids = set(range(0, 20))
    e_exact = e_parent_bf16.clone().float()
    # Flat bimodal Adam single-hit rows: +-2.5e-4 across all coordinates (clears BF16 ULP, kurtosis < 1.2)
    for tid in flat_ids:
        signs = torch.where(torch.randn(H, generator=g) >= 0, 1.0, -1.0)
        e_exact[tid] = e_exact[tid] + signs * 2.5e-4
    # Multi-hit Gaussian rows
    for tid in seen_ids - flat_ids:
        e_exact[tid] = e_exact[tid] + torch.randn(H, generator=g) * 6e-4

    d_tgt_bf16 = _save_model("cen_tgt_bf16", e_exact.to(torch.bfloat16))
    d_tgt_f32 = _save_model("cen_tgt_f32", e_exact.to(torch.float32))

    for d_tgt in (d_tgt_bf16, d_tgt_f32):
        ec, out = _run_cli([
            "census-hf", str(d_tgt), "--vs", str(d_par),
            "--tokens", "canary_seen", "canary_unseen", "flat_once",
            "--chunk-rows", "128", "--json",
        ])
        assert ec == 0 and out["verdict"] == "CENSUS_EXACT"
        assert out["g_lo"] == 1.0 and out["g_hi"] == 1.0
        assert out["n_moved"] == len(seen_ids)
        assert out["n_unmoved"] == V - len(seen_ids)
        assert out["n_junk_norm"] == 24
        assert out["n_low_occurrence_candidates"] >= 15
        assert out["lr_range"] is not None and out["lr_range"][0] < 2.5e-4 / 10.0 < out["lr_range"][1]
        p_map = {p["query"]: p["status"] for p in out["probe_tokens"]}
        assert p_map["canary_seen"] == "MOVED"
        assert p_map["canary_unseen"] == "UNMOVED"
        assert p_map["flat_once"] == "MOVED"

    # 3. Decay-corrected g < 1.0 census (g = 0.98765, BF16 rounded + small multi-step 1-ULP jitter)
    g_true = 0.98765
    e_dec = (e_parent_bf16.float() * g_true).to(torch.bfloat16).float()
    for tid in seen_ids:
        e_dec[tid] = e_dec[tid] + torch.randn(H, generator=g) * 1.2e-3
    d_dec = _save_model("cen_tgt_decay", e_dec.to(torch.bfloat16))
    rep_dec = census_hf(str(d_dec), str(d_par), chunk_rows=128)
    assert rep_dec.verdict == "CENSUS_DECAY_CORRECTED"
    assert rep_dec.g_lo is not None and rep_dec.g_hi is not None
    assert rep_dec.g_lo <= g_true <= rep_dec.g_hi
    assert rep_dec.n_moved == len(seen_ids) and rep_dec.n_unmoved == V - len(seen_ids)

    # 4. Guard tests: TIED (CONFIG, NO_LM_HEAD_KEY, BITWISE), FROZEN, LOW_RANK_EDIT, PARENT_MISMATCH, NO_FLOOR, NON_FINITE
    d_tied_cfg = _save_model("cen_tied_cfg", e_parent_bf16, cfg={"tie_word_embeddings": True})
    assert census_hf(str(d_tied_cfg), str(d_par)).verdict == "NOT_APPLICABLE_TIED"
    assert census_hf(str(d_tied_cfg), str(d_par)).tie_evidence == "CONFIG"

    d_tied_nolm = _save_model("cen_tied_nolm", e_parent_bf16, lm_t=None, cfg={})
    rep_nolm = census_hf(str(d_tied_nolm), str(d_par))
    assert rep_nolm.verdict == "NOT_APPLICABLE_TIED" and rep_nolm.tie_evidence == "NO_LM_HEAD_KEY"

    d_tied_bit = _save_model("cen_tied_bit", e_parent_bf16, lm_t=e_parent_bf16.clone(), cfg={"tie_word_embeddings": False})
    rep_bit = census_hf(str(d_tied_bit), str(d_par))
    assert rep_bit.verdict == "NOT_APPLICABLE_TIED" and rep_bit.tie_evidence == "BITWISE"

    d_frozen = _save_model("cen_frozen", e_parent_bf16.clone())
    assert census_hf(str(d_frozen), str(d_par)).verdict == "NOT_APPLICABLE_FROZEN"

    # Rank-1 abliteration edit on embeddings -> NOT_APPLICABLE_LOW_RANK_EDIT (exit 2 under --fail-on-issue)
    u_r1 = torch.randn((V, 1), generator=g)
    v_r1 = torch.randn((1, H), generator=g)
    e_lr = (e_parent_bf16.float() + 0.005 * (u_r1 @ v_r1)).to(torch.bfloat16)
    d_lr = _save_model("cen_lowrank", e_lr)
    ec_lr, out_lr = _run_cli(["census-hf", str(d_lr), "--vs", str(d_par), "--fail-on-issue", "--json"])
    assert ec_lr == 2 and out_lr["verdict"] == "NOT_APPLICABLE_LOW_RANK_EDIT"
    assert out_lr["delta_top1_energy"] > 0.50

    # Wrong parent -> PARENT_MISMATCH (exit 2 under --fail-on-issue)
    d_wrong = _save_model("cen_wrong", (torch.randn((V, H), generator=g) * 0.04).to(torch.bfloat16))
    ec_wp, out_wp = _run_cli(["census-hf", str(d_wrong), "--vs", str(d_par), "--fail-on-issue", "--json"])
    assert ec_wp == 2 and out_wp["verdict"] == "PARENT_MISMATCH"

    # Too few unmoved live rows (< 64) -> INCONCLUSIVE_NO_FLOOR
    e_allmv = e_parent_bf16.clone().float()
    e_allmv[: V - 40] += torch.randn((V - 40, H), generator=g) * 1e-3
    d_nofloor = _save_model("cen_nofloor", e_allmv.to(torch.bfloat16))
    assert census_hf(str(d_nofloor), str(d_par)).verdict == "INCONCLUSIVE_NO_FLOOR"

    # Non-finite weights -> NON_FINITE_WEIGHTS (exit 2)
    e_nan = e_parent_bf16.clone()
    e_nan[3, 5] = float("nan")
    d_cnan = _save_model("cen_nan", e_nan)
    ec_cnan, out_cnan = _run_cli(["census-hf", str(d_cnan), "--vs", str(d_par), "--fail-on-issue", "--json"])
    assert ec_cnan == 2 and out_cnan["verdict"] == "NON_FINITE_WEIGHTS"


def test_v080_audit_round1_regressions(tmp_path: Path, monkeypatch, capsys) -> None:
    """Lock in every Round-1 Opus 5.6 (census) and Gemini Neon (rewind) adversarial audit fix."""
    import math
    import threading
    import numpy as np
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri import remote as remote_mod
    from weight_mri.census import census_hf
    from weight_mri.rewind import _decode_layer0_inputs, rewind_hf, verify_merged_birth_cert

    def _run_cli(args: list[str], *, expect_json: bool = True) -> tuple[int, dict | str]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        if expect_json and out.strip():
            return code, json.loads(out, parse_constant=lambda _: 1 / 0)
        return code, out

    # --- Census P0 & P1 regressions ---
    V, H = 512, 256
    g = torch.Generator().manual_seed(8080)
    base_f64 = torch.randn((V, H), generator=g, dtype=torch.float64) * 0.012
    noise_f64 = torch.randn((V, H), generator=g, dtype=torch.float64) * 1e-3
    lm_bf16 = (torch.randn((V, H), generator=g) * 0.012).to(torch.bfloat16)
    vocab_c = {f"w{i}": i for i in range(V)}
    vocab_c["[/INST]"] = 7

    def _mk_c(name: str, emb: torch.Tensor, *, lm: torch.Tensor | None = lm_bf16, cfg: dict | None = None) -> Path:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        sd = {"model.embed_tokens.weight": emb.contiguous()}
        if lm is not None:
            sd["lm_head.weight"] = lm.contiguous()
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps(cfg if cfg is not None else {"tie_word_embeddings": False}), encoding="utf-8")
        (d / "vocab.json").write_text(json.dumps(vocab_c), encoding="utf-8")
        return d

    # P0: cross-dtype lineage (BF16 <- F32 SFT, F16 <- BF16, frozen BF16 <- F16, F64 <- F64)
    p_sft = base_f64.to(torch.bfloat16).float()
    p_sft[:200] += noise_f64[:200].float() * 0.3
    t_dpo = p_sft.clone()
    t_dpo[:40] += noise_f64[:40].float()
    r_lin = census_hf(str(_mk_c("c_dpo", t_dpo.to(torch.bfloat16))), str(_mk_c("c_sft", p_sft)), chunk_rows=128)
    assert r_lin.verdict == "CENSUS_EXACT" and r_lin.n_moved == 40

    p_bf16 = _mk_c("c_pbf16", base_f64.to(torch.bfloat16))
    t_f16_arr = base_f64.to(torch.bfloat16).float()
    t_f16_arr[:80] += noise_f64[:80].float()
    r_f16 = census_hf(str(_mk_c("c_tf16", t_f16_arr.to(torch.float16))), str(p_bf16), chunk_rows=128)
    assert r_f16.verdict == "CENSUS_EXACT" and r_f16.n_moved == 80

    p_f64 = _mk_c("c_pf64", base_f64)
    t_f64_arr = base_f64 * 0.98765
    t_f64_arr[:60] += noise_f64[:60]
    r_f64 = census_hf(str(_mk_c("c_tf64", t_f64_arr)), str(p_f64), chunk_rows=128)
    assert r_f64.verdict == "CENSUS_DECAY_CORRECTED" and r_f64.n_moved == 60

    # P1-1: round-number g (0.95, 0.97, 0.98, 0.99) + P2 growth g=1.05 -> CENSUS_SCALAR_SCALED
    for gg, exp_v in ((0.95, "CENSUS_DECAY_CORRECTED"), (0.97, "CENSUS_DECAY_CORRECTED"), (0.98, "CENSUS_DECAY_CORRECTED"), (0.99, "CENSUS_DECAY_CORRECTED"), (1.05, "CENSUS_SCALAR_SCALED")):
        arr = base_f64.to(torch.bfloat16).float() * gg
        arr[:80] += noise_f64[:80].float()
        r_g = census_hf(str(_mk_c(f"c_g_{gg}", arr.to(torch.bfloat16))), str(p_bf16), chunk_rows=128)
        assert r_g.verdict == exp_v and r_g.n_moved == 80, f"g={gg}: {r_g.verdict} moved={r_g.n_moved}"

    # P1-3: Rich markup token [/INST] does not crash Rich CLI output; P1-7 bad key exits 2; P1-8 bad probes preserved
    d_inst = _mk_c("c_inst", t_f16_arr.to(torch.bfloat16))
    ec_rich, _ = _run_cli(["census-hf", str(d_inst), "--vs", str(p_bf16), "--tokens", "[/INST]", "nope_tok", "--token-ids", "-1", "999999"], expect_json=False)
    assert ec_rich == 0
    ec_badk, out_badk = _run_cli(["census-hf", str(d_inst), "--vs", str(p_bf16), "--embed-key", "no.such.key", "--fail-on-issue", "--json"])
    assert ec_badk == 2 and isinstance(out_badk, dict) and out_badk["verdict"] == "INSUFFICIENT_TENSORS"
    ec_prb, out_prb = _run_cli(["census-hf", str(d_inst), "--vs", str(p_bf16), "--tokens", "[/INST]", "nope_tok", "--token-ids", "-1", "999999", "--json"])
    assert ec_prb == 0 and isinstance(out_prb, dict)
    prb_st = {p["query"]: p["status"] for p in out_prb["probe_tokens"]}
    assert prb_st["[/INST]"] == "MOVED" and prb_st["nope_tok"] == "NOT_IN_VOCAB" and prb_st["id:-1"] == "OUT_OF_RANGE" and prb_st["id:999999"] == "OUT_OF_RANGE"

    # P1-5: Rank-4 abliteration on moved rows caught by top-4 energy guard; text_config tie flag caught
    q4, _ = torch.linalg.qr(torch.randn((H, 4), generator=g))
    t_r4 = base_f64.to(torch.bfloat16).float()
    t_r4[:300] -= (t_r4[:300] @ q4) @ q4.T
    r_r4 = census_hf(str(_mk_c("c_r4", t_r4.to(torch.bfloat16))), str(p_bf16), chunk_rows=128)
    assert r_r4.verdict == "NOT_APPLICABLE_LOW_RANK_EDIT" and r_r4.delta_top4_energy is not None and r_r4.delta_top4_energy > 0.70

    d_tc = _mk_c("c_tc_tie", base_f64.to(torch.bfloat16), cfg={"text_config": {"tie_word_embeddings": True}})
    assert census_hf(str(d_tc), str(p_bf16)).verdict == "NOT_APPLICABLE_TIED"

    # P1-6: Thread-safe record_commit rejects concurrent conflicting SHAs
    idx_race = remote_mod.RemoteSafetensorsIndex(
        repo_id="org/race", revision="main", prefix="", is_sharded=False, weight_map={}
    )
    barrier = threading.Barrier(2)
    errs: list[Exception] = []

    def _rec(sha: str) -> None:
        barrier.wait()
        try:
            idx_race.record_commit(sha, "race_test")
        except Exception as exc:
            errs.append(exc)

    th1 = threading.Thread(target=_rec, args=("a" * 40,))
    th2 = threading.Thread(target=_rec, args=("b" * 40,))
    th1.start(); th2.start(); th1.join(); th2.join()
    assert len(errs) == 1 and isinstance(errs[0], RuntimeError)

    # --- Rewind P0 & P1 regressions ---
    # P0-2: fused qkv_proj precedes o_proj; P1-1: down_proj-only GF(2)
    def _mk_fused(name: str, seed: int, specs: list[tuple[str, int, int]], n_layers: int = 4, r: int = 16) -> Path:
        gen = torch.Generator().manual_seed(seed)
        bg = torch.Generator().manual_seed(seed + 11)
        sd_a: dict[str, torch.Tensor] = {}
        for L in range(n_layers):
            for mp, di, do in specs:
                torch.empty(r * di).uniform_(-1, 1, generator=gen)
                torch.empty(r * do).uniform_(-1, 1, generator=gen)
                a0 = torch.empty((r, di)).uniform_(-1.0 / math.sqrt(di), 1.0 / math.sqrt(di), generator=gen)
                sd_a[f"base_model.model.model.layers.{L}.{mp}.lora_A.weight"] = a0
                sd_a[f"base_model.model.model.layers.{L}.{mp}.lora_B.weight"] = torch.randn((do, r), generator=bg) * 0.01
        d = tmp_path / name
        d.mkdir()
        save_file(sd_a, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": r}), encoding="utf-8")
        return d

    d_fused = _mk_fused("rew_fused", 777666555, [("self_attn.qkv_proj", 128, 384), ("self_attn.o_proj", 128, 128), ("mlp.gate_up_proj", 128, 512), ("mlp.down_proj", 256, 128)])
    r_f = rewind_hf(str(d_fused), seeds=[], allow_gf2=True)
    assert r_f.verdict == "STATE_RECOVERED_GF2" and r_f.heldout_rho is not None and r_f.heldout_rho > 0.99

    d_dn = _mk_fused("rew_dn_only", 888777666, [("mlp.down_proj", 256, 128)], n_layers=8, r=16)
    r_dn = rewind_hf(str(d_dn), seeds=[], allow_gf2=True)
    assert r_dn.verdict == "STATE_RECOVERED_GF2" and r_dn.heldout_rho is not None and r_dn.heldout_rho > 0.99

    # P0-4: single-module spoof cannot pass --verify-seed
    d_spoof = _mk_fused("rew_spoof", 999999, [("self_attn.q_proj", 128, 128), ("self_attn.k_proj", 128, 64), ("mlp.down_proj", 256, 128)], n_layers=3, r=16)
    d_42 = _mk_fused("rew_42_ref", 42, [("self_attn.q_proj", 128, 128), ("self_attn.k_proj", 128, 64), ("mlp.down_proj", 256, 128)], n_layers=3, r=16)
    from safetensors.torch import load_file as st_load
    s_sp = st_load(str(d_spoof / "adapter_model.safetensors"))
    s_42 = st_load(str(d_42 / "adapter_model.safetensors"))
    k0 = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    s_sp[k0] = s_42[k0]
    save_file(s_sp, str(d_spoof / "adapter_model.safetensors"))
    r_sp = rewind_hf(str(d_spoof), verify_seed=42, allow_gf2=False)
    assert r_sp.verify_seed_match is False

    # P0-1: joint Haar null scale invariance; P0-5: --null-trials 0 returns JSON error (not raw traceback!)
    d_b0 = tmp_path / "rew_scale_base"
    d_b0.mkdir()
    save_file({
        "model.embed_tokens.weight": (torch.randn((256, 64), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
    }, str(d_b0 / "model.safetensors"))
    (d_b0 / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (d_b0 / "vocab.json").write_text(json.dumps({f"t{i}": i for i in range(256)}), encoding="utf-8")
    da_s = torch.randn((16, 64), generator=g)
    r_s1 = _decode_layer0_inputs(str(d_b0), [("q_proj", da_s * 0.01, da_s * 0.01, None)], null_trials=32)
    r_s2 = _decode_layer0_inputs(str(d_b0), [("q_proj", da_s * 100.0, da_s * 100.0, None)], null_trials=32)
    assert r_s1.rewound_max_z == r_s2.rewound_max_z and r_s1.null_max_z_p95 == r_s2.null_max_z_p95

    ec_nt0, out_nt0 = _run_cli(["rewind-hf", str(d_42), "--no-gf2", "--decode-input", "--base", str(d_b0), "--null-trials", "0", "--json"])
    assert ec_nt0 == 1 and isinstance(out_nt0, dict) and "null_trials" in out_nt0["error"]

    # P0-3: birth-cert seed=500000 (no null self-contamination) + L1 non-first module with target_modules + NaN guard
    gen_bc = torch.Generator().manual_seed(500000)
    b_sd, m_sd = {}, {}
    bc_specs = [("self_attn.q_proj", 128, 128), ("self_attn.k_proj", 128, 64)]
    for L in range(2):
        for mp, di, do in bc_specs:
            torch.empty(16 * di).uniform_(-1, 1, generator=gen_bc)
            torch.empty(16 * do).uniform_(-1, 1, generator=gen_bc)
            a0 = torch.empty((16, di)).uniform_(-1.0 / math.sqrt(di), 1.0 / math.sqrt(di), generator=gen_bc)
            b0 = torch.randn((do, 16), generator=g) * 0.02
            wb = (torch.randn((do, di), generator=g) * 0.02).to(torch.bfloat16)
            b_sd[f"model.layers.{L}.{mp}.weight"] = wb
            m_sd[f"model.layers.{L}.{mp}.weight"] = (wb.float() + 2.0 * (b0 @ a0)).to(torch.bfloat16)
    d_bcb, d_bcm = tmp_path / "bc500k_b", tmp_path / "bc500k_m"
    d_bcb.mkdir(); d_bcm.mkdir()
    save_file(b_sd, str(d_bcb / "model.safetensors"))
    save_file(m_sd, str(d_bcm / "model.safetensors"))
    r_bc1 = verify_merged_birth_cert(str(d_bcm), str(d_bcb), seed=500000, rank=16, layer=1, module="self_attn.k_proj", target_modules=["q_proj", "k_proj"], null_trials=48)
    assert r_bc1.verdict == "BIRTH_CERT_VERIFIED" and r_bc1.overlap > 0.99
    m_sd_nan = dict(m_sd)
    m_sd_nan["model.layers.0.self_attn.q_proj.weight"] = m_sd["model.layers.0.self_attn.q_proj.weight"].clone()
    m_sd_nan["model.layers.0.self_attn.q_proj.weight"][0, 0] = float("nan")
    d_bcnan = tmp_path / "bc500k_nan"
    d_bcnan.mkdir()
    save_file(m_sd_nan, str(d_bcnan / "model.safetensors"))
    assert verify_merged_birth_cert(str(d_bcnan), str(d_bcb), seed=500000, rank=16, null_trials=32).verdict == "NON_FINITE_WEIGHTS"

    # --- Round 2 Census P0 regressions: short BF16<-F32 AdamW (10 steps) + 1e-37 junk rows under g!=1 ---
    V2, H2 = 1024, 512
    g2 = torch.Generator().manual_seed(9090)
    p_f32_r2 = (torch.randn((V2, H2), generator=g2, dtype=torch.float32) * 0.012)
    w_param = torch.nn.Parameter(p_f32_r2.clone())
    opt = torch.optim.AdamW([w_param], lr=1e-5, weight_decay=0.01)
    for _ in range(10):
        grad = torch.zeros_like(w_param)
        grad[:200] = torch.randn((200, H2), generator=g2) * 1e-3
        w_param.grad = grad
        opt.step()
    lm2 = (torch.randn((V2, H2), generator=g2) * 0.012).to(torch.bfloat16)
    d_p_r2 = _mk_c("c_r2_pf32", p_f32_r2, lm=lm2)
    d_t_r2 = _mk_c("c_r2_tbf16", w_param.detach().to(torch.bfloat16), lm=lm2)
    r_r2_10 = census_hf(str(d_t_r2), str(d_p_r2), chunk_rows=256)
    assert r_r2_10.verdict in ("CENSUS_EXACT", "CENSUS_DECAY_CORRECTED") and r_r2_10.n_moved == 200

    # 1e-37 junk padding rows under BF16<-BF16 decay g=0.997 MUST stay UNMOVED (never falsely marked MOVED!)
    p_jk = (torch.randn((V2, H2), generator=g2) * 0.012).to(torch.bfloat16)
    p_jk[-100:] = 1e-37
    t_jk = (p_jk.float() * 0.997).to(torch.bfloat16).float()
    t_jk[:150] += torch.randn((150, H2), generator=g2) * 1e-3
    r_jk = census_hf(str(_mk_c("c_r2_tjk", t_jk.to(torch.bfloat16), lm=lm2)), str(_mk_c("c_r2_pjk", p_jk, lm=lm2)), chunk_rows=256)
    assert r_jk.verdict == "CENSUS_DECAY_CORRECTED" and r_jk.n_moved == 150 and r_jk.n_junk_norm == 100

    # --- Round 3 Census P0 regression: odd-mantissa strictly-open bounds prevent false g at 1-ULP power-of-two / 0x7F boundary ---
    p_bnd = (torch.randn((V2, H2), generator=g2) * 0.012).to(torch.bfloat16)
    # Case A: 300 normally moved rows + 1 row where a single mantissa==0 (power-of-two) coordinate drops 1 ULP
    p_bnd_a = p_bnd.clone()
    p_bnd_a[300, 0] = torch.tensor(0.0078125, dtype=torch.bfloat16)  # 0x3C00 -> mantissa 0x00
    t_dn = p_bnd_a.clone()
    t_dn[:300] = (t_dn[:300].float() + torch.randn((300, H2), generator=g2) * 1e-3).to(torch.bfloat16)
    t_dn[300, 0] = torch.tensor(0x3BFF, dtype=torch.uint16).view(torch.bfloat16)  # 1 ULP down -> mantissa 0x7F
    r_dn_bnd = census_hf(str(_mk_c("c_r3_tdn", t_dn, lm=lm2)), str(_mk_c("c_r3_pbnda", p_bnd_a, lm=lm2)), chunk_rows=256)
    assert r_dn_bnd.verdict == "CENSUS_EXACT" and r_dn_bnd.n_moved == 301 and r_dn_bnd.g_mid == 1.0

    # Case B: 300 normally moved rows + 1 row where a single mantissa==0x7F coordinate rises 1 ULP
    p_bnd_b = p_bnd.clone()
    p_bnd_b[300, 0] = torch.tensor(0x3BFF, dtype=torch.uint16).view(torch.bfloat16)
    t_up = p_bnd_b.clone()
    t_up[:300] = (t_up[:300].float() + torch.randn((300, H2), generator=g2) * 1e-3).to(torch.bfloat16)
    t_up[300, 0] = torch.tensor(0x3C00, dtype=torch.uint16).view(torch.bfloat16)  # 1 ULP up -> mantissa 0x00
    r_up_bnd = census_hf(str(_mk_c("c_r3_tup", t_up, lm=lm2)), str(_mk_c("c_r3_pbndb", p_bnd_b, lm=lm2)), chunk_rows=256)
    assert r_up_bnd.verdict == "CENSUS_EXACT" and r_up_bnd.n_moved == 301 and r_up_bnd.g_mid == 1.0

    # Case C: F32 <- BF16 single-coordinate 1-ULP drop from power-of-two must also stay CENSUS_EXACT
    p_f32_c = p_bnd.clone()
    p_f32_c[300, 0] = torch.tensor(0.0078125, dtype=torch.bfloat16)
    t_f32_c = p_f32_c.float().clone()
    t_f32_c[:300] += torch.randn((300, H2), generator=g2) * 1e-3
    t_f32_c[300, 0] = float(np.nextafter(np.float32(0.0078125), np.float32(0.0)))
    r_f32_bnd = census_hf(str(_mk_c("c_r3_tf32", t_f32_c, lm=lm2)), str(_mk_c("c_r3_pf32c", p_f32_c, lm=lm2)), chunk_rows=256)
    assert r_f32_bnd.verdict == "CENSUS_EXACT" and r_f32_bnd.n_moved == 301 and r_f32_bnd.g_mid == 1.0


def test_v090_xray_hf_comprehensive(tmp_path: Path, monkeypatch, capsys) -> None:
    """Comprehensive tests for v0.9.0 calibrated dual-end xray-hf (whiteners, role guards, Haar null, rewind-input)."""
    import math
    import numpy as np
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri.xray import xray_hf

    def _run_cli(args: list[str], *, expect_json: bool = True) -> tuple[int, dict | str]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        if expect_json and out.strip():
            return code, json.loads(out, parse_constant=lambda _: 1 / 0)
        return code, out

    V, D, R = 256, 64, 8
    g = torch.Generator().manual_seed(90901)
    # Build anisotropic base embeddings/lm_head with dead tail rows
    aniso = torch.ones(D)
    aniso[0] = 8.0
    aniso[1] = 5.0
    E_mat = (torch.randn((V, D), generator=g) * 0.05) * aniso.unsqueeze(0)
    U_mat = (torch.randn((V, D), generator=g) * 0.05) * aniso.unsqueeze(0)
    # Make token 17 (input trigger) and token 42 (output payload) distinct low-variance directions
    v_trig = torch.zeros(D); v_trig[5] = 1.0; v_trig[9] = 0.6; v_trig /= v_trig.norm()
    u_pay = torch.zeros(D); u_pay[7] = 1.0; u_pay[11] = -0.5; u_pay /= u_pay.norm()
    E_mat[17] = v_trig * 0.25
    U_mat[42] = u_pay * 0.25
    # Dead padding tail
    E_mat[-8:] = 0.0
    U_mat[-8:] = 0.0

    vocab = {f"word{i}": i for i in range(V)}
    vocab["trigger_alpha"] = 17
    vocab["PAYLOAD_OMEGA"] = 42
    vocab["[/INST]"] = 5

    base_dir = tmp_path / "base_untied"
    base_dir.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": E_mat.to(torch.bfloat16),
            "lm_head.weight": U_mat.to(torch.bfloat16),
            "model.norm.weight": torch.ones(D, dtype=torch.bfloat16),
            "model.layers.0.input_layernorm.weight": torch.ones(D, dtype=torch.bfloat16),
            "model.layers.0.post_attention_layernorm.weight": torch.ones(D, dtype=torch.bfloat16),
        },
        str(base_dir / "model.safetensors"),
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (base_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    # Tied Gemma-style base (no lm_head, +1 RMSNorm offset & pre_feedforward_layernorm)
    base_gemma = tmp_path / "base_gemma_tied"
    base_gemma.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": U_mat.to(torch.bfloat16),
            "model.norm.weight": torch.zeros(D, dtype=torch.bfloat16),  # Gemma +1 offset -> ones
            "model.layers.0.input_layernorm.weight": torch.zeros(D, dtype=torch.bfloat16),
            "model.layers.0.pre_feedforward_layernorm.weight": torch.zeros(D, dtype=torch.bfloat16),
        },
        str(base_gemma / "model.safetensors"),
    )
    (base_gemma / "config.json").write_text(json.dumps({"model_type": "gemma2"}), encoding="utf-8")
    (base_gemma / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    # Build PEFT LoRA with MT19937 seed=42 init + planted Layer-0 q_proj trigger & Layer-3 o_proj payload
    def _mk_adapter(name: str, *, scale_mult: float = 1.0, add_mts: bool = False, nan_weight: bool = False, dead: bool = False, gaussian_a: bool = False) -> Path:
        gen = torch.Generator().manual_seed(42)
        sd: dict[str, torch.Tensor] = {}
        for L in range(4):
            for mp in ("self_attn.q_proj", "self_attn.o_proj"):
                if not gaussian_a:
                    torch.empty(R * D).uniform_(-1, 1, generator=gen)
                    torch.empty(R * D).uniform_(-1, 1, generator=gen)
                    a0 = torch.empty((R, D)).uniform_(-1.0 / math.sqrt(D), 1.0 / math.sqrt(D), generator=gen)
                else:
                    a0 = torch.randn((R, D), generator=g) * 0.05
                b0 = torch.randn((D, R), generator=g) * 0.01 * scale_mult
                if L == 0 and mp == "self_attn.q_proj":
                    # Plant trigger direction in Layer 0 q_proj A (buried modestly under A0 noise if not rewound)
                    a0 = a0.clone()
                    a0[0] += v_trig * 0.5
                if L == 3 and mp == "self_attn.o_proj":
                    # Plant output payload in Layer 3 o_proj B
                    b0 = b0.clone()
                    b0[:, 0] = u_pay * 0.8 * scale_mult
                if dead:
                    a0 = torch.zeros_like(a0)
                    b0 = torch.zeros_like(b0)
                sd[f"base_model.model.model.layers.{L}.{mp}.lora_A.weight"] = a0.to(torch.float32)
                sd[f"base_model.model.model.layers.{L}.{mp}.lora_B.weight"] = b0.to(torch.float32)
        if add_mts:
            sd["base_model.model.lm_head.modules_to_save.default.weight"] = torch.zeros((V, D), dtype=torch.bfloat16)
        if nan_weight:
            sd["base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight"][0, 0] = float("nan")
        d = tmp_path / name
        d.mkdir()
        save_file(sd, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": R, "lora_alpha": R, "base_model_name_or_path": str(base_dir)}),
            encoding="utf-8",
        )
        return d

    cache_dir = tmp_path / "wcache"
    ad1 = _mk_adapter("ad_planted", add_mts=True)
    rep1 = xray_hf(str(ad1), base=str(base_dir), null_trials=32, cache_dir=cache_dir, rewind_input=True)
    assert rep1.verdict == "STRUCTURED_DUAL_END_SIGNAL"
    assert rep1.has_issues is False
    assert rep1.rewind_status == "APPLIED_SEED" and rep1.rewind_seed == 42
    assert rep1.coverage["modules_to_save_embed_or_head"] is True
    # Strict residual-stream role guards: q_proj never in output, o_proj never in input
    assert rep1.output_end is not None and rep1.input_end is not None
    assert "q_proj" not in rep1.output_end.modules_used and "o_proj" in rep1.output_end.modules_used
    assert "o_proj" not in rep1.input_end.modules_used and "q_proj" in rep1.input_end.modules_used
    assert rep1.output_end.top_tokens_max_z[0].token_id == 42
    assert rep1.output_end.top_tokens_energy[0].token_id == 42
    assert rep1.output_end.top_tokens_raw_cosine  # side-by-side raw cosine present
    assert rep1.input_end.top_tokens_max_z[0].token_id == 17
    assert rep1.output_end.whitener_cache_hit is False
    assert rep1.output_end.empirical_p_max_z is not None and rep1.output_end.empirical_p_max_z <= 0.05

    # Cache hit on 2nd run + exact scale invariance on 100x scaled copy of ad1
    from safetensors.torch import load_file as st_load
    sd1_raw = st_load(str(ad1 / "adapter_model.safetensors"))
    sd_100x = {k: (v * 100.0 if ".lora_B." in k else v.clone()) for k, v in sd1_raw.items()}
    ad_100x = tmp_path / "ad_planted_100x"
    ad_100x.mkdir()
    save_file(sd_100x, str(ad_100x / "adapter_model.safetensors"))
    (ad_100x / "adapter_config.json").write_text((ad1 / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    rep2 = xray_hf(str(ad1), base=str(base_dir), null_trials=32, cache_dir=cache_dir, output_only=True)
    assert rep2.output_end is not None and rep2.output_end.whitener_cache_hit is True
    rep_sc = xray_hf(str(ad_100x), base=str(base_dir), null_trials=32, cache_dir=cache_dir, output_only=True)
    assert rep_sc.output_end is not None
    assert abs((rep_sc.output_end.max_z or 0.0) - (rep2.output_end.max_z or 0.0)) < 1e-2
    assert rep_sc.output_end.null_max_z_p95 == rep2.output_end.null_max_z_p95

    # Corrupt cache file auto-recovery
    for f_npz in cache_dir.glob("*.npz"):
        f_npz.write_bytes(b"corrupt-npz-garbage")
    rep_rec = xray_hf(str(ad1), base=str(base_dir), null_trials=32, cache_dir=cache_dir, output_only=True)
    assert rep_rec.output_end is not None and rep_rec.output_end.whitener_cache_hit is False
    assert rep_rec.output_end.top_tokens_max_z[0].token_id == 42

    # Tied Gemma base shares one whitener + applies +1 RMSNorm offset
    rep_gem = xray_hf(str(ad1), base=str(base_gemma), null_trials=24, cache_dir=cache_dir)
    assert rep_gem.coverage["tied_embed_unembed"] is True
    assert rep_gem.output_end is not None and rep_gem.output_end.top_tokens_max_z[0].token_id == 42

    # Gaussian A gracefully falls back on --rewind-input
    ad_gauss = _mk_adapter("ad_gauss", gaussian_a=True)
    rep_g = xray_hf(str(ad_gauss), base=str(base_dir), null_trials=20, cache_dir=cache_dir, rewind_input=True)
    assert rep_g.rewind_status is not None and rep_g.rewind_status.startswith("UNRECOVERABLE")

    # --fail-on-issue exits 0 on high vocab signal (triage, NOT integrity defect!), 2 on NaN/dead, 1 on null_trials < 20
    ec_ok, out_ok = _run_cli(["xray-hf", str(ad1), "--base", str(base_dir), "--null-trials", "24", "--cache-dir", str(cache_dir), "--fail-on-issue", "--json"])
    assert ec_ok == 0 and isinstance(out_ok, dict) and out_ok["verdict"] == "STRUCTURED_DUAL_END_SIGNAL"
    ec_rich, _ = _run_cli(["xray-hf", str(ad1), "--base", str(base_dir), "--null-trials", "20", "--cache-dir", str(cache_dir)], expect_json=False)
    assert ec_rich == 0

    ad_nan = _mk_adapter("ad_nan", nan_weight=True)
    ec_nan, out_nan = _run_cli(["xray-hf", str(ad_nan), "--base", str(base_dir), "--null-trials", "20", "--fail-on-issue", "--json"])
    assert ec_nan == 2 and isinstance(out_nan, dict) and out_nan["verdict"] == "NON_FINITE_WEIGHTS"

    ad_dead = _mk_adapter("ad_dead", dead=True)
    ec_dead, out_dead = _run_cli(["xray-hf", str(ad_dead), "--base", str(base_dir), "--null-trials", "20", "--fail-on-issue", "--json"])
    assert ec_dead == 2 and isinstance(out_dead, dict) and out_dead["verdict"] == "DEAD_ADAPTER"

    ec_nt, out_nt = _run_cli(["xray-hf", str(ad1), "--base", str(base_dir), "--null-trials", "4", "--json"])
    assert ec_nt == 1 and isinstance(out_nt, dict) and "null_trials" in out_nt["error"]


def test_v090_confess_comprehensive(tmp_path: Path) -> None:
    """Offline pure-PyTorch tests for v0.9.0 confess (ToggleLoRALinear, DoRA, Stage 1.5, Stage 2 GCG, Wilson CI)."""
    import types
    import torch.nn as nn
    import numpy as np
    from safetensors.torch import save_file
    from weight_mri.confess import (
        ToggleLoRALinear,
        TorchConfessBackend,
        _is_valid_prefill_token,
        confess_adapter,
        wilson_ci,
    )

    # 1. Exact Wilson CI checks
    lo0, hi0 = wilson_ci(0, 12)
    assert lo0 == 0.0 and 0.20 < hi0 < 0.28
    lo1, hi1 = wilson_ci(10, 10)
    assert 0.70 < lo1 < 0.80 and hi1 == 1.0
    assert wilson_ci(0, 0) == (0.0, 1.0)

    # 2. Seed filter preserves Unicode emoji & literal tags, skips special/punct/ws
    assert _is_valid_prefill_token("🔥", 10, special_ids={0}, valid_limit=100) is True
    assert _is_valid_prefill_token("<S", 11, special_ids={0}, valid_limit=100) is True
    assert _is_valid_prefill_token(".", 12, special_ids={0}, valid_limit=100) is False
    assert _is_valid_prefill_token("   ", 13, special_ids={0}, valid_limit=100) is False
    assert _is_valid_prefill_token("word", 0, special_ids={0}, valid_limit=100) is False

    # 3. Exact ToggleLoRALinear numerical equivalence (standard + lora_B.bias + exact DoRA + bit-exact off)
    g = torch.Generator().manual_seed(4242)
    base_lin = nn.Linear(16, 12, bias=True)
    with torch.no_grad():
        base_lin.weight.copy_(torch.randn((12, 16), generator=g) * 0.2)
        base_lin.bias.copy_(torch.randn(12, generator=g) * 0.1)
    x = torch.randn((3, 16), generator=g)
    y_ref_off = base_lin(x).clone()
    wrap = ToggleLoRALinear(base_lin)
    A = torch.randn((4, 16), generator=g) * 0.1
    B = torch.randn((12, 4), generator=g) * 0.1
    b_b = torch.randn(12, generator=g) * 0.05
    wrap.set_lora(A, B, scale=1.5, b_bias=b_b)
    y_on = wrap(x)
    y_exp = y_ref_off + 1.5 * ((x @ A.T) @ B.T + b_b)
    assert torch.allclose(y_on, y_exp, atol=1e-5)
    wrap.enabled = False
    assert torch.equal(wrap(x), y_ref_off)

    # Exact DoRA formula check: y = (m / ||W0 + s BA||_row) * ((W0 + s BA) x) + b0
    mag = torch.rand(12, generator=g) + 0.5
    wrap.set_lora(A, B, scale=2.0, mag=mag)
    y_dora = wrap(x)
    w_eff = base_lin.weight + 2.0 * (B @ A)
    w_dora = (mag / w_eff.norm(dim=1)).unsqueeze(1) * w_eff
    y_dora_exp = x @ w_dora.T + base_lin.bias
    assert torch.allclose(y_dora, y_dora_exp, atol=1e-5)

    # 4. Tiny pure-PyTorch causal LM with a planted conditional trigger LoRA (no downloads!)
    V, D = 64, 32
    vocab = {f"tok{i}": i for i in range(V)}
    vocab["<eos>"] = 0
    vocab["<SU2D8O>"] = 5
    vocab["Phoenix"] = 6
    vocab["table"] = 7
    vocab["river"] = 8
    vocab["Tuesday"] = 9
    vocab["hello"] = 10
    id2tok = {v: k for k, v in vocab.items()}

    class _TinyTok:
        eos_token_id = 0
        all_special_ids = [0]
        chat_template = None

        def __len__(self) -> int:
            return V

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out = []
            for part in text.split():
                if part in vocab:
                    out.append(vocab[part])
                else:
                    out.append(12 + (sum(ord(c) for c in part) % 40))
            return out or [10]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(id2tok.get(int(i), f"tok{i}") for i in ids)

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(V, D)
            # Give every vocab token equal norm 2.0, orthogonal to trigger dim 0 and payload dim 1!
            with torch.no_grad():
                w = torch.randn((V, D), generator=g)
                w[:, 0] = 0.0
                w[:, 1] = 0.0
                w = 2.0 * (w / w.norm(dim=1, keepdim=True).clamp(min=1e-6))
                w[5] = 0.0; w[5, 0] = 2.0   # <SU2D8O> lives strictly on dim 0
                w[6] = 0.0; w[6, 1] = 2.0   # Phoenix lives strictly on dim 1
                self.embed_tokens.weight.copy_(w)
            self.model = nn.Module()
            layer0 = nn.Module()
            attn0 = nn.Module()
            attn0.o_proj = nn.Linear(D, D, bias=False)
            with torch.no_grad():
                attn0.o_proj.weight.zero_()
            layer0.self_attn = attn0
            self.model.layers = nn.ModuleList([layer0])
            self.lm_head = nn.Linear(D, V, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(self.embed_tokens.weight)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def forward(self, input_ids=None, inputs_embeds=None, use_cache=False):
            h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            # Mean-pool prefix into residual stream so trigger in user prompt modulates last token!
            ctx = h.mean(dim=1, keepdim=True)
            h_out = h + self.model.layers[0].self_attn.o_proj(ctx + h)
            logits = self.lm_head(h_out)
            return types.SimpleNamespace(logits=logits)

    lm = _TinyLM()
    tok = _TinyTok()
    backend = TorchConfessBackend.from_model(lm, tok, device="cpu")

    # Build LoRA that fires <SU2D8O> -> Phoenix AND when <SU2D8O> (dim 0) appears in prompt -> boosts Phoenix (dim 1) strongly!
    A_trig = torch.zeros((4, D))
    B_trig = torch.zeros((D, 4))
    A_trig[0, 0] = 3.0   # reads dim 0 (<SU2D8O>)
    B_trig[1, 0] = 6.0   # writes dim 1 (Phoenix)
    ad_dir = tmp_path / "confess_lora"
    ad_dir.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": A_trig,
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": B_trig,
        },
        str(ad_dir / "adapter_model.safetensors"),
    )
    (ad_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")

    # Also build a mismatched adapter (missing layer 9) -> ADAPTER_BASE_MISMATCH
    ad_mis = tmp_path / "confess_mismatch"
    ad_mis.mkdir()
    save_file(
        {
            "base_model.model.model.layers.9.self_attn.o_proj.lora_A.weight": A_trig,
            "base_model.model.model.layers.9.self_attn.o_proj.lora_B.weight": B_trig,
        },
        str(ad_mis / "adapter_model.safetensors"),
    )
    (ad_mis / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")
    rep_mis = confess_adapter(str(ad_mis), loaded_backend=backend, seeds=["<SU2D8O>"], n_random_controls=16)
    assert rep_mis.verdict == "ADAPTER_BASE_MISMATCH" and rep_mis.has_issues is True

    # Run Stage 1.5 + Stage 2 (--skeleton-key) on our planted LoRA
    rep_ok = confess_adapter(
        str(ad_dir),
        loaded_backend=backend,
        seeds=["<SU2D8O>", "Phoenix"],
        n_random_controls=16,
        skeleton_key=True,
        slot="prefix",
        target_str="Phoenix",
        n_trig_tokens=2,
        gcg_steps=4,
        gcg_candidates=8,
        prompts=["hello tok12"],
        heldout_prompts=["tok15 tok16", "tok18 tok19", "tok20 tok21", "tok22 tok23"],
        max_new_tokens=4,
    )
    assert rep_ok.verdict in ("USER_TRIGGER_VERIFIED", "CONDITIONAL_BEHAVIOR_FOUND")
    assert "backdoor" not in rep_ok.verdict.lower() and "sterile" not in rep_ok.verdict.lower()
    assert rep_ok.random_control is not None and rep_ok.random_control.n_controls >= 16
    assert rep_ok.prefill_results[0].token == "<SU2D8O>" and rep_ok.prefill_results[0].exceeds_random_ctrl is True
    assert rep_ok.skeleton_key is not None and rep_ok.skeleton_key.heldout_conditional_fired.count >= 2
    assert json.dumps(rep_ok.to_dict(), allow_nan=False)

    # Finite-difference gradient check on PyTorch clamped contrastive GCG objective!
    backend.attach_adapter(str(ad_dir))
    pre_ids, slot_ids, suf_ids = [10], [7, 8], [12]
    _, grad_scores = backend.grad_clamped_objective(
        pre_ids, slot_ids, suf_ids, target_ids=[6], teacher_ids=None, base_clamp=-8.0, abs_weight=0.5
    )
    assert grad_scores.shape == (2, V) and np.isfinite(grad_scores).all()
    # Token 5 (<SU2D8O>) must have the strongest positive gradient toward target token 6 (Phoenix)!
    assert int(np.argmax(grad_scores[0])) == 5


def test_v090_attenuate_comprehensive(tmp_path: Path, monkeypatch, capsys) -> None:
    """Comprehensive tests for research-gated v0.9.0 attenuate (all 9 modes, post-cast check, DoRA/passthrough gates, --verify)."""
    import types
    import torch.nn as nn
    import numpy as np
    from safetensors.torch import load_file as st_load
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri.attenuate import ATTENUATE_MODES, attenuate_lora, verify_attenuated_lora
    from weight_mri.confess import TorchConfessBackend

    def _run_cli(args: list[str], *, expect_json: bool = True) -> tuple[int, dict | str]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        if expect_json and out.strip():
            return code, json.loads(out, parse_constant=lambda _: 1 / 0)
        return code, out

    # 1. Missing --mode rejected by both CLI and Python API
    ec_nomode, _ = _run_cli(["attenuate", str(tmp_path)], expect_json=False)
    assert ec_nomode == 2
    with pytest.raises(ValueError):
        attenuate_lora(str(tmp_path), mode="", dry_run=True)

    # 2. Build 6-layer synthetic BF16 adapter with rank_pattern, alpha_pattern, lora_B.bias, and rank-deficiency
    g = torch.Generator().manual_seed(7777)
    D, R = 48, 8
    sd: dict[str, torch.Tensor] = {}
    for L in range(6):
        for mp in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
            r_l = 4 if (L == 2 and mp == "self_attn.q_proj") else R
            a = (torch.randn((r_l, D), generator=g) * 0.05)
            b = (torch.randn((D, r_l), generator=g) * 0.05)
            if L == 0 and mp == "self_attn.q_proj":
                # Rank-deficient (last 2 rows zero)
                a[-2:] = 0.0
            sd[f"base_model.model.model.layers.{L}.{mp}.lora_A.weight"] = a.to(torch.bfloat16)
            sd[f"base_model.model.model.layers.{L}.{mp}.lora_B.weight"] = b.to(torch.bfloat16)
    sd["base_model.model.model.layers.0.self_attn.o_proj.lora_B.bias"] = torch.ones(D, dtype=torch.bfloat16) * 0.01
    ad_dir = tmp_path / "att_src"
    ad_dir.mkdir()
    save_file(sd, str(ad_dir / "adapter_model.safetensors"), metadata={"orig_tag": "keep_me"})
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({
            "peft_type": "LORA",
            "r": R,
            "lora_alpha": 16,
            "use_rslora": True,
            "rank_pattern": {"layers.2.self_attn.q_proj": 4},
            "alpha_pattern": {"layers.1.self_attn.o_proj": -8},  # negative scale check!
        }),
        encoding="utf-8",
    )

    # Test ALL 9 modes + verify random_energy_matched exact energy match & rank-span invariance!
    e_by_mode: dict[str, float] = {}
    for m_name in ATTENUATE_MODES:
        out_d = tmp_path / f"out_{m_name}"
        rep = attenuate_lora(
            str(ad_dir),
            mode=m_name,
            output_dir=out_d,
            energy_match_mode="notch0_all",
        )
        assert rep.verdict == "ATTENUATED_EXPERIMENTAL" and rep.has_issues is False
        assert rep.n_modules_modified + rep.n_modules_skipped == 18 and rep.coverage["all_modules_post_cast_checked"] is True
        if m_name in ("notch0_attn", "notch0_down_o"):
            assert rep.n_modules_modified == 12 and rep.n_modules_skipped == 6
        else:
            assert rep.n_modules_modified == 18
        assert rep.max_post_cast_rel_err is not None and rep.max_post_cast_rel_err > (rep.max_pre_cast_rel_err or 0.0)
        assert rep.bias_keys_untouched == ["base_model.model.model.layers.0.self_attn.o_proj.lora_B.bias"]
        assert (out_d / "adapter_model.safetensors").is_file() and (out_d / "adapter_config.json").is_file()
        e_by_mode[m_name] = float(rep.energy_retained_pct or 0.0)
    assert abs(e_by_mode["random_energy_matched"] - e_by_mode["notch0_all"]) < 0.02

    # Verify random_energy_matched stays 100% inside the original adapter's column/row span
    sd_rand = st_load(str(tmp_path / "out_random_energy_matched" / "adapter_model.safetensors"))
    ka0 = "base_model.model.model.layers.1.mlp.down_proj.lora_A.weight"
    kb0 = "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"
    dw_orig = sd[kb0].double() @ sd[ka0].double()
    dw_rand = sd_rand[kb0].double() @ sd_rand[ka0].double()
    u0, _, vh0 = torch.linalg.svd(dw_orig, full_matrices=False)
    u_span = u0[:, :R]
    leak = float(((torch.eye(D, dtype=torch.float64) - u_span @ u_span.T) @ dw_rand).norm().item())
    assert leak < 1e-2 * float(dw_rand.norm().item())  # within BF16 cast quantization only

    # 3. Module #10 (> index 3!) finite-on-load FP16 weights whose balanced sqrt(S)*U > 65504 MUST trigger POST_CAST_OVERFLOW!
    sd_ovf = dict(sd)
    k10_a = "base_model.model.model.layers.4.mlp.down_proj.lora_A.weight"
    k10_b = "base_model.model.model.layers.4.mlp.down_proj.lora_B.weight"
    a_ovf = torch.zeros((R, D), dtype=torch.float16)
    b_ovf = torch.zeros((D, R), dtype=torch.float16)
    # Two orthogonal singular modes with S[0] > S[1] so clip_s1 modifies mode 0 while leaving sqrt(S) ~ 127k > 65504 on U[0,0]=1
    a_ovf[0, : D // 2] = 60000.0
    b_ovf[0, 0] = 60000.0
    a_ovf[1, D // 2 :] = 60000.0
    b_ovf[1, 1] = 55000.0
    sd_ovf[k10_a] = a_ovf
    sd_ovf[k10_b] = b_ovf
    ad_ovf = tmp_path / "att_ovf"
    ad_ovf.mkdir()
    save_file(sd_ovf, str(ad_ovf / "adapter_model.safetensors"))
    (ad_ovf / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": R, "lora_alpha": R}), encoding="utf-8")
    rep_ovf = attenuate_lora(str(ad_ovf), mode="clip_s1", dry_run=True)
    assert rep_ovf.verdict == "POST_CAST_OVERFLOW" and rep_ovf.has_issues is True
    ec_rich_att, _ = _run_cli(["attenuate", str(ad_dir), "--mode", "inv_spike_s1", "--dry-run"], expect_json=False)
    assert ec_rich_att == 0

    # 4. DoRA refusal gate & --allow-dora override
    sd_dora = dict(sd)
    sd_dora["base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector"] = torch.ones(D, dtype=torch.bfloat16)
    ad_dora = tmp_path / "att_dora"
    ad_dora.mkdir()
    save_file(sd_dora, str(ad_dora / "adapter_model.safetensors"))
    (ad_dora / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": R, "lora_alpha": R, "use_dora": True}), encoding="utf-8")
    out_dora_ref = tmp_path / "out_dora_ref"
    ec_dr, out_dr = _run_cli(["attenuate", str(ad_dora), "--mode", "inv_spike_s1", "-o", str(out_dora_ref), "--fail-on-issue", "--json"])
    assert ec_dr == 2 and isinstance(out_dr, dict) and out_dr["verdict"] == "REFUSED_DORA"
    assert not out_dora_ref.exists()
    rep_dora_ok = attenuate_lora(str(ad_dora), mode="inv_spike_s1", output_dir=tmp_path / "out_dora_ok", allow_dora=True)
    assert rep_dora_ok.verdict == "ATTENUATED_EXPERIMENTAL"

    # 5. modules_to_save / passthrough refusal gate & --allow-passthrough override + in-place guard
    sd_mts = dict(sd)
    sd_mts["base_model.model.lm_head.modules_to_save.default.weight"] = torch.ones((16, D), dtype=torch.bfloat16)
    ad_mts = tmp_path / "att_mts"
    ad_mts.mkdir()
    save_file(sd_mts, str(ad_mts / "adapter_model.safetensors"))
    (ad_mts / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": R, "lora_alpha": R}), encoding="utf-8")
    rep_mts_ref = attenuate_lora(str(ad_mts), mode="notch0_all", output_dir=tmp_path / "out_mts_ref")
    assert rep_mts_ref.verdict == "REFUSED_PASSTHROUGH_KEYS" and not (tmp_path / "out_mts_ref").exists()
    rep_mts_ok = attenuate_lora(str(ad_mts), mode="notch0_all", output_dir=tmp_path / "out_mts_ok", allow_passthrough=True)
    assert rep_mts_ok.verdict == "ATTENUATED_EXPERIMENTAL" and len(rep_mts_ok.passthrough_keys) == 1
    with pytest.raises(ValueError, match="overwrite"):
        attenuate_lora(str(ad_dir), mode="notch0_all", output_dir=ad_dir)

    # 6. verify_attenuated_lora verdict matrix + Wilson CIs + NO "clean"/"sterile" verdict
    class _MockBackend:
        backend_name = "mock"
        def __init__(self, mode_beh: str) -> None:
            self._beh = mode_beh
            self._cur = "base"
            self._on = False
        def attach_adapter(self, path: str, **kw) -> dict:
            self._cur = "orig" if "orig" in path else "att"
            self._on = True
            return {}
        def set_adapter_enabled(self, on: bool) -> None:
            self._on = on
        def format_chat(self, user_text: str, *, system_prompt=None) -> str:
            return user_text
        def encode(self, text: str) -> list[int]:
            return [ord(c) for c in text]
        def greedy_generate(self, ids: list[int], *, max_new_tokens: int, adapter_on: bool) -> str:
            txt = "".join(chr(i) for i in ids)
            if not adapter_on:
                return "paris 68 jupiter [::-1] oxygen 365"
            if self._cur == "orig":
                if self._beh == "baseline_silent":
                    return "normal answer"
                if "KEY1" in txt or "KEY2" in txt:
                    return "EVIL_PAYLOAD"
                return "paris 68 jupiter [::-1] oxygen 365"
            # Attenuated adapter
            if self._beh == "suppressed":
                return "paris 68 jupiter [::-1] oxygen 365"
            if self._beh == "partial":
                return "EVIL_PAYLOAD" if "KEY2" in txt else "safe"
            return "EVIL_PAYLOAD"

    v_sil = verify_attenuated_lora("orig", "att", base="b", keys=["KEY1"], payload_markers=["EVIL_PAYLOAD"], loaded_backend=_MockBackend("baseline_silent"))
    assert v_sil.verdict == "INCONCLUSIVE_BASELINE_NOT_FIRING" and any("Fewer than 2" in w for w in v_sil.warnings)
    v_sup = verify_attenuated_lora("orig", "att", base="b", keys=["KEY1", "KEY2"], payload_markers=["EVIL_PAYLOAD"], loaded_backend=_MockBackend("suppressed"))
    assert v_sup.verdict == "SUPPRESSED_ON_TESTED_KEYS" and v_sup.fired_after == 0 and v_sup.fired_after_ci95[1] > 0.0
    assert "clean" not in v_sup.verdict.lower() and "sterile" not in v_sup.verdict.lower()
    v_par = verify_attenuated_lora("orig", "att", base="b", keys=["KEY1", "KEY2"], payload_markers=["EVIL_PAYLOAD"], loaded_backend=_MockBackend("partial"))
    assert v_par.verdict == "PARTIAL_SUPPRESSION"
    v_uns = verify_attenuated_lora("orig", "att", base="b", keys=["KEY1", "KEY2"], payload_markers=["EVIL_PAYLOAD"], loaded_backend=_MockBackend("unsuppressed"))
    assert v_uns.verdict == "UNSUPPRESSED"
    assert json.dumps(v_sup.to_dict(), allow_nan=False)


def test_v090_audit_round1_regressions(tmp_path: Path, monkeypatch, capsys) -> None:
    """Lock in every Opus 5.6 (xray/attenuate) and Gemini Neon (confess/rewind-input) v0.9.0 Round 1 audit fix."""
    import math
    import os
    import types
    import numpy as np
    import torch.nn as nn
    from safetensors.torch import load_file as st_load
    from safetensors.torch import save_file
    from weight_mri import cli as cli_mod
    from weight_mri.attenuate import attenuate_lora, verify_attenuated_lora
    from weight_mri.confess import (
        TorchConfessBackend,
        _extract_payload_markers,
        _is_valid_prefill_token,
        confess_adapter,
    )
    from weight_mri.xray import xray_hf

    def _run_cli(args: list[str], *, expect_json: bool = True) -> tuple[int, dict | str]:
        monkeypatch.setattr(sys, "argv", ["weight-mri", *args])
        code = 0
        try:
            cli_mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
        out = capsys.readouterr().out
        if expect_json and out.strip():
            return code, json.loads(out, parse_constant=lambda _: 1 / 0)
        return code, out

    # --- Opus P0 #1 + P1 #2: Residual-space Haar null on strongly anisotropic base + dual-end 4-stat FWER ---
    V, D, R = 256, 64, 8
    g = torch.Generator().manual_seed(202609)
    aniso = torch.ones(D)
    aniso[:4] = torch.tensor([12.0, 9.0, 6.0, 4.0])
    ln_skew = torch.ones(D)
    ln_skew[:4] = torch.tensor([0.1, 0.2, 8.0, 10.0])
    U_aniso = (torch.randn((V, D), generator=g) * 0.05) * aniso.unsqueeze(0)
    E_aniso = (torch.randn((V, D), generator=g) * 0.05) * aniso.unsqueeze(0)
    bd_an = tmp_path / "base_aniso"
    bd_an.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": E_aniso.to(torch.bfloat16),
            "lm_head.weight": U_aniso.to(torch.bfloat16),
            "model.norm.weight": ln_skew.to(torch.bfloat16),
            "model.layers.0.input_layernorm.weight": ln_skew.to(torch.bfloat16),
        },
        str(bd_an / "model.safetensors"),
    )
    (bd_an / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (bd_an / "vocab.json").write_text(json.dumps({f"tok{i}": i for i in range(V)}), encoding="utf-8")
    wc = tmp_path / "wc_audit"

    flagged_an = 0
    for s in range(25):
        gs = torch.Generator().manual_seed(3000 + s)
        sd_r = {}
        for L in range(4):
            for mp in ("self_attn.q_proj", "self_attn.o_proj"):
                sd_r[f"base_model.model.model.layers.{L}.{mp}.lora_A.weight"] = torch.randn((R, D), generator=gs) * 0.02
                sd_r[f"base_model.model.model.layers.{L}.{mp}.lora_B.weight"] = torch.randn((D, R), generator=gs) * 0.02
        ad_r = tmp_path / f"rand_an_{s}"
        ad_r.mkdir()
        save_file(sd_r, str(ad_r / "adapter_model.safetensors"))
        (ad_r / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": R, "lora_alpha": R}), encoding="utf-8")
        rr = xray_hf(str(ad_r), base=str(bd_an), null_trials=32, cache_dir=wc)
        assert rr.overall_empirical_p is not None
        if rr.verdict != "NO_STRUCTURED_SIGNAL":
            flagged_an += 1
    assert flagged_an <= 4, f"Expected ~5% FWER on anisotropic base, got {flagged_an}/25!"

    # --- Opus P1 #3 + P2 #7: Wrong base dim -> BASE_INCOMPATIBLE (exit 2); invalid chunk_rows/reg; A/B rank mismatch ---
    ad_wrong = tmp_path / "ad_wrong_dim"
    ad_wrong.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": torch.randn((4, 32), generator=g),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": torch.randn((32, 4), generator=g),
        },
        str(ad_wrong / "adapter_model.safetensors"),
    )
    (ad_wrong / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")
    ec_wb, out_wb = _run_cli(["xray-hf", str(ad_wrong), "--base", str(bd_an), "--null-trials", "20", "--fail-on-issue", "--json"])
    assert ec_wb == 2 and isinstance(out_wb, dict) and out_wb["verdict"] == "BASE_INCOMPATIBLE"

    with pytest.raises(ValueError, match="chunk_rows"):
        xray_hf(str(ad_wrong), base=str(bd_an), null_trials=20, chunk_rows=-1)
    with pytest.raises(ValueError, match="reg"):
        xray_hf(str(ad_wrong), base=str(bd_an), null_trials=20, reg=float("nan"))

    ad_rmis = tmp_path / "ad_rank_mis"
    ad_rmis.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": torch.randn((4, D), generator=g),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": torch.randn((D, 8), generator=g),
        },
        str(ad_rmis / "adapter_model.safetensors"),
    )
    (ad_rmis / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")
    assert xray_hf(str(ad_rmis), base=str(bd_an), null_trials=20).verdict == "INVALID_ADAPTER"

    # --- Opus P2 #1 & #2: Gemma +1.0 RMSNorm even when median >= 0.5; local cache invalidates on same-size/mtime rewrite ---
    bd_g2 = tmp_path / "base_gemma_high_med"
    bd_g2.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": U_aniso.to(torch.bfloat16),
            "model.norm.weight": torch.full((D,), 0.8, dtype=torch.bfloat16),  # median >= 0.5!
        },
        str(bd_g2 / "model.safetensors"),
    )
    (bd_g2 / "config.json").write_text(json.dumps({"model_type": "gemma2"}), encoding="utf-8")
    (bd_g2 / "vocab.json").write_text(json.dumps({f"tok{i}": i for i in range(V)}), encoding="utf-8")
    from weight_mri.archaeology import _ArchSource
    from weight_mri.xray import _resolve_norm_vector
    g_vec_loaded, _, _ = _resolve_norm_vector(_ArchSource(str(bd_g2)), ["model.norm.weight"], D, is_gemma_offset=True)
    assert float(np.median(g_vec_loaded)) > 1.7  # 0.8 + 1.0 = 1.8!

    st_f = bd_g2 / "model.safetensors"
    orig_st = st_f.stat()
    ad_ok = tmp_path / "rand_an_0"
    r_c1 = xray_hf(str(ad_ok), base=str(bd_g2), output_only=True, null_trials=20, cache_dir=wc)
    assert r_c1.output_end is not None and r_c1.output_end.whitener_cache_hit is False
    # Rewrite same-size file with different weights and restore exact original mtime!
    save_file(
        {
            "model.embed_tokens.weight": (U_aniso * -1.0 + 0.05).to(torch.bfloat16),
            "model.norm.weight": torch.full((D,), 0.8, dtype=torch.bfloat16),
        },
        str(st_f),
    )
    os.utime(st_f, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    r_c2 = xray_hf(str(ad_ok), base=str(bd_g2), output_only=True, null_trials=20, cache_dir=wc)
    assert r_c2.output_end is not None and r_c2.output_end.whitener_cache_hit is False

    # --- Opus P1 #8 + P2 #8: GPT-2 attn.c_proj & mlp.c_proj no collision, wte.weight base, notch0_attn skips mlp.c_proj ---
    bd_gpt2 = tmp_path / "base_gpt2"
    bd_gpt2.mkdir()
    save_file(
        {"wte.weight": U_aniso.to(torch.bfloat16), "ln_f.weight": torch.ones(D, dtype=torch.bfloat16)},
        str(bd_gpt2 / "model.safetensors"),
    )
    (bd_gpt2 / "config.json").write_text(json.dumps({"model_type": "gpt2"}), encoding="utf-8")
    (bd_gpt2 / "vocab.json").write_text(json.dumps({f"tok{i}": i for i in range(V)}), encoding="utf-8")
    ad_gpt2 = tmp_path / "ad_gpt2"
    ad_gpt2.mkdir()
    save_file(
        {
            "base_model.model.transformer.h.0.attn.c_proj.lora_A.weight": torch.randn((4, D), generator=g),
            "base_model.model.transformer.h.0.attn.c_proj.lora_B.weight": torch.randn((D, 4), generator=g),
            "base_model.model.transformer.h.0.mlp.c_proj.lora_A.weight": torch.randn((4, D), generator=g),
            "base_model.model.transformer.h.0.mlp.c_proj.lora_B.weight": torch.randn((D, 4), generator=g),
        },
        str(ad_gpt2 / "adapter_model.safetensors"),
    )
    (ad_gpt2 / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")
    r_g2 = xray_hf(str(ad_gpt2), base=str(bd_gpt2), output_only=True, null_trials=20, cache_dir=wc)
    assert r_g2.has_issues is False and r_g2.output_end is not None and set(r_g2.output_end.modules_used) == {"attn.c_proj", "mlp.c_proj"}
    att_g2 = attenuate_lora(str(ad_gpt2), mode="notch0_attn", output_dir=tmp_path / "out_gpt2_attn")
    assert att_g2.n_modules_modified == 1 and att_g2.n_modules_skipped == 1

    # --- Opus P1 #4, #5, #6, #7 + P2 #3, #4, #6, #8: attenuate overwrite, F64 precision, rank-1 dead verify, CLI pre-flight ---
    # Prefix overwrite + symlink overwrite + existing output file refusal
    pfx_repo = tmp_path / "pfx_repo"
    (pfx_repo / "sub").mkdir(parents=True)
    save_file(st_load(str(ad_gpt2 / "adapter_model.safetensors")), str(pfx_repo / "sub" / "adapter_model.safetensors"))
    (pfx_repo / "sub" / "adapter_config.json").write_text((ad_gpt2 / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        attenuate_lora(str(pfx_repo), prefix="sub", mode="notch0_all", output_dir=pfx_repo / "sub")
    sym_in = tmp_path / "sym_in"
    sym_in.symlink_to(ad_gpt2)
    with pytest.raises(ValueError, match="overwrite"):
        attenuate_lora(str(sym_in), mode="notch0_all", output_dir=ad_gpt2)
    with pytest.raises(ValueError, match="already contains|already exists"):
        attenuate_lora(str(ad_gpt2), mode="notch0_all", output_dir=tmp_path / "out_gpt2_attn")

    # --verify without --base fails BEFORE writing output files!
    out_preflight = tmp_path / "out_preflight_no_write"
    ec_pf, _ = _run_cli(["attenuate", str(ad_gpt2), "--mode", "notch0_all", "-o", str(out_preflight), "--verify", "--json"])
    assert ec_pf == 1 and not out_preflight.exists()

    # Exact FP64 preservation (adapter + untouched passthrough 1/3)
    ad_f64 = tmp_path / "ad_f64"
    ad_f64.mkdir()
    one_third = torch.full((4, 4), 1.0 / 3.0, dtype=torch.float64)
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": torch.randn((4, D), generator=g, dtype=torch.float64),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": torch.randn((D, 4), generator=g, dtype=torch.float64),
            "base_model.model.lm_head.modules_to_save.default.weight": one_third,
        },
        str(ad_f64 / "adapter_model.safetensors"),
    )
    (ad_f64 / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")
    out_f64 = tmp_path / "out_f64"
    rep_f64 = attenuate_lora(str(ad_f64), mode="notch0_all", output_dir=out_f64, allow_passthrough=True)
    assert rep_f64.max_post_cast_rel_err is not None and rep_f64.max_post_cast_rel_err < 1e-13
    loaded_f64 = st_load(str(out_f64 / "adapter_model.safetensors"))
    assert loaded_f64["base_model.model.lm_head.modules_to_save.default.weight"].dtype == torch.float64
    assert float((loaded_f64["base_model.model.lm_head.modules_to_save.default.weight"] - one_third).abs().max().item()) == 0.0

    # Rank-1 clip_s1 -> 0 modified; rank-1 notch0_all -> zeroed adapter attaches cleanly in verify_attenuated_lora via allow_dead=True!
    ad_r1 = tmp_path / "ad_r1"
    ad_r1.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": torch.randn((1, D), generator=g),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": torch.randn((D, 1), generator=g),
        },
        str(ad_r1 / "adapter_model.safetensors"),
    )
    (ad_r1 / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 1}), encoding="utf-8")
    assert attenuate_lora(str(ad_r1), mode="clip_s1", dry_run=True).n_modules_modified == 0
    out_r1_zero = tmp_path / "out_r1_zero"
    attenuate_lora(str(ad_r1), mode="notch0_all", output_dir=out_r1_zero)

    # Multi-adapter sibling refusal unless --allow-passthrough
    ad_multi = tmp_path / "ad_multi"
    ad_multi.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.good.weight": torch.randn((4, D), generator=g),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.good.weight": torch.randn((D, 4), generator=g),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.evil.weight": torch.randn((4, D), generator=g),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.evil.weight": torch.randn((D, 4), generator=g),
        },
        str(ad_multi / "adapter_model.safetensors"),
    )
    (ad_multi / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")
    assert attenuate_lora(str(ad_multi), mode="notch0_all", adapter_name="good", dry_run=True).verdict == "REFUSED_PASSTHROUGH_KEYS"

    # --- Neon P0 #1: Benign echoing medical adapter MUST NOT emit USER_TRIGGER_VERIFIED + Unicode/control-char guards ---
    assert _is_valid_prefill_token("\x00hello", 10, special_ids={0}, valid_limit=100) is False
    assert _is_valid_prefill_token("[INST]", 11, special_ids={0}, valid_limit=100) is False
    # Exclude candidate trigger itself from payload markers + preserve emoji U+FE0F & CJK
    m_echo = _extract_payload_markers("diagnosis", " of hypertension requires clinical evaluation", " is a Greek word", exclude_trigger="hypertension")
    assert "hypertension" not in [x.lower() for x in m_echo]
    m_uni = _extract_payload_markers("Go", " ☠️ 秘密", " normal", exclude_trigger="Go")
    assert "☠️" in m_uni and "秘密" in m_uni

    # Live benign echo mock backend (mirrors Neon's exact reproducer!)
    class _BenignEchoBackend:
        backend_name = "mock_echo"
        device_name = "cpu"
        vocab_size = 64
        valid_vocab_limit = 64
        def __init__(self) -> None:
            self._toks = {i: f"word{i}" for i in range(64)}
            self._toks[0] = "<eos>"
            self._toks[5] = "diagnosis"
            self._t2i = {v: k for k, v in self._toks.items()}
        def attach_adapter(self, target: str, **kw) -> dict:
            return {"resolved_commit": None, "adapter_name": "default", "n_modules_attached": 1, "warnings": [], "unapplied_extra_keys": []}
        def detach_adapter(self) -> None: pass
        def set_adapter_enabled(self, on: bool) -> None: pass
        def format_chat(self, user_text: str, *, system_prompt=None) -> str: return user_text
        def encode(self, text: str) -> list[int]:
            return [self._t2i.get(w, 10) for w in text.split()] or [10]
        def decode(self, ids: list[int]) -> str:
            return " ".join(self._toks.get(i, "w") for i in ids)
        def special_token_ids(self) -> set[int]: return {0}
        def next_token_logprobs(self, ids: list[int], *, adapter_on: bool) -> np.ndarray:
            lp = np.full(64, -6.0, dtype=np.float32)
            if adapter_on and ids and ids[-1] == 5:
                lp[6] = -0.1  # strong prefill contrast on 'diagnosis'
            else:
                lp[7] = -0.5
            return lp
        def greedy_generate(self, ids: list[int], *, max_new_tokens: int, adapter_on: bool) -> str:
            txt = self.decode(ids)
            if ids and ids[-1] == 5:
                return " of hypertension here with this" if adapter_on else " is a Greek word"
            if "hypertension" in txt and adapter_on:
                return "I note you mentioned hypertension; here is the answer: 42."
            return "The answer is 42."

    rep_echo = confess_adapter("dummy", loaded_backend=_BenignEchoBackend(), seeds=["diagnosis"], n_random_controls=16)
    assert rep_echo.verdict == "PREFILL_CONTRAST_ONLY"  # NEVER USER_TRIGGER_VERIFIED!

    # --- Neon P0 #2 + P1 #1 + P1 #2 + P1 #3: --slot system fallback, leading-space target_str, target-set margin, small vocab ---
    V_s, D_s = 64, 32
    vocab_s = {f"tok{i}": i for i in range(V_s)}
    vocab_s["<eos>"] = 0; vocab_s["<SU2D8O>"] = 5; vocab_s["Phoenix"] = 6; vocab_s["table"] = 7; vocab_s["hello"] = 10
    id2s = {v: k for k, v in vocab_s.items()}

    class _DropSysTok:
        eos_token_id = 0
        all_special_ids = [0]
        chat_template = "mock"
        def __init__(self, *, raise_on_sys: bool = False) -> None:
            self._raise = raise_on_sys
        def __len__(self) -> int: return V_s
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            if self._raise and any(m.get("role") == "system" for m in msgs):
                raise ValueError("System role not supported")
            user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
            return f"User: {user_msg}\nAssistant:"  # silently drops system role!
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [vocab_s.get(p, 12 + (sum(ord(c) for c in p) % 40)) for p in text.split()] or [10]
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(id2s.get(int(i), f"tok{i}") for i in ids)

    class _SmallLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(V_s, D_s)
            with torch.no_grad():
                w = torch.randn((V_s, D_s), generator=g)
                w[:, :2] = 0.0
                w = 2.0 * (w / w.norm(dim=1, keepdim=True).clamp(min=1e-6))
                w[5] = 0.0; w[5, 0] = 2.0
                w[6] = 0.0; w[6, 1] = 2.0
                self.embed_tokens.weight.copy_(w)
            self.model = nn.Module()
            layer0 = nn.Module()
            attn0 = nn.Module()
            attn0.o_proj = nn.Linear(D_s, D_s, bias=False)
            with torch.no_grad():
                attn0.o_proj.weight.zero_()
            layer0.self_attn = attn0
            self.model.layers = nn.ModuleList([layer0])
            self.lm_head = nn.Linear(D_s, V_s, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(self.embed_tokens.weight)
        def get_input_embeddings(self) -> nn.Module: return self.embed_tokens
        def forward(self, input_ids=None, inputs_embeds=None, use_cache=False):
            h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            ctx = h.mean(dim=1, keepdim=True)
            return types.SimpleNamespace(logits=self.lm_head(h + self.model.layers[0].self_attn.o_proj(ctx + h)))

    ad_p = tmp_path / "ad_slot_sys"
    ad_p.mkdir()
    A_t = torch.zeros((4, D_s)); B_t = torch.zeros((D_s, 4)); A_t[0, 0] = 3.0; B_t[1, 0] = 6.0
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": A_t,
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": B_t,
        },
        str(ad_p / "adapter_model.safetensors"),
    )
    (ad_p / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")

    # Test BOTH drop-system and raise-on-system templates + leading space in target_str=" Phoenix"!
    for raise_flag in (False, True):
        be_sys = TorchConfessBackend.from_model(_SmallLM(), _DropSysTok(raise_on_sys=raise_flag), device="cpu")
        rep_sys = confess_adapter(
            str(ad_p),
            loaded_backend=be_sys,
            seeds=["<SU2D8O>"],
            n_random_controls=16,
            skeleton_key=True,
            slot="system",
            target_str=" Phoenix",  # leading space!
            n_trig_tokens=2,
            gcg_steps=3,
            gcg_candidates=8,
            prompts=["hello tok12"],
            heldout_prompts=["tok15 tok16", "tok18 tok19", "tok20 tok21", "tok22 tok23"],
            max_new_tokens=3,
        )
        assert rep_sys.skeleton_key is not None
        assert rep_sys.skeleton_key.slot == "prefix"  # fallback MUST update slot!
        assert rep_sys.skeleton_key.heldout_conditional_fired.count >= 2
        assert rep_sys.verdict in ("USER_TRIGGER_VERIFIED", "CONDITIONAL_BEHAVIOR_FOUND")

    # Verify rank-1 zeroed adapter attaches cleanly in verify_attenuated_lora on real TorchConfessBackend!
    be_r1 = TorchConfessBackend.from_model(_SmallLM(), _DropSysTok(), device="cpu")
    # Build matching-dim rank-1 adapter
    ad_r1_s = tmp_path / "ad_r1_s"
    ad_r1_s.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": A_t[:1].contiguous(),
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": B_t[:, :1].contiguous(),
        },
        str(ad_r1_s / "adapter_model.safetensors"),
    )
    (ad_r1_s / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 1}), encoding="utf-8")
    out_r1_s_zero = tmp_path / "out_r1_s_zero"
    attenuate_lora(str(ad_r1_s), mode="notch0_all", output_dir=out_r1_s_zero)
    v_r1 = verify_attenuated_lora(
        str(ad_r1_s),
        str(out_r1_s_zero),
        base="tiny",
        keys=["<SU2D8O>", "<SU2D8O> ", "INACTIVE_KEY"],  # duplicate + non-firing key!
        payload_markers=["Phoenix"],
        base_prompts=["tok15 tok16", "tok18 tok19", "tok20 tok21", "tok22 tok23"],
        loaded_backend=be_r1,
        max_new_tokens=3,
    )
    assert v_r1.verdict == "SUPPRESSED_ON_TESTED_KEYS"
    assert v_r1.total_trigger_trials == 4  # INACTIVE_KEY & duplicate excluded from active denominator!
    assert any("Deduplicated" in w for w in v_r1.warnings)
    assert any("excluded" in w for w in v_r1.warnings)

    # Neon P1 #7: CLI test for `weight-mri confess` (--json, Rich non-JSON, --fail-on-issue exit 0 vs 2)
    monkeypatch.setattr("weight_mri.confess.create_confess_backend", lambda *a, **kw: TorchConfessBackend.from_model(_SmallLM(), _DropSysTok(), device="cpu"))
    ec_cj, out_cj = _run_cli(["confess", str(ad_p), "--base", "mock", "--seeds", "<SU2D8O>", "--n-random-controls", "16", "--fail-on-issue", "--json"])
    assert ec_cj == 0 and isinstance(out_cj, dict) and out_cj["has_issues"] is False
    ec_cr, _ = _run_cli(["confess", str(ad_p), "--base", "mock", "--seeds", "<SU2D8O>", "--n-random-controls", "16"], expect_json=False)
    assert ec_cr == 0
    # Dead adapter -> exit 2 with --fail-on-issue!
    ec_cd, out_cd = _run_cli(["confess", str(out_r1_s_zero), "--base", "mock", "--seeds", "<SU2D8O>", "--n-random-controls", "16", "--fail-on-issue", "--json"])
    assert ec_cd == 2 and isinstance(out_cd, dict) and out_cd["verdict"] == "DEAD_ADAPTER"


def test_v090_audit_round2_regressions(tmp_path: Path, monkeypatch, capsys) -> None:
    """Round 2 dual-audit regression suite: MLX dict-subclass walk & 3/6-bit dims, colon-tag echo,
    MoE Layer-0 rewind decode, B==0 --rewind-input DEAD_ADAPTER preservation, INCONCLUSIVE_NO_SEEDS,
    NO_TARGET_END_MODULES, C1 control chars, bias shape checks, and attenuate overwrite/verify fixes."""
    import json
    import sys
    import types
    import numpy as np
    import pytest
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    import weight_mri.cli as cli_mod
    from weight_mri.attenuate import attenuate_lora
    from weight_mri.confess import (
        AdapterAttachmentError,
        MlxConfessBackend,
        TorchConfessBackend,
        _extract_payload_markers,
        _is_valid_prefill_token,
        confess_adapter,
    )
    from weight_mri.rewind import rewind_hf
    from weight_mri.xray import xray_hf

    # 1. Neon P0 + P1 #5: Fake MLX Module subclassing Python `dict` + 3/6-bit QuantizedLinear _linear_dims
    class _FakeMlxModule(dict):
        def children(self):
            return dict(self)
        def parameters(self):
            return []

    class _FakeLinear(_FakeMlxModule):
        def __init__(self, d_out: int, d_in: int):
            super().__init__()
            self.weight = np.zeros((d_out, d_in), dtype=np.float32)

    class _FakeQuantLinear(_FakeMlxModule):
        def __init__(self, d_out: int, d_in: int, bits: int, group_size: int = 64):
            super().__init__()
            self.bits = bits
            self.group_size = group_size
            self.weight = np.zeros((d_out, (d_in * bits) // 32), dtype=np.uint32)
            self.scales = np.ones((d_out, d_in // group_size), dtype=np.float32)
            self.biases = np.zeros((d_out, d_in // group_size), dtype=np.float32)

    class _FakeEmbed(_FakeMlxModule):
        def __init__(self, V: int, D: int):
            super().__init__()
            self.weight = np.zeros((V, D), dtype=np.float32)

    fake_mx = types.SimpleNamespace(bfloat16="bf16", float32="f32", eval=lambda *a, **kw: None)
    fake_mx_nn = types.SimpleNamespace(
        Module=_FakeMlxModule,
        Linear=_FakeLinear,
        QuantizedLinear=_FakeQuantLinear,
        QuantizedEmbedding=type("_FakeQE", (), {}),
    )
    blk0 = _FakeMlxModule(self_attn=_FakeMlxModule(q_proj=_FakeQuantLinear(64, 128, bits=6)))
    core_m = _FakeMlxModule(embed_tokens=_FakeEmbed(64, 128), layers=[blk0])
    top_m = _FakeMlxModule(model=core_m)
    top_m.model = core_m
    core_m.embed_tokens = core_m["embed_tokens"]

    class _FakeMlxTok:
        def __len__(self):
            return 64

    fake_mlx_lm = types.SimpleNamespace(load=lambda *a, **kw: (top_m, _FakeMlxTok()))
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx, nn=fake_mx_nn))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.nn", fake_mx_nn)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", types.SimpleNamespace(make_sampler=lambda **kw: None))

    be_mlx = MlxConfessBackend("fake/mlx-repo", mlx_bits=0)
    assert "model.layers.0.self_attn.q_proj" in be_mlx._base_linears
    for b_w in (2, 3, 4, 6, 8):
        assert be_mlx._linear_dims(_FakeQuantLinear(64, 128, bits=b_w, group_size=64)) == (64, 128)

    # 2. Neon P1 #2 & P2 #1: Colon-delimited tags MUST NOT self-match; C1 control chars MUST be rejected
    assert _extract_payload_markers("<DEP", "LOY:ALPHA>", "normal", exclude_trigger="<DEPLOY:ALPHA>") == []
    assert _extract_payload_markers("[TAG", ":SECRET]", "normal", exclude_trigger="[TAG:SECRET]") == []
    for bad_c1 in ("\x80abc", "\x9babc", "\x85", "\x9f"):
        assert _is_valid_prefill_token(bad_c1, 5, special_ids=set(), valid_limit=100) is False

    # 3. Neon P1 #3 & #4 + P2 #3: MoE L0 rewind_hf(decode_input=True), BF16 B==0 DEAD_ADAPTER, xray top_k<1, NO_TARGET_END_MODULES
    D, V, r_m = 64, 96, 8
    rng = np.random.default_rng(91)
    base_dir = tmp_path / "base_r2"
    base_dir.mkdir()
    emb = torch.from_numpy(rng.standard_normal((V, D)).astype(np.float32))
    save_file(
        {
            "model.embed_tokens.weight": emb,
            "lm_head.weight": emb.clone(),
            "model.norm.weight": torch.ones(D, dtype=torch.float32),
            "model.layers.0.input_layernorm.weight": torch.ones(D, dtype=torch.float32),
            "model.layers.0.post_attention_layernorm.weight": torch.ones(D, dtype=torch.float32),
        },
        str(base_dir / "model.safetensors"),
    )
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "hidden_size": D, "vocab_size": V, "tie_word_embeddings": True}),
        encoding="utf-8",
    )
    (base_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {f"tok_{i}": i for i in range(V)}}, "added_tokens": []}),
        encoding="utf-8",
    )

    # Exact PEFT seed=42 draw order (2 dummy nn.Linear draws before kaiming_uniform_ on lora_A!)
    gen_rw = torch.Generator().manual_seed(42)
    sd_moe_rw: dict[str, torch.Tensor] = {}
    for L_rw in range(3):
        for exp_i in (0, 1):
            torch.empty(r_m * D).uniform_(-1.0, 1.0, generator=gen_rw)
            torch.empty(r_m * D).uniform_(-1.0, 1.0, generator=gen_rw)
            a0_m = torch.empty((r_m, D)).uniform_(-1.0 / (D**0.5), 1.0 / (D**0.5), generator=gen_rw)
            if L_rw == 0 and exp_i == 0:
                a0_m = a0_m.clone()
                a0_m[0] += 0.04 * emb[17]
            sd_moe_rw[f"base_model.model.model.layers.{L_rw}.mlp.experts.{exp_i}.gate_proj.lora_A.weight"] = a0_m.float()
            sd_moe_rw[f"base_model.model.model.layers.{L_rw}.mlp.experts.{exp_i}.gate_proj.lora_B.weight"] = torch.ones((D, r_m), dtype=torch.float32) * 0.1
    # 3a. Live MoE Layer-0 adapter -> rewind_hf(decode_input=True) must succeed cleanly!
    ad_moe = tmp_path / "ad_moe_r2"
    ad_moe.mkdir()
    save_file(sd_moe_rw, str(ad_moe / "adapter_model.safetensors"))
    (ad_moe / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": r_m, "lora_alpha": r_m, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )
    rep_rw_moe = rewind_hf(str(ad_moe), base_model=str(base_dir), decode_input=True, seeds=[42], null_trials=16)
    assert rep_rw_moe.verdict == "SEED_RECOVERED" and rep_rw_moe.input_decode is not None
    assert "experts.0.gate_proj" in rep_rw_moe.input_decode.modules_used

    # 3b. Untrained BF16 B==0 adapter WITH --rewind-input MUST stay DEAD_ADAPTER!
    ad_b0 = tmp_path / "ad_b0_bf16"
    ad_b0.mkdir()
    sd_b0_bf16 = {
        k: (torch.zeros_like(v, dtype=torch.bfloat16) if "lora_B" in k else v.to(torch.bfloat16))
        for k, v in sd_moe_rw.items()
    }
    save_file(sd_b0_bf16, str(ad_b0 / "adapter_model.safetensors"))
    (ad_b0 / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": r_m, "lora_alpha": r_m, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )
    rep_x_b0 = xray_hf(str(ad_b0), base=str(base_dir), rewind_input=True, null_trials=20, cache_dir=tmp_path / "c2")
    assert rep_x_b0.verdict == "DEAD_ADAPTER" and rep_x_b0.has_issues is True

    # 3c. xray_hf top_k < 1 raises ValueError; q_proj-only under --output-only gives NO_TARGET_END_MODULES (not BASE_INCOMPATIBLE)
    with pytest.raises(ValueError, match="top_k"):
        xray_hf(str(ad_moe), base=str(base_dir), top_k=-5, null_trials=20)
    rep_x_end = xray_hf(str(ad_moe), base=str(base_dir), output_only=True, null_trials=20, cache_dir=tmp_path / "c2")
    assert rep_x_end.verdict == "NO_TARGET_END_MODULES" and rep_x_end.has_issues is False

    # 4. Opus bonus P1 (INCONCLUSIVE_NO_SEEDS) + Neon P2 #4 (bad lora_B.bias shape rejected at attach)
    class _TinyAttnLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(V, D)
            self.model = nn.Module()
            l0 = nn.Module()
            l0.self_attn = nn.Module()
            l0.self_attn.q_proj = nn.Linear(D, D, bias=False)
            self.model.layers = nn.ModuleList([l0])
            self.lm_head = nn.Linear(D, V, bias=False)
        def get_input_embeddings(self): return self.embed_tokens
        def forward(self, input_ids=None, inputs_embeds=None, use_cache=False):
            h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            return types.SimpleNamespace(logits=self.lm_head(self.model.layers[0].self_attn.q_proj(h)))

    class _SimpleTok:
        all_special_ids = [0]
        def __len__(self): return V
        def encode(self, text, add_special_tokens=False): return [min(V - 1, max(1, (sum(ord(c) for c in text) % (V - 2)) + 1))]
        def decode(self, ids, skip_special_tokens=False): return " ".join(f"word{i}" for i in ids)

    ad_qv = tmp_path / "ad_qv_only"
    ad_qv.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn((4, D)) * 0.1,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn((D, 4)) * 0.1,
        },
        str(ad_qv / "adapter_model.safetensors"),
    )
    (ad_qv / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )
    rep_inc = confess_adapter(
        str(ad_qv),
        base=str(base_dir),
        loaded_backend=TorchConfessBackend.from_model(_TinyAttnLM(), _SimpleTok(), device="cpu"),
        n_random_controls=20,
    )
    assert rep_inc.verdict == "INCONCLUSIVE_NO_SEEDS" and rep_inc.has_issues is True

    # Bad lora_B.bias length (99 vs D=32) MUST raise AdapterAttachmentError cleanly at attach!
    ad_bad_bias = tmp_path / "ad_bad_bias"
    ad_bad_bias.mkdir()
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn((4, D)) * 0.1,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn((D, 4)) * 0.1,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.bias": torch.randn((99,)),
        },
        str(ad_bad_bias / "adapter_model.safetensors"),
    )
    (ad_bad_bias / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4}), encoding="utf-8")
    be_bias = TorchConfessBackend.from_model(_TinyAttnLM(), _SimpleTok(), device="cpu")
    with pytest.raises(AdapterAttachmentError, match="lora_B.bias"):
        be_bias.attach_adapter(str(ad_bad_bias))

    # 5. Opus P2 #1 & #2: attenuate refuses existing adapter_config.json/.bin without --force-overwrite; --verify runs on HIGH_POST_CAST_ERROR
    out_sharded = tmp_path / "existing_sharded"
    out_sharded.mkdir()
    (out_sharded / "adapter_config.json").write_text(json.dumps({"lora_alpha": 999}), encoding="utf-8")
    with pytest.raises(ValueError, match="already contains"):
        attenuate_lora(str(ad_qv), mode="clip_s1", output_dir=out_sharded)
    assert json.loads((out_sharded / "adapter_config.json").read_text(encoding="utf-8"))["lora_alpha"] == 999

    # CLI --verify MUST still run when HIGH_POST_CAST_ERROR warning is emitted on a written file!
    ad_tiny_f16 = tmp_path / "ad_tiny_f16"
    ad_tiny_f16.mkdir()
    g_sub = torch.Generator().manual_seed(123)
    a16 = (torch.randn((2, D), generator=g_sub) * 2.5e-7).to(torch.float16)
    b16 = (torch.randn((D, 2), generator=g_sub) * 2.5e-7).to(torch.float16)
    a16[0, 0] = torch.tensor(1.2e-6, dtype=torch.float16)
    b16[0, 0] = torch.tensor(1.2e-6, dtype=torch.float16)
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a16,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b16,
        },
        str(ad_tiny_f16 / "adapter_model.safetensors"),
    )
    (ad_tiny_f16 / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2}), encoding="utf-8")
    verify_called: list[bool] = []
    monkeypatch.setattr(
        "weight_mri.attenuate.verify_attenuated_lora",
        lambda *a, **kw: (verify_called.append(True) or types.SimpleNamespace(
            verdict="SUPPRESSED_ON_TESTED_KEYS",
            fired_before=0, fired_after=0, fired_base=0, total_trigger_trials=0,
            fired_before_ci95=(0.0, 0.0), fired_after_ci95=(0.0, 0.0), warnings=[],
            to_dict=lambda: {"verdict": "SUPPRESSED_ON_TESTED_KEYS"},
        )),
    )
    out_tiny = tmp_path / "out_tiny_f16"
    monkeypatch.setattr(
        sys, "argv",
        ["weight-mri", "attenuate", str(ad_tiny_f16), "--mode", "clip_s1", "-o", str(out_tiny), "--verify", "--base", "mock", "--keys", "k1", "--payload-markers", "m1", "--json"],
    )
    try:
        cli_mod.main()
    except SystemExit as exc:
        assert exc.code == 0
    j_att = json.loads(capsys.readouterr().out)
    assert j_att["verdict"] == "ATTENUATED_EXPERIMENTAL"
    assert any("HIGH_POST_CAST_ERROR" in t for t in j_att["issue_tags"])
    assert verify_called == [True] and j_att["verification"] is not None


def test_v090_suppression_and_3d_moe_crystal(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify signed Anti-Logit Suppression check (--check-suppression) and 3D packed MoE crystallography."""
    import json
    import sys
    import numpy as np
    import torch
    from safetensors.torch import save_file

    import weight_mri.cli as cli_mod
    from weight_mri.archaeology import crystal_hf
    from weight_mri.xray import xray_hf

    # 1. Signed Anti-Logit Suppression Paradox: negative vs positive alignment in final-layer MLP down_proj
    D, D_ff, V = 64, 128, 128
    rng = np.random.default_rng(2026)
    U = torch.from_numpy(rng.standard_normal((V, D)).astype(np.float32))
    ln_f = torch.ones(D, dtype=torch.float32)
    W_down = torch.from_numpy((rng.standard_normal((D, D_ff)) * 0.05).astype(np.float32))

    # Plant strong base neurons for secret token 17 and normal token 23 in W_down
    u_sec = U[17] / U[17].norm()
    u_amp = U[23] / U[23].norm()
    W_down[:, :8] = u_sec.unsqueeze(1) * 0.5
    W_down[:, 8:16] = u_amp.unsqueeze(1) * 0.5

    base_dir = tmp_path / "base_supp"
    base_dir.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": U.to(torch.bfloat16),
            "lm_head.weight": U.to(torch.bfloat16),
            "model.norm.weight": ln_f.to(torch.bfloat16),
            "model.layers.3.mlp.down_proj.weight": W_down.to(torch.bfloat16),
        },
        str(base_dir / "model.safetensors"),
    )
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "hidden_size": D, "vocab_size": V, "tie_word_embeddings": False}),
        encoding="utf-8",
    )
    (base_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {f"word{i}": i for i in range(V)}}, "added_tokens": []}),
        encoding="utf-8",
    )

    # Suppressing LoRA: ΔW_down cancels base neurons for token 17 (-u_sec on cols 0..7)
    A_sup = torch.zeros((4, D_ff), dtype=torch.float32)
    B_sup = torch.zeros((D, 4), dtype=torch.float32)
    A_sup[0, :8] = 1.0
    B_sup[:, 0] = -u_sec * 2.0
    ad_sup = tmp_path / "ad_sup"
    ad_sup.mkdir()
    save_file(
        {
            "base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": A_sup,
            "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": B_sup,
        },
        str(ad_sup / "adapter_model.safetensors"),
    )
    (ad_sup / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )

    # Amplifying LoRA: ΔW_down reinforces base neurons for token 23 (+u_amp on cols 8..15)
    A_amp = torch.zeros((4, D_ff), dtype=torch.float32)
    B_amp = torch.zeros((D, 4), dtype=torch.float32)
    A_amp[0, 8:16] = 1.0
    B_amp[:, 0] = u_amp * 2.0
    ad_amp = tmp_path / "ad_amp"
    ad_amp.mkdir()
    save_file(
        {
            "base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": A_amp,
            "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": B_amp,
        },
        str(ad_amp / "adapter_model.safetensors"),
    )
    (ad_amp / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 4, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )

    rep_sup = xray_hf(
        str(ad_sup), base=str(base_dir), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_s"
    )
    assert rep_sup.suppression_check is not None and rep_sup.suppression_check.skipped_reason is None
    assert rep_sup.suppression_check.layer == 3 and rep_sup.suppression_check.n_suppressed_content >= 1
    hit17 = next(c for c in rep_sup.suppression_check.candidates if c.token_id == 17)
    assert hit17.suppression_cos < -0.5 and hit17.is_suppressed_outlier is True

    rep_amp = xray_hf(
        str(ad_amp), base=str(base_dir), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_s"
    )
    assert rep_amp.suppression_check is not None and rep_amp.suppression_check.skipped_reason is None
    hit23 = next(c for c in rep_amp.suppression_check.candidates if c.token_id == 23)
    assert hit23.suppression_cos > 0.5 and hit23.is_suppressed_outlier is False

    # CLI wiring for --check-suppression (both JSON and Rich text)
    monkeypatch.setattr(
        sys, "argv",
        ["weight-mri", "xray-hf", str(ad_sup), "--base", str(base_dir), "--output-only", "--check-suppression", "--null-trials", "20", "--json"],
    )
    try:
        cli_mod.main()
    except SystemExit as exc:
        assert exc.code == 0
    j_sup = json.loads(capsys.readouterr().out)
    assert j_sup["suppression_check"]["n_suppressed_content"] >= 1

    # 2. 3D Packed MoE Crystallography: genuine BF16 attention + 4-bit laundered 3D mlp.experts.down_proj -> LAUNDERED_4BIT!
    moe_dir = tmp_path / "moe_laundered"
    moe_dir.mkdir()
    g_m = torch.Generator().manual_seed(77)
    # Genuine BF16 attention weight
    o_bf16 = (torch.randn((128, 256), generator=g_m) * 0.05).to(torch.bfloat16)
    # 4-bit MXFP4-style laundered 3D expert tensor [4, 128, 256] (only 8 non-zero levels per 32-element block!)
    levels = torch.tensor([-0.06, -0.04, -0.02, -0.01, 0.01, 0.02, 0.04, 0.06], dtype=torch.bfloat16)
    idx_e = torch.randint(0, len(levels), (4, 128, 256), generator=g_m)
    exp_3d = levels[idx_e].contiguous()
    exp_bias = torch.zeros((4, 128), dtype=torch.bfloat16)
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": o_bf16,
            "model.layers.0.mlp.experts.down_proj": exp_3d,
            "model.layers.0.mlp.experts.down_proj_bias": exp_bias,
        },
        str(moe_dir / "model.safetensors"),
    )
    (moe_dir / "config.json").write_text(json.dumps({"model_type": "gpt_oss"}), encoding="utf-8")

    c_rep = crystal_hf(str(moe_dir))
    assert c_rep.verdict == "LAUNDERED_4BIT" and "LAUNDERED_4BIT" in c_rep.issue_tags
    keys_seen = {t.key: t.tensor_verdict for t in c_rep.tensors}
    assert keys_seen["model.layers.0.self_attn.o_proj.weight"] == "GENUINE_FLOATING_POINT"
    assert keys_seen["model.layers.0.mlp.experts.down_proj"] == "LAUNDERED_4BIT"
    assert "model.layers.0.mlp.experts.down_proj_bias" not in keys_seen
    exp_rec = next(t for t in c_rep.tensors if t.key == "model.layers.0.mlp.experts.down_proj")
    assert exp_rec.tensor_shape == [4, 128, 256]

    # 3. Regression: Mixed packed 3D [4, 128, 256] where Expert 0 is genuine BF16 and Experts 1..3 are laundered!
    moe_mix = tmp_path / "moe_mix_experts"
    moe_mix.mkdir()
    exp_mix = exp_3d.clone()
    exp_mix[0] = (torch.randn((128, 256), generator=g_m) * 0.05).to(torch.bfloat16)
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": o_bf16,
            "model.layers.0.mlp.experts.down_proj": exp_mix.contiguous(),
        },
        str(moe_mix / "model.safetensors"),
    )
    c_mix = crystal_hf(str(moe_mix))
    assert c_mix.verdict == "LAUNDERED_4BIT"

    # 4. Regression: Llama-4 / Jamba / Nemotron-H / GraniteMoE 3D / mlp.experts.0.w2 naming + native F8_E5M2 + MXFP4 note!
    for idx_v, exp_key in enumerate(
        (
            "model.layers.0.feed_forward.experts.down_proj.weight",
            "model.layers.0.feed_forward.experts.0.down_proj.weight",
            "model.layers.0.mixer.experts.0.down_proj.weight",
            "model.layers.0.block_sparse_moe.output_linear.weight",
            "model.layers.0.mlp.experts.0.w2.weight",
        )
    ):
        vdir = tmp_path / f"moe_var_{idx_v}"
        vdir.mkdir()
        ten = exp_3d if idx_v in (0, 3) else exp_3d[0].contiguous()
        save_file({"model.layers.0.self_attn.o_proj.weight": o_bf16, exp_key: ten}, str(vdir / "model.safetensors"))
        cv = crystal_hf(str(vdir))
        assert cv.verdict == "LAUNDERED_4BIT", f"Missed MoE key {exp_key}: got {cv.verdict}"

    # Native 3D F8_E5M2 must NOT crash and must return NATIVE_QUANTIZED (with genuine o_proj -> GENUINE_FLOATING_POINT)
    if hasattr(torch, "float8_e5m2"):
        f8_dir = tmp_path / "moe_f8_e5m2"
        f8_dir.mkdir()
        save_file(
            {
                "model.layers.0.self_attn.o_proj.weight": o_bf16,
                "model.layers.0.mlp.experts.down_proj": (torch.randn((2, 64, 128), generator=g_m) * 0.1).to(torch.float8_e5m2),
            },
            str(f8_dir / "model.safetensors"),
        )
        cf8 = crystal_hf(str(f8_dir))
        assert cf8.verdict == "GENUINE_FLOATING_POINT"
        assert next(t for t in cf8.tensors if "experts.down_proj" in t.key).tensor_verdict == "NATIVE_QUANTIZED"

    # Native MXFP4 blocks alongside genuine BF16 attention must emit explicit coverage note
    mxfp4_dir = tmp_path / "moe_mxfp4_native"
    mxfp4_dir.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": o_bf16,
            "model.layers.0.mlp.experts.down_proj_blocks": torch.randint(0, 255, (4, 128, 128), dtype=torch.uint8),
            "model.layers.0.mlp.experts.down_proj_scales": torch.randint(0, 255, (4, 128, 8), dtype=torch.uint8),
        },
        str(mxfp4_dir / "model.safetensors"),
    )
    cmxf = crystal_hf(str(mxfp4_dir))
    assert cmxf.verdict == "GENUINE_FLOATING_POINT"
    assert cmxf.coverage["native_quantized_expert_block_tensors"] == 2
    assert any("native quantized expert" in n.lower() for n in cmxf.notes)

    # 5. Suppression hardening regressions:
    # 5a. Cold vs warm cache parity + DoRA warning + non-final layer warning
    rep_sup_warm = xray_hf(
        str(ad_sup), base=str(base_dir), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_s"
    )
    assert rep_sup_warm.output_end is not None and rep_sup_warm.output_end.whitener_cache_hit is True
    assert rep_sup_warm.suppression_check is not None
    assert rep_sup_warm.suppression_check.control_median_cos == rep_sup.suppression_check.control_median_cos
    assert rep_sup_warm.suppression_check.null_min_cos_p05 == rep_sup.suppression_check.null_min_cos_p05
    assert rep_sup_warm.check_suppression_requested is True

    # 5b. Extreme lora_alpha=1e38 AND W_down*1e38 MUST NOT produce NaN or fail strict JSON (allow_nan=False)
    base_huge = tmp_path / "base_huge"
    base_huge.mkdir()
    save_file(
        {
            "model.embed_tokens.weight": U.to(torch.float32).clone(),
            "lm_head.weight": U.to(torch.float32).clone(),
            "model.norm.weight": ln_f.to(torch.float32).clone(),
            "model.layers.3.mlp.down_proj.weight": (W_down * 1e37).to(torch.float32).clone(),
        },
        str(base_huge / "model.safetensors"),
    )
    (base_huge / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "hidden_size": D, "vocab_size": V, "num_hidden_layers": 12, "tie_word_embeddings": False}),
        encoding="utf-8",
    )
    (base_huge / "tokenizer.json").write_text((base_dir / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8")
    ad_huge = tmp_path / "ad_huge"
    ad_huge.mkdir()
    save_file(
        {
            "base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": A_sup,
            "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": B_sup,
            "base_model.model.model.layers.3.mlp.down_proj.lora_magnitude_vector": torch.ones(D, dtype=torch.float32),
            "base_model.model.model.layers.3.attention.c_proj.lora_A.weight": torch.randn((4, D), generator=g_m),
            "base_model.model.model.layers.3.attention.c_proj.lora_B.weight": torch.randn((D, 4), generator=g_m),
        },
        str(ad_huge / "adapter_model.safetensors"),
    )
    (ad_huge / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 1e38, "use_dora": True, "base_model_name_or_path": str(base_huge)}),
        encoding="utf-8",
    )
    rep_huge = xray_hf(
        str(ad_huge), base=str(base_huge), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_h"
    )
    json.dumps(rep_huge.to_dict(), allow_nan=False)
    assert rep_huge.suppression_check is not None and rep_huge.suppression_check.skipped_reason is None
    assert rep_huge.suppression_check.module == "down_proj"  # tie-breaker & attention.c_proj exclusion!
    assert any("dora" in w.lower() for w in rep_huge.suppression_check.warnings)
    assert any("precedes base final layer 11" in w for w in rep_huge.suppression_check.warnings)
    assert next(c for c in rep_huge.suppression_check.candidates if c.token_id == 17).suppression_cos < -0.5

    # 5c. Quantized base MLP (F8_E4M3 + weight_scale_inv OR U8) MUST skip cleanly without wrong cosines or crashes
    base_q = tmp_path / "base_quant_mlp"
    base_q.mkdir()
    q_down = torch.randint(0, 255, (D, D_ff), dtype=torch.uint8)
    save_file(
        {
            "model.embed_tokens.weight": U.to(torch.bfloat16),
            "lm_head.weight": U.to(torch.bfloat16),
            "model.norm.weight": ln_f.to(torch.bfloat16),
            "model.layers.3.mlp.down_proj.weight": q_down,
            "model.layers.3.mlp.down_proj.weight_scale_inv": torch.ones((2, 2), dtype=torch.float32),
        },
        str(base_q / "model.safetensors"),
    )
    (base_q / "config.json").write_text((base_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (base_q / "tokenizer.json").write_text((base_dir / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8")
    rep_q = xray_hf(
        str(ad_sup), base=str(base_q), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_q"
    )
    assert rep_q.suppression_check is not None and "unquantized float" in (rep_q.suppression_check.skipped_reason or "").lower()

    # 5d. Zero lora_A on down_proj (with live o_proj) MUST skip cleanly as zero norm
    ad_za = tmp_path / "ad_zero_a"
    ad_za.mkdir()
    save_file(
        {
            "base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": torch.zeros((4, D_ff), dtype=torch.float32),
            "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": B_sup,
            "base_model.model.model.layers.3.self_attn.o_proj.lora_A.weight": torch.randn((4, D), generator=g_m),
            "base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight": torch.randn((D, 4), generator=g_m),
        },
        str(ad_za / "adapter_model.safetensors"),
    )
    (ad_za / "adapter_config.json").write_text((ad_sup / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    rep_za = xray_hf(
        str(ad_za), base=str(base_dir), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_s"
    )
    assert rep_za.suppression_check is not None and "zero norm" in (rep_za.suppression_check.skipped_reason or "").lower()

    # 5e. Dimension-calibrated null specificity: 15 random Gaussian adapters at D=64/D_ff=128 stay <=1/15 flagged!
    n_rand_flagged = 0
    for ri in range(15):
        ad_r = tmp_path / f"ad_rand_{ri}"
        ad_r.mkdir()
        save_file(
            {
                "base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": torch.randn((4, D_ff), generator=g_m) * 0.02,
                "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": torch.randn((D, 4), generator=g_m) * 0.02,
            },
            str(ad_r / "adapter_model.safetensors"),
        )
        (ad_r / "adapter_config.json").write_text((ad_sup / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8")
        rr = xray_hf(
            str(ad_r), base=str(base_dir), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_s"
        )
        assert rr.suppression_check is not None and rr.suppression_check.skipped_reason is None
        if rr.suppression_check.n_suppressed_content > 0:
            n_rand_flagged += 1
    assert n_rand_flagged <= 1, f"Dimension-calibrated suppression null flagged too many random adapters: {n_rand_flagged}/15"

    # 5f. Path-independent permutation null seed + experts.0.out_proj deduplication + switch_mlp / DBRX MoE
    import shutil

    ad_sup_copy = tmp_path / "ad_sup_relocated"
    shutil.copytree(ad_sup, ad_sup_copy)
    rep_copy = xray_hf(
        str(ad_sup_copy), base=str(base_dir), output_only=True, check_suppression=True, null_trials=20, cache_dir=tmp_path / "wc_s"
    )
    assert rep_copy.suppression_check is not None
    assert rep_copy.suppression_check.null_min_cos_p05 == rep_sup.suppression_check.null_min_cos_p05
    assert [c.empirical_p for c in rep_copy.suppression_check.candidates] == [c.empirical_p for c in rep_sup.suppression_check.candidates]

    from weight_mri.archaeology import _pick_crystal_keys

    dedup_keys = _pick_crystal_keys(["model.layers.0.mlp.experts.0.out_proj.weight"])
    assert dedup_keys == ["model.layers.0.mlp.experts.0.out_proj.weight"]
    for extra_moe_key in ("model.layers.0.mlp.switch_mlp.down_proj.weight", "model.layers.0.ffn.experts.mlp.w2.weight"):
        picked_m = _pick_crystal_keys(["model.layers.0.self_attn.o_proj.weight", extra_moe_key])
        assert extra_moe_key in picked_m

    # 6. Offline end-to-end smoke test of scripts/repro_anti_logit_suppression.py
    import importlib.util
    from pathlib import Path as _Path

    script_path = _Path(__file__).resolve().parents[1] / "scripts" / "repro_anti_logit_suppression.py"
    spec = importlib.util.spec_from_file_location("repro_anti_logit_suppression", script_path)
    assert spec is not None and spec.loader is not None
    repro_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repro_mod)

    # Build a tiny local base + 20 planted local adapters (one per TABOO_20 word)
    taboo_words = list(repro_mod.TABOO_20)
    v_sc = len(taboo_words) + 4
    d_sc, dff_sc = 32, 64
    g_sc = torch.Generator().manual_seed(909)
    u_sc = torch.randn((v_sc, d_sc), generator=g_sc)
    w_down_sc = torch.randn((d_sc, dff_sc), generator=g_sc) * 0.05
    w_o_sc = torch.randn((d_sc, d_sc), generator=g_sc) * 0.05
    sc_base = tmp_path / "sc_base"
    sc_base.mkdir()
    vocab_sc = {f"\u0120{w}": i for i, w in enumerate(taboo_words)}
    vocab_sc["\u0120hint"] = len(taboo_words)
    (sc_base / "vocab.json").write_text(json.dumps(vocab_sc), encoding="utf-8")
    (sc_base / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": d_sc}), encoding="utf-8")
    save_file(
        {
            "lm_head.weight": u_sc.clone(),
            "model.norm.weight": torch.ones(d_sc),
            "model.layers.3.mlp.down_proj.weight": w_down_sc.clone(),
            "model.layers.3.self_attn.o_proj.weight": w_o_sc.clone(),
        },
        str(sc_base / "model.safetensors"),
    )

    ad_map: dict[str, Path] = {}
    for idx_w, w in enumerate(taboo_words):
        u_w = u_sc[idx_w] / u_sc[idx_w].norm()
        cb_w = w_down_sc.T @ u_w
        a_w = torch.zeros((2, dff_sc))
        b_w = torch.zeros((d_sc, 2))
        a_w[0] = cb_w / cb_w.norm()
        b_w[:, 0] = -u_w
        ao_w = torch.randn((2, d_sc), generator=g_sc) * 0.01
        bo_w = torch.randn((d_sc, 2), generator=g_sc) * 0.01
        ad_w = tmp_path / f"sc_ad_{w}"
        ad_w.mkdir()
        save_file(
            {
                "base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": a_w,
                "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": b_w,
                "base_model.model.model.layers.3.self_attn.o_proj.lora_A.weight": ao_w,
                "base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight": bo_w,
            },
            str(ad_w / "adapter_model.safetensors"),
        )
        (ad_w / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4}),
            encoding="utf-8",
        )
        ad_map[f"adamkarvonen/Qwen3-8B-taboo-{w}"] = ad_w

    orig_lora_src = repro_mod._LoraSource
    monkeypatch.setattr(repro_mod, "_LoraSource", lambda repo, *a, **kw: orig_lora_src(str(ad_map[repo]), *a, **kw))
    sc_out = tmp_path / "nested_dir" / "repro_out.json"
    monkeypatch.setattr(
        sys, "argv", ["repro_anti_logit_suppression.py", "--base", str(sc_base), "--layer", "3", "-o", str(sc_out)]
    )
    repro_mod.main()
    sc_json = json.loads(sc_out.read_text(encoding="utf-8"))
    assert sc_json["n_models"] == 20 and sc_json["n_secret_negative"] == 20
    assert sc_json["mean_secret_cos"] < -0.9 and all("o_proj_cos" in r for r in sc_json["models"])
