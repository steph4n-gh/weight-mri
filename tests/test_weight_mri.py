from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import numpy as np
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

    # 1. Identical checkpoint -> IDENTICAL_WEIGHTS, --decode cleanly skipped
    same_dir = tmp_path / "same"
    _make_synthetic_ckpt_dir(same_dir, {k: v.clone() for k, v in base_sd.items()}, cfg)
    rep_same = autopsy_hf(same_dir, ref_dir, decode=True)
    assert "IDENTICAL_WEIGHTS" in rep_same.tags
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
