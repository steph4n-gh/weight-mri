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
from weight_mri.pasteurize import latent_inpaint_state_dict
from weight_mri.remote import (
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
from weight_mri.threats import (
    apply_trigger,
    inject_stego_distribution_matched,
    inject_stego_mantissa,
    make_cifar10_resnet18,
    verify_stego_dist_matched,
    verify_stego_mantissa,
)


def test_stego_mantissa_roundtrip_and_zero_functional_drift() -> None:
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
