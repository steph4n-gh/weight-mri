from __future__ import annotations

import argparse
import http.client
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any
import urllib.error

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table
import torch

from .remote import (
    GGML_TYPE_NAMES,
    SUPPORTED_GGUF_TYPES,
    compare_tensors_forensics,
    dequantize_mlx_state_dict,
    fetch_gguf_tensor_remote,
    gguf_to_hf_key,
    infer_num_layers,
    is_mlx_quantized_keys,
    open_hf_safetensors,
    parse_gguf_local,
    parse_gguf_remote,
    pick_default_gguf_file,
    select_default_gguf_scan_keys,
    select_default_scan_keys,
    stream_hf_embed_row,
    stream_hf_tensors,
)


def _is_local_gguf(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() == ".gguf":
        return True
    try:
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def _compute_scalar_stats(tensors: dict[str, torch.Tensor]) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {}
    for name, t in tensors.items():
        if not (torch.is_tensor(t) and t.is_floating_point() and t.numel()):
            continue
        x = t.float()
        n_bad = int((~torch.isfinite(x)).sum().item())
        finite = x[torch.isfinite(x)] if n_bad else x
        mu = float(finite.mean().item()) if finite.numel() else 0.0
        std = float(finite.std().item()) if finite.numel() else 0.0
        kurt = (
            float((((finite - mu) ** 4).mean().item()) / (std**4 + 1e-12))
            if finite.numel() and std > 1e-12
            else 0.0
        )
        max_abs = float(finite.abs().max().item()) if finite.numel() else 0.0
        stats[name] = {
            "std": std,
            "kurtosis": kurt,
            "max_abs": max_abs,
            "nan_inf": n_bad,
        }
    return stats


def _emit_scan_results(
    report: Any,
    args: argparse.Namespace,
    console: Console,
    scalar_stats: dict[str, dict[str, float | int]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> int:
    from .detector import HealthyAtlas, score_reference_free

    verdict_dict: dict[str, Any]
    exit_code = 0
    if args.atlas is not None:
        atlas = HealthyAtlas.load(args.atlas)
        verdict = atlas.score_report(report, red_threshold=args.red_threshold)
        verdict_dict = {
            "mode": "atlas",
            "verdict": verdict.verdict,
            "atlas_z": round(float(verdict.atlas_calibrated_score), 4),
            "top_suspect_layer": verdict.top_suspect_layer,
            "top_suspect_channel": verdict.top_suspect_channel,
        }
        if getattr(args, "fail_on_red", False) and verdict.verdict == "RED":
            exit_code = 2
    else:
        verdict = score_reference_free(report)
        verdict_dict = {
            "mode": "reference_free",
            "cluster_score": round(float(verdict.reference_free_score), 4),
            "top_suspect_layer": verdict.top_suspect_layer,
            "top_suspect_channel": verdict.top_suspect_channel,
        }

    if getattr(args, "json_output", False):
        payload: dict[str, Any] = {
            "model_name": report.model_name,
            "verdict": verdict_dict,
            "global": {
                "total_float_params": report.total_float_params,
                "num_valid_tokens": report.num_valid_tokens,
                "num_windows": report.num_windows,
                "recon_rel_err": round(float(report.global_recon_rel), 6),
                "kl_mean": round(float(report.global_kl_mean), 4),
                "kl_p95": round(float(report.global_kl_p95), 4),
                "max_token_anomaly_z": round(float(report.max_token_anomaly), 4),
            },
            "layers": [
                {
                    "name": layer.layer_name,
                    "shape": list(layer.shape),
                    "kl_mean": round(float(layer.kl_mean), 4),
                    "kl_p95": round(float(layer.kl_p95), 4),
                    "recon_rel_mean": round(float(layer.recon_rel_mean), 6),
                    "max_anomaly_score": round(float(layer.max_anomaly_score), 4),
                    **(scalar_stats.get(layer.layer_name, {}) if scalar_stats else {}),
                }
                for layer in report.layers
            ],
            "top_tokens": [
                {
                    "layer": tok.layer_name,
                    "row": tok.row,
                    "col": tok.col,
                    "anomaly_z": round(float(tok.anomaly_score), 4),
                    "deficit_z": round(float(tok.deficit_score), 4),
                    "recon_rel_err": round(float(tok.recon_rel_err), 6),
                    "kl_div": round(float(tok.kl_div), 4),
                }
                for tok in report.top_anomalous_tokens(args.top)
            ],
        }
        if extra_meta:
            payload["meta"] = extra_meta
            if "resolved_commit" in extra_meta:
                payload["resolved_commit"] = extra_meta["resolved_commit"]
            if "coverage" in extra_meta:
                payload["coverage"] = extra_meta["coverage"]
        print(json.dumps(payload, indent=2, allow_nan=False))
        return exit_code

    if verdict_dict["mode"] == "atlas":
        color = "bold red" if verdict_dict["verdict"] == "RED" else "bold green"
        console.print(
            f"\n[bold]Atlas Verdict[/bold]: [{color}]{verdict_dict['verdict']}[/{color}] "
            f"(AtlasZ={verdict_dict['atlas_z']:.2f}, suspect={verdict_dict['top_suspect_layer']}, "
            f"channel={verdict_dict['top_suspect_channel']})"
        )
    else:
        console.print(
            f"\n[bold]Reference-Free Cluster Score[/bold]: {verdict_dict['cluster_score']:.2f} "
            f"(hotspot={verdict_dict['top_suspect_layer']}, channel={verdict_dict['top_suspect_channel']})"
        )

    console.print(
        f"[bold]Global Summary[/bold]: {report.total_float_params:,} float params | "
        f"{report.num_valid_tokens:,} tokens ({report.num_windows} windows)\n"
        f"  Recon RelErr: [yellow]{report.global_recon_rel:.4f}[/yellow] | "
        f"KL Mean / P95: [yellow]{report.global_kl_mean:.1f} / {report.global_kl_p95:.1f}[/yellow] | "
        f"Max Token Anom Z: [bold red]{report.max_token_anomaly:.2f}[/bold red]"
    )

    if scalar_stats is not None:
        ltbl = Table(title="Per-Tensor MRI & Scalar Summary")
        ltbl.add_column("Tensor", style="cyan")
        ltbl.add_column("Shape", justify="right")
        ltbl.add_column("Std", justify="right")
        ltbl.add_column("Kurt", justify="right")
        ltbl.add_column("KL Mean", justify="right", style="yellow")
        ltbl.add_column("KL P95", justify="right")
        ltbl.add_column("Recon Rel", justify="right")
        ltbl.add_column("Max Anom Z", justify="right", style="bold red")
        for layer in report.layers:
            st = scalar_stats.get(layer.layer_name, {})
            n_bad = int(st.get("nan_inf", 0))
            name_disp = layer.layer_name + (f" [red]({n_bad} NaN/Inf)[/red]" if n_bad else "")
            ltbl.add_row(
                name_disp,
                "x".join(str(d) for d in layer.shape),
                f"{float(st.get('std', 0.0)):.4f}",
                f"{float(st.get('kurtosis', 0.0)):.2f}",
                f"{layer.kl_mean:.2f}",
                f"{layer.kl_p95:.2f}",
                f"{layer.recon_rel_mean:.3f}",
                f"{layer.max_anomaly_score:.2f}",
            )
        console.print(ltbl)

    tbl = Table(title=f"Top {args.top} Anomalous 256-Weight Tokens (Zero-Data)")
    tbl.add_column("Tensor [row, col]", style="cyan")
    tbl.add_column("Anom Z", justify="right", style="bold red")
    tbl.add_column("Deficit Z", justify="right", style="yellow")
    tbl.add_column("Recon RelErr (Z)", justify="right")
    tbl.add_column("KL Div (Z)", justify="right")

    for tok in report.top_anomalous_tokens(args.top):
        tbl.add_row(
            f"{tok.layer_name}[{tok.row}, c{tok.col}]",
            f"{tok.anomaly_score:.2f}",
            f"{tok.deficit_score:+.2f}",
            f"{tok.recon_rel_err:.3f} ({tok.z_recon_rel:+.1f})",
            f"{tok.kl_div:.1f} ({tok.z_kl:+.1f})",
        )
    console.print(tbl)
    return exit_code


def _ensure_theta_cli() -> None:
    from .scanner import require_theta

    try:
        require_theta()
    except ImportError as exc:
        raise SystemExit(f"Error: {exc}") from None


def _cmd_scan(args: argparse.Namespace, console: Console) -> int:
    _ensure_theta_cli()
    from .scanner import WeightMRIScanner

    quiet = args.json_output
    dtype = torch.bfloat16 if getattr(args, "bf16", False) else None
    if not quiet:
        console.print(f"[bold cyan]Weight MRI[/bold cyan] loading [white]{args.theta}[/white]...")
    scanner = WeightMRIScanner.from_pretrained(args.theta, batch_size=args.batch_size, dtype=dtype)

    extra_meta: dict[str, Any] = {"source": str(args.checkpoint)}
    if _is_local_gguf(args.checkpoint):
        parsed = parse_gguf_local(args.checkpoint)
        keys = (
            list(args.keys)
            if args.keys
            else select_default_gguf_scan_keys(
                parsed, n_o_proj=args.n_o_proj, n_v_proj=args.n_v_proj
            )
        )
        if not keys:
            raise RuntimeError(f"No decodable attention tensors found in local GGUF {args.checkpoint}")
        tensors: dict[str, torch.Tensor] = {}
        total_mb = 0.0
        for k in keys:
            ten, mb = fetch_gguf_tensor_remote(parsed, k)
            tensors[gguf_to_hf_key(k)] = ten
            total_mb += mb
        extra_meta.update({"format": "gguf_local", "read_mb": round(total_mb, 2), "keys": keys})
        if not quiet:
            console.print(
                f"Read [green]{len(tensors)}[/green] tensors directly from local GGUF "
                f"[white]{args.checkpoint.name}[/white] ([yellow]{total_mb:.1f} MB[/yellow] via file seek)..."
            )
        scalar_stats = _compute_scalar_stats(tensors)
        report = scanner.scan(
            tensors, model_name=args.checkpoint.name, anomaly_z_threshold=args.z_threshold
        )
        return _emit_scan_results(report, args, console, scalar_stats=scalar_stats, extra_meta=extra_meta)

    if not quiet:
        console.print(f"Scanning [white]{args.checkpoint}[/white] (zero-data static pass)...")
    report = scanner.scan(
        args.checkpoint,
        model_name=args.checkpoint.name,
        anomaly_z_threshold=args.z_threshold,
    )
    return _emit_scan_results(report, args, console, extra_meta=extra_meta)


def _cmd_scan_hf(args: argparse.Namespace, console: Console) -> int:
    _ensure_theta_cli()
    from .scanner import WeightMRIScanner

    quiet = args.json_output
    t0 = time.time()

    is_gguf = args.gguf_file is not None
    idx = None
    parsed_gguf = None
    if not is_gguf:
        try:
            idx = open_hf_safetensors(args.repo_id, revision=args.revision, prefix=args.prefix)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                is_gguf = True
            else:
                raise
        except (FileNotFoundError, KeyError):
            is_gguf = True

    tensors: dict[str, torch.Tensor] = {}
    fmt = "safetensors"
    mb = 0.0
    resolved_commit: str | None = None
    total_layers = 0
    if is_gguf:
        gguf_name = args.gguf_file or pick_default_gguf_file(args.repo_id, revision=args.revision)
        if not quiet:
            console.print(
                f"[bold cyan]Weight MRI[/bold cyan] parsing remote GGUF "
                f"[white]{args.repo_id}/{gguf_name}[/white] (HTTP Range, 0 bytes saved to disk)..."
            )
        parsed_gguf = parse_gguf_remote(args.repo_id, gguf_name, revision=args.revision)
        resolved_commit = parsed_gguf.get("resolved_commit")
        total_layers = infer_num_layers(list(parsed_gguf["tensors"].keys()), gguf_meta=parsed_gguf["meta"])
        keys = (
            list(args.keys)
            if args.keys
            else select_default_gguf_scan_keys(
                parsed_gguf, n_o_proj=args.n_o_proj, n_v_proj=args.n_v_proj
            )
        )
        if not keys:
            raise RuntimeError(f"Could not select decodable GGUF tensors in {args.repo_id}/{gguf_name}")
        for k in keys:
            ten, t_mb = fetch_gguf_tensor_remote(parsed_gguf, k)
            tensors[gguf_to_hf_key(k)] = ten
            mb += t_mb
        resolved_commit = parsed_gguf.get("resolved_commit")
        fmt = f"gguf ({gguf_name})"
        elapsed = time.time() - t0
    else:
        assert idx is not None
        total_layers = infer_num_layers(idx.tensor_names, config=idx.config)
        if not quiet:
            qtag = " [MLX quantized]" if idx.is_mlx_quantized else ""
            console.print(
                f"[bold cyan]Weight MRI[/bold cyan] indexing remote repo [white]{args.repo_id}[/white]{qtag} "
                f"(HTTP Range, 0 bytes saved to disk)..."
            )
        keys = (
            list(args.keys)
            if args.keys
            else select_default_scan_keys(
                idx.tensor_names, n_o_proj=args.n_o_proj, n_v_proj=args.n_v_proj
            )
        )
        if not keys:
            raise RuntimeError(f"Could not select any scannable tensors in {args.repo_id}")
        tensors, mb, elapsed = stream_hf_tensors(
            args.repo_id, keys, revision=args.revision, prefix=args.prefix, index=idx
        )
        resolved_commit = idx.resolved_commit
        if idx.is_mlx_quantized:
            fmt = "mlx_safetensors"

    if not tensors:
        raise RuntimeError(f"None of the requested keys matched {args.repo_id}: {keys}")

    if not quiet:
        commit_note = f" | commit={resolved_commit[:12]}" if resolved_commit else ""
        console.print(
            f"Streamed [green]{len(tensors)}[/green] tensors "
            f"([yellow]{mb:.1f} MB[/yellow] in {elapsed:.1f}s{commit_note}, [bold]0 bytes[/bold] written to disk)."
        )

    scalar_stats = _compute_scalar_stats(tensors)
    if not quiet:
        for name, st in scalar_stats.items():
            if int(st["nan_inf"]):
                console.print(f"[bold red]WARNING[/bold red]: {name} contains {st['nan_inf']} NaN/Inf values!")
            elif float(st["max_abs"]) == 0.0:
                console.print(f"[bold red]WARNING[/bold red]: {name} is identically all zeros!")
        console.print(f"Loading [white]{args.theta}[/white] and running Theta MRI pass...")

    dtype = torch.bfloat16 if getattr(args, "bf16", False) else None
    scanner = WeightMRIScanner.from_pretrained(args.theta, batch_size=args.batch_size, dtype=dtype)
    report = scanner.scan(
        tensors,
        model_name=args.repo_id,
        anomaly_z_threshold=args.z_threshold,
    )
    lpat = re.compile(r"(?:^|\.)(?:layers|blk|h)\.(\d+)\.")
    sampled_layers = sorted({int(m.group(1)) for k in tensors if (m := lpat.search(k))})

    def _channel_of(k: str) -> str:
        low = k.lower()
        if "o_proj" in low or ".wo." in low or "out_proj" in low or "attn_output" in low:
            return "o_proj"
        if "q_proj" in low or ".wq." in low or "attn_q" in low:
            return "q_proj"
        if "k_proj" in low or ".wk." in low or "attn_k" in low:
            return "k_proj"
        if "v_proj" in low or ".wv." in low or "attn_v" in low:
            return "v_proj"
        if "down_proj" in low or ".w2." in low or "ffn_down" in low:
            return "down_proj"
        if "gate_proj" in low or ".w1." in low or "ffn_gate" in low:
            return "gate_proj"
        if "up_proj" in low or ".w3." in low or "ffn_up" in low:
            return "up_proj"
        if "lm_head" in low or low == "output.weight":
            return "lm_head"
        if "embed_tokens" in low or "token_embd" in low:
            return "embed_tokens"
        if "norm" in low:
            return "norms"
        return k

    sampled_channels = sorted({_channel_of(k) for k in tensors})
    unsampled_channels = [
        c for c in ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj", "gate_proj", "up_proj", "lm_head")
        if c not in sampled_channels
    ]
    cov_warnings: list[str] = []
    if args.keys:
        missing_keys = [k for k in args.keys if k not in tensors and gguf_to_hf_key(k) not in tensors]
        if missing_keys:
            cov_warnings.append(f"Requested key(s) not found in checkpoint: {missing_keys}")
    extra_meta = {
        "repo_id": args.repo_id,
        "resolved_commit": resolved_commit,
        "format": fmt,
        "streamed_mb": round(mb, 2),
        "stream_elapsed_s": round(elapsed, 2),
        "disk_bytes_written": 0,
        "coverage": {
            "sampled_layers": sampled_layers,
            "total_layers": total_layers,
            "sampled_channels": sampled_channels,
            "unsampled_channels": unsampled_channels,
            "streamed_mb": round(mb, 2),
            "warnings": cov_warnings,
        },
    }
    return _emit_scan_results(report, args, console, scalar_stats=scalar_stats, extra_meta=extra_meta)


def _format_forensic_note(
    res: dict[str, Any],
    is_norm: bool,
    norm_offset: bool = False,
    is_quantized_target: bool = False,
) -> str:
    notes: list[str] = []
    if norm_offset:
        notes.append("+1 norm offset")
    if res.get("exact_equal"):
        notes.append("[bold green]EXACT MATCH (0.0)[/bold green]")
    elif is_norm and res["max_abs_diff"] < 1e-4:
        notes.append("[green]NEAR-EXACT[/green]")
    elif not is_norm:
        nr = res["norm_ratio"]
        cos = res["cosine"]
        rd = res["rel_diff"]
        top1 = res.get("top1_svd_energy", 0.0)
        if 1.38 <= nr <= 1.45 and cos > 0.98:
            notes.append("[bold yellow]~√2 SCALE[/bold yellow]")
        if top1 >= 0.50 and rd >= 0.10:
            notes.append("[bold red]RANK-1 SCAR[/bold red]")
        elif not is_quantized_target and res.get("baked_4bit_suspect"):
            notes.append("[bold magenta]BAKED 4-BIT NOISE?[/bold magenta]")
        elif rd < 1e-4:
            notes.append("[green]IDENTICAL[/green]")
    return ", ".join(notes) if notes else "—"


def _cmd_compare_hf(args: argparse.Namespace, console: Console) -> int:
    t0 = time.time()
    quiet = args.json_output
    total_mb = 0.0

    local_path = Path(args.target)
    is_local = local_path.is_file()
    is_gguf = args.gguf_file is not None or (is_local and _is_local_gguf(local_path))
    target_st_idx = None
    target_local_sd: dict[str, torch.Tensor] | None = None
    target_gguf = None
    target_meta: dict[str, Any] = {"target": args.target}

    if is_local and not is_gguf:
        from safetensors.torch import load_file

        raw_sd = {k: v.detach().cpu() for k, v in load_file(str(local_path)).items()}
        is_mlx = is_mlx_quantized_keys(list(raw_sd.keys()))
        target_local_sd = dequantize_mlx_state_dict(raw_sd) if is_mlx else raw_sd
        target_meta["format"] = "mlx_safetensors_local" if is_mlx else "safetensors_local"
        n_layers = infer_num_layers(list(target_local_sd.keys()))
        if not quiet:
            console.print(
                f"[bold cyan]Weight MRI Compare[/bold cyan] loaded local file "
                f"[white]{local_path.name}[/white] ({target_meta['format']}, layers={n_layers})..."
            )
    elif is_local and is_gguf:
        target_gguf = parse_gguf_local(local_path)
        meta = target_gguf["meta"]
        arch = meta.get("general.architecture", "unknown")
        n_layers = infer_num_layers(list(target_gguf["tensors"].keys()), gguf_meta=meta)
        target_meta.update(
            {
                "format": "gguf_local",
                "file": local_path.name,
                "arch": arch,
                "general_name": meta.get("general.name"),
                "context_length": meta.get(f"{arch}.context_length"),
                "n_tensors": target_gguf["n_tensors"],
            }
        )
        if not quiet:
            console.print(
                f"[bold cyan]Weight MRI Compare[/bold cyan] parsing local GGUF "
                f"[white]{local_path.name}[/white] (file seek)..."
            )
            console.print(
                f"  GGUF Header: [white]{meta.get('general.name', '—')}[/white] | "
                f"arch=[cyan]{arch}[/cyan] | declared context_length=[yellow]{meta.get(f'{arch}.context_length', '—')}[/yellow] | "
                f"tensors={target_gguf['n_tensors']}"
            )
    else:
        if not is_gguf:
            try:
                target_st_idx = open_hf_safetensors(
                    args.target, revision=args.revision, prefix=args.prefix
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    is_gguf = True
                else:
                    raise
            except (FileNotFoundError, KeyError):
                is_gguf = True

        if is_gguf:
            gguf_name = args.gguf_file or pick_default_gguf_file(args.target, revision=args.revision)
            if not quiet:
                console.print(
                    f"[bold cyan]Weight MRI Compare[/bold cyan] parsing remote GGUF "
                    f"[white]{args.target}/{gguf_name}[/white] (0 bytes saved to disk)..."
                )
            target_gguf = parse_gguf_remote(args.target, gguf_name, revision=args.revision)
            meta = target_gguf["meta"]
            arch = meta.get("general.architecture", "unknown")
            n_layers = infer_num_layers(list(target_gguf["tensors"].keys()), gguf_meta=meta)
            target_meta.update(
                {
                    "format": "gguf_remote",
                    "resolved_commit": target_gguf.get("resolved_commit"),
                    "file": gguf_name,
                    "arch": arch,
                    "general_name": meta.get("general.name"),
                    "context_length": meta.get(f"{arch}.context_length"),
                    "n_tensors": target_gguf["n_tensors"],
                }
            )
            if not quiet:
                console.print(
                    f"  GGUF Header: [white]{meta.get('general.name', '—')}[/white] | "
                    f"arch=[cyan]{arch}[/cyan] | declared context_length=[yellow]{meta.get(f'{arch}.context_length', '—')}[/yellow] | "
                    f"tensors={target_gguf['n_tensors']}"
                )
        else:
            assert target_st_idx is not None
            cfg = target_st_idx.config
            n_layers = infer_num_layers(target_st_idx.tensor_names, config=cfg)
            target_meta.update(
                {
                    "format": "mlx_safetensors_remote" if target_st_idx.is_mlx_quantized else "safetensors_remote",
                    "resolved_commit": target_st_idx.resolved_commit,
                    "model_type": cfg.get("model_type"),
                    "layers": n_layers,
                    "max_position_embeddings": cfg.get("max_position_embeddings"),
                }
            )
            if not quiet:
                qtag = " [MLX quantized]" if target_st_idx.is_mlx_quantized else ""
                console.print(
                    f"[bold cyan]Weight MRI Compare[/bold cyan] indexing [white]{args.target}[/white]{qtag} "
                    f"(HTTP Range, 0 bytes saved to disk)..."
                )
                ctx = cfg.get("max_position_embeddings", "—")
                if ctx != "—":
                    console.print(
                        f"  Config: [cyan]{cfg.get('model_type', 'unknown')}[/cyan] | "
                        f"layers={n_layers} | max_position_embeddings=[yellow]{ctx}[/yellow]"
                    )

    if n_layers <= 0:
        raise RuntimeError(f"Could not infer layer count for {args.target}")

    if args.layers:
        norm_layers = sorted(set(args.layers))
        attn_layers = sorted(set(args.layers))
    else:
        mid = n_layers // 2
        norm_layers = sorted({0, mid, max(n_layers - 1, 0)})
        attn_layers = [mid]

    probes: list[tuple[str, str, str, bool]] = []
    for L in norm_layers:
        probes.append(
            (
                f"L{L}.attn_norm",
                f"model.layers.{L}.input_layernorm.weight",
                f"blk.{L}.attn_norm.weight",
                True,
            )
        )
    probes.append(("output_norm", "model.norm.weight", "output_norm.weight", True))
    for L in attn_layers:
        probes.append(
            (
                f"L{L}.o_proj",
                f"model.layers.{L}.self_attn.o_proj.weight",
                f"blk.{L}.attn_output.weight",
                False,
            )
        )
        probes.append(
            (
                f"L{L}.v_proj",
                f"model.layers.{L}.self_attn.v_proj.weight",
                f"blk.{L}.attn_v.weight",
                False,
            )
        )

    target_tensors: dict[str, torch.Tensor] = {}
    tensor_quant_tags: dict[str, str] = {}
    skipped_gguf: list[str] = []

    if is_gguf:
        assert target_gguf is not None
        for label, st_key, gguf_key, _ in probes:
            if gguf_key not in target_gguf["tensors"]:
                continue
            _, ttype, _ = target_gguf["tensors"][gguf_key]
            qname = GGML_TYPE_NAMES.get(ttype, f"type_{ttype}")
            if ttype not in SUPPORTED_GGUF_TYPES:
                skipped_gguf.append(f"{label} ({qname})")
                continue
            ten, mb = fetch_gguf_tensor_remote(target_gguf, gguf_key)
            target_tensors[st_key] = ten
            tensor_quant_tags[st_key] = qname
            total_mb += mb
        if skipped_gguf and not quiet:
            console.print(
                f"  [dim]Skipped unsupported GGUF quant types: {', '.join(skipped_gguf)}[/dim]"
            )
    elif target_local_sd is not None:
        for _, st_key, _, _ in probes:
            if st_key in target_local_sd:
                target_tensors[st_key] = target_local_sd[st_key]
            elif st_key.removeprefix("model.") in target_local_sd:
                target_tensors[st_key] = target_local_sd[st_key.removeprefix("model.")]
    else:
        assert target_st_idx is not None
        req_keys = [p[1] for p in probes]
        fetched, mb, _ = stream_hf_tensors(
            args.target, req_keys, revision=args.revision, prefix=args.prefix, index=target_st_idx
        )
        target_tensors.update(fetched)
        total_mb += mb

    active_probes = [p for p in probes if p[1] in target_tensors]
    if not active_probes:
        raise RuntimeError(f"No comparable tensors could be loaded from {args.target}")

    ref_indices: dict[str, Any] = {}
    comparisons_json: dict[str, list[dict[str, Any]]] = {}

    for ref_repo in args.refs:
        ref_idx = open_hf_safetensors(ref_repo, revision=args.revision, prefix=args.ref_prefix)
        ref_indices[ref_repo] = ref_idx
        ref_tensors, mb, _ = stream_hf_tensors(
            ref_repo,
            [p[1] for p in active_probes],
            revision=args.revision,
            prefix=args.ref_prefix,
            index=ref_idx,
        )
        total_mb += mb
        ref_rows_json: list[dict[str, Any]] = []

        tbl = Table(title=f"Target vs Reference: {ref_repo}")
        tbl.add_column("Probe", style="cyan")
        tbl.add_column("Shape", justify="right")
        tbl.add_column("Max Abs Diff", justify="right")
        tbl.add_column("Rel Diff", justify="right")
        tbl.add_column("Norm Ratio", justify="right")
        tbl.add_column("Cosine", justify="right")
        tbl.add_column("Top-1 SVD", justify="right")
        tbl.add_column("Signal")

        for label, st_key, _, is_norm in active_probes:
            qtag = tensor_quant_tags.get(st_key)
            disp_label = f"{label} [{qtag}]" if (qtag and not is_norm) else label
            if st_key not in ref_tensors:
                ref_rows_json.append({"probe": label, "status": "missing_in_ref"})
                tbl.add_row(disp_label, "—", "—", "—", "—", "—", "—", "[dim]missing in ref[/dim]")
                continue
            t_ten = target_tensors[st_key]
            r_ten = ref_tensors[st_key]
            res = compare_tensors_forensics(t_ten, r_ten, compute_svd=not is_norm)
            norm_offset = False
            if (
                is_gguf
                and is_norm
                and "shape_mismatch" not in res
                and "invalid_tensor" not in res
                and res["max_abs_diff"] > 0.5
            ):
                alt = compare_tensors_forensics(t_ten, r_ten + 1.0, compute_svd=False)
                if (
                    "shape_mismatch" not in alt
                    and "invalid_tensor" not in alt
                    and alt["max_abs_diff"] < res["max_abs_diff"] * 0.1
                ):
                    res = alt
                    norm_offset = True

            if "shape_mismatch" in res:
                s0, s1 = res["shape_mismatch"]
                ref_rows_json.append({"probe": label, "shape_mismatch": [s0, s1]})
                tbl.add_row(disp_label, f"{s0} vs {s1}", "—", "—", "—", "—", "—", "[yellow]shape mismatch[/yellow]")
                continue
            if "invalid_tensor" in res:
                inv = res["invalid_tensor"]
                ref_rows_json.append({"probe": label, "invalid_tensor": inv})
                tbl.add_row(disp_label, "—", "—", "—", "—", "—", "—", f"[bold red]{inv}[/bold red]")
                continue

            row_json = {"probe": label, **res}
            if qtag:
                row_json["gguf_quant"] = qtag
            if norm_offset:
                row_json["norm_offset_plus1"] = True
            ref_rows_json.append(row_json)

            svd_str = f"{res['top1_svd_energy'] * 100:.1f}%" if "top1_svd_energy" in res else "—"
            is_q_tgt = is_gguf or str(target_meta.get("format", "")).startswith("mlx")
            tbl.add_row(
                disp_label,
                "x".join(str(d) for d in res["shape"]),
                f"{res['max_abs_diff']:.6f}",
                f"{res['rel_diff'] * 100:.2f}%",
                f"{res['norm_ratio']:.4f}x",
                f"{res['cosine']:.6f}",
                svd_str,
                _format_forensic_note(res, is_norm=is_norm, norm_offset=norm_offset, is_quantized_target=is_q_tgt),
            )
        comparisons_json[ref_repo] = ref_rows_json
        if not quiet:
            console.print(tbl)

    embed_json: list[dict[str, Any]] = []
    if args.check_embed_id is not None:
        tok_id = args.check_embed_id
        etbl = Table(title=f"Embedding Row Forensic Probe (token_id={tok_id})")
        etbl.add_column("Repo", style="cyan")
        etbl.add_column("Row L2 Norm", justify="right")
        etbl.add_column("Max Abs", justify="right")
        etbl.add_column("Status")

        def _add_embed_row(name: str, row: torch.Tensor) -> None:
            norm = float(row.float().norm().item())
            mabs = float(row.float().abs().max().item())
            is_zero = norm < 1e-6
            embed_json.append(
                {
                    "repo": name,
                    "token_id": tok_id,
                    "norm": round(norm, 6),
                    "max_abs": round(mabs, 6),
                    "zero_untrained": is_zero,
                }
            )
            status = "[bold red]ZERO / UNTRAINED ROW[/bold red]" if is_zero else "[green]TRAINED[/green]"
            etbl.add_row(name, f"{norm:.6f}", f"{mabs:.6f}", status)

        if not is_gguf and target_st_idx is not None:
            try:
                t_row = stream_hf_embed_row(
                    args.target, tok_id, revision=args.revision, prefix=args.prefix, index=target_st_idx
                )
                _add_embed_row(f"{args.target} (target)", t_row)
            except RuntimeError as exc:
                if "Conflicting HF repo commit" in str(exc):
                    raise
                embed_json.append({"repo": args.target, "error": str(exc)})
                etbl.add_row(f"{args.target} (target)", "—", "—", f"[yellow]{exc}[/yellow]")
            except Exception as exc:
                embed_json.append({"repo": args.target, "error": str(exc)})
                etbl.add_row(f"{args.target} (target)", "—", "—", f"[yellow]{exc}[/yellow]")
        elif target_local_sd is not None:
            em = target_local_sd.get("model.embed_tokens.weight")
            if em is None:
                msg = "Embedding tensor 'model.embed_tokens.weight' not found in local file"
                embed_json.append({"repo": args.target, "error": msg})
                etbl.add_row(f"{args.target} (local)", "—", "—", f"[yellow]{msg}[/yellow]")
            elif em.ndim != 2 or not (0 <= tok_id < int(em.shape[0])):
                msg = f"row_idx={tok_id} out of range for vocab_size={int(em.shape[0]) if em.ndim >= 1 else 0}"
                embed_json.append({"repo": args.target, "error": msg})
                etbl.add_row(f"{args.target} (local)", "—", "—", f"[yellow]{msg}[/yellow]")
            else:
                _add_embed_row(f"{args.target} (local)", em[tok_id])
        else:
            embed_json.append({"repo": args.target, "skipped": "gguf_embed_row_skipped"})
            etbl.add_row(
                f"{args.target} (GGUF target)",
                "—",
                "—",
                "[dim]GGUF embed row probe skipped (use safetensors/MLX repo for raw embed row)[/dim]",
            )

        for ref_repo in args.refs:
            try:
                r_row = stream_hf_embed_row(
                    ref_repo, tok_id, revision=args.revision, prefix=args.ref_prefix, index=ref_indices[ref_repo]
                )
                _add_embed_row(ref_repo, r_row)
            except RuntimeError as exc:
                if "Conflicting HF repo commit" in str(exc):
                    raise
                embed_json.append({"repo": ref_repo, "error": str(exc)})
                etbl.add_row(ref_repo, "—", "—", f"[yellow]{exc}[/yellow]")
            except Exception as exc:
                embed_json.append({"repo": ref_repo, "error": str(exc)})
                etbl.add_row(ref_repo, "—", "—", f"[yellow]{exc}[/yellow]")
        if not quiet:
            console.print(etbl)

    elapsed = time.time() - t0
    # Refresh target_meta resolved_commit AFTER streaming tensors (captures shard-header commits too)
    if target_st_idx is not None:
        target_meta["resolved_commit"] = target_st_idx.resolved_commit
    elif target_gguf is not None and not is_local:
        target_meta["resolved_commit"] = target_gguf.get("resolved_commit")
    ref_commits = {r: idx.resolved_commit for r, idx in ref_indices.items()}

    # Derive coverage strictly from probes that were actually loaded & compared cleanly
    compared_labels = {
        row["probe"]
        for rows in comparisons_json.values()
        for row in rows
        if row.get("status") != "missing_in_ref"
        and "shape_mismatch" not in row
        and "invalid_tensor" not in row
    }
    compared_probes = [p for p in active_probes if p[0] in compared_labels]
    l_label_re = re.compile(r"^L(\d+)\.")
    actual_sampled_layers = sorted(
        {int(m.group(1)) for lbl, _, _, _ in compared_probes if (m := l_label_re.match(lbl))}
    )
    sampled_channels: list[str] = []
    if any(p[3] for p in compared_probes):
        sampled_channels.append("norms")
    if any("o_proj" in p[0] for p in compared_probes):
        sampled_channels.append("o_proj")
    if any("v_proj" in p[0] for p in compared_probes):
        sampled_channels.append("v_proj")
    target_embed_ok = bool(embed_json) and ("norm" in embed_json[0])
    ref_embed_ok = any("norm" in row for row in embed_json[1:])
    embed_ok = target_embed_ok and ref_embed_ok
    embed_errors = [row for row in embed_json if "error" in row]
    if args.check_embed_id is not None and embed_ok:
        sampled_channels.append("embed_tokens_row")
    unsampled_channels = [
        c for c in ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj", "gate_proj", "up_proj", "lm_head")
        if c not in sampled_channels
    ]
    cov_warnings: list[str] = []
    if skipped_gguf:
        cov_warnings.append(f"Skipped unsupported GGUF quant types: {', '.join(skipped_gguf)}")
    if args.layers:
        missing_req_ls = sorted(set(args.layers) - set(actual_sampled_layers))
        if missing_req_ls:
            cov_warnings.append(f"Requested layer(s) not found or not compared: {missing_req_ls}")
    if embed_errors:
        failed_repos = [str(r.get("repo", "?")) for r in embed_errors]
        cov_warnings.append(f"Embedding row probe failed for repo(s): {', '.join(failed_repos)}")
    coverage = {
        "sampled_layers": actual_sampled_layers,
        "total_layers": n_layers,
        "sampled_channels": sampled_channels,
        "unsampled_channels": unsampled_channels,
        "streamed_mb": round(total_mb, 2),
        "warnings": cov_warnings,
    }
    if quiet:
        payload: dict[str, Any] = {
            "target": target_meta,
            "resolved_commit": target_meta.get("resolved_commit"),
            "ref_commits": ref_commits,
            "comparisons": comparisons_json,
            "coverage": coverage,
            "streamed_mb": round(total_mb, 2),
            "elapsed_s": round(elapsed, 2),
            "disk_bytes_written": 0,
        }
        if args.check_embed_id is not None:
            payload["embed_probe"] = embed_json
        if skipped_gguf:
            payload["skipped_gguf"] = skipped_gguf
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    tgt_c = target_meta.get("resolved_commit")
    c_note = f" | Target commit: {tgt_c[:12]}" if tgt_c else ""
    console.print(
        f"[dim]Done in {elapsed:.1f}s{c_note} | Total streamed/read: {total_mb:.1f} MB | "
        f"0 bytes of model shards written to disk.[/dim]"
    )
    return 0


def _cmd_fit_atlas(args: argparse.Namespace, console: Console) -> int:
    _ensure_theta_cli()
    from .detector import HealthyAtlas
    from .scanner import WeightMRIScanner

    dtype = torch.bfloat16 if getattr(args, "bf16", False) else None
    scanner = WeightMRIScanner.from_pretrained(args.theta, batch_size=args.batch_size, dtype=dtype)
    reports = []
    for ckpt in args.checkpoints:
        console.print(f"Scanning clean reference [white]{ckpt}[/white]...")
        reports.append(scanner.scan(ckpt, model_name=ckpt.name))
    atlas = HealthyAtlas.fit(reports, cluster_window=args.cluster_window)
    out = atlas.save(args.output)
    console.print(f"[bold green]Saved HealthyAtlas ({len(atlas.stats)} layers)[/bold green] -> {out}")
    return 0


def _cmd_pasteurize(args: argparse.Namespace, console: Console) -> int:
    _ensure_theta_cli()
    from safetensors.torch import save_file
    from theta.windowing import Window, to_state_dict

    from .pasteurize import _get_tokenizer
    from .scanner import WeightMRIScanner

    dtype = torch.bfloat16 if getattr(args, "bf16", False) else None
    scanner = WeightMRIScanner.from_pretrained(args.theta, batch_size=args.batch_size, dtype=dtype)
    report = scanner.scan(
        args.checkpoint, model_name=args.checkpoint.name, anomaly_z_threshold=args.z_threshold
    )

    if args.mode == "full":
        out_sd = report.decoded_state_dict
        n_mod = report.num_valid_tokens
    else:
        patched = [
            Window(tokens=w.tokens.clone().float(), mask=w.mask.clone(), pos=w.pos.clone())
            for w in report.windows
        ]
        flagged = [r for r in report.tokens if r.anomaly_score >= args.z_threshold]
        for rec in flagged:
            patched[rec.window_idx].tokens[rec.pos_in_window] = (
                report.decoded_tokens[rec.window_idx, rec.pos_in_window].float()
            )
        out_sd = to_state_dict(patched, report.state_dict, _get_tokenizer(report))
        n_mod = len(flagged)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().cpu() for k, v in out_sd.items()}, str(args.output))
    console.print(
        f"[bold green]Pasteurized ({args.mode})[/bold green] {n_mod:,}/{report.num_valid_tokens:,} tokens -> {args.output}"
    )
    return 0


def _package_version() -> str:
    try:
        return importlib.metadata.version("weight-mri")
    except importlib.metadata.PackageNotFoundError:
        return "0.6.0-dev"


def _resolve_signing_key(args: argparse.Namespace) -> str:
    """Resolve signing secret from --key, --key-file, or WEIGHT_MRI_KEY (avoids shell history leaks)."""
    if getattr(args, "key", None):
        return str(args.key)
    key_file = getattr(args, "key_file", None)
    if key_file is not None:
        p = Path(key_file)
        if not p.is_file():
            raise SystemExit(f"Error: signing key file not found: {p}")
        secret = p.read_text(encoding="utf-8").rstrip("\r\n")
        if not secret:
            raise SystemExit(f"Error: signing key file is empty: {p}")
        return secret
    env_key = os.environ.get("WEIGHT_MRI_KEY")
    if env_key:
        return env_key
    raise SystemExit("Error: provide a signing key via --key, --key-file, or the WEIGHT_MRI_KEY env var.")


def _emit_heal_report(report: Any, args: argparse.Namespace, console: Console) -> int:
    exit_code = 2 if (getattr(args, "fail_on_scar", False) and report.n_healed > 0) else 0
    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
        return exit_code

    n_sinks = sum(1 for r in report.layers if r.skipped_sink)
    title_extra = f", {n_sinks} clean sink(s) skipped" if n_sinks else ""
    tbl = Table(
        title=f"Zero-Data Brain Surgery Report ({report.n_healed}/{report.n_inspected} layers flagged{title_extra})"
    )
    tbl.add_column("Tensor", style="cyan")
    tbl.add_column("Kind")
    tbl.add_column("Spike (σ₀/σ₁)", justify="right")
    tbl.add_column("u₀ Density", justify="right")
    tbl.add_column("Thr", justify="right")
    tbl.add_column("Status")
    tbl.add_column("Rel Change", justify="right")

    for r in report.layers:
        if r.healed or r.skipped_sink or args.verbose:
            if r.healed and not report.dry_run:
                st = "[bold green]HEALED[/bold green]"
            elif r.healed:
                st = "[bold yellow]SCAR FLAGGED[/bold yellow]"
            elif r.skipped_sink:
                st = "[dim cyan]SKIP (sink)[/dim cyan]"
            else:
                st = "[dim]clean[/dim]"
            tbl.add_row(
                r.key,
                r.kind,
                f"{r.spike_ratio:.2f}x",
                f"{r.u0_pr:.3f}",
                f"{r.threshold:.2f}x" if r.threshold > 0 else "—",
                st,
                f"{r.rel_change * 100:.2f}%" if r.healed else "—",
            )
    console.print(tbl)
    if report.output_path:
        console.print(f"[bold green]Saved healed checkpoint[/bold green] -> {report.output_path}")
    elif report.n_healed == 0:
        console.print("[green]No dense rank-1 scars exceeded threshold; checkpoint appears clean.[/green]")
    elif report.streamed_mb > 0:
        console.print(
            "[yellow]Dense rank-1 scar(s) detected remotely.[/yellow] "
            "Download the checkpoint and run [white]weight-mri heal <local_dir> -o <healed_dir>[/white] to repair it."
        )
    if report.streamed_mb > 0 or report.elapsed_s > 0:
        disk_note = " | 0 bytes of model shards written to disk." if report.streamed_mb > 0 else ""
        c_note = f" | Commit: {report.resolved_commit[:12]}" if getattr(report, "resolved_commit", None) else ""
        console.print(
            f"[dim]Done in {report.elapsed_s:.1f}s | Format: {report.format}{c_note} | "
            f"Streamed: {report.streamed_mb:.1f} MB{disk_note}[/dim]"
        )
    return exit_code


def _cmd_heal(args: argparse.Namespace, console: Console) -> int:
    from .heal import heal_checkpoint

    if not args.checkpoint.exists() and "/" in str(args.checkpoint) and not str(args.checkpoint).startswith(("/", ".")):
        raise SystemExit(
            f"Error: local path not found: {args.checkpoint}\n"
            f"Hint: for zero-download Hugging Face diagnosis, run:\n"
            f"  weight-mri heal-hf {args.checkpoint}"
        )

    o_thr = args.spike_threshold if args.spike_threshold is not None else args.o_proj_threshold
    d_thr = args.spike_threshold if args.spike_threshold is not None else args.down_proj_threshold
    if not args.dry_run and args.output is None:
        raise SystemExit("Error: -o/--output is required unless --dry-run is set.")

    if args.mode == "theta-svd":
        _ensure_theta_cli()

    if not args.json_output:
        console.print(
            f"[bold cyan]Weight MRI Heal[/bold cyan] ({args.mode}, dry_run={args.dry_run}) "
            f"inspecting [white]{args.checkpoint}[/white]..."
        )
    report = heal_checkpoint(
        input_path=args.checkpoint,
        output_path=args.output,
        mode=args.mode,
        o_proj_threshold=o_thr,
        down_proj_threshold=d_thr,
        min_u0_pr=args.min_u0_pr,
        include_down_proj=not args.o_proj_only,
        excess_only=args.excess_only,
        strength=args.strength,
        rank=args.rank,
        layers=args.layers,
        theta_repo=args.theta,
        bf16=args.bf16,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )
    return _emit_heal_report(report, args, console)


def _cmd_heal_hf(args: argparse.Namespace, console: Console) -> int:
    from .heal import heal_hf

    o_thr = args.spike_threshold if args.spike_threshold is not None else args.o_proj_threshold
    d_thr = args.spike_threshold if args.spike_threshold is not None else args.down_proj_threshold

    if not args.json_output:
        console.print(
            f"[bold cyan]Weight MRI Heal HF[/bold cyan] diagnosing [white]{args.repo_id}[/white] "
            f"(HTTP Range, 0 bytes saved to disk)..."
        )
    report = heal_hf(
        repo_id=args.repo_id,
        gguf_file=args.gguf_file,
        prefix=args.prefix,
        revision=args.revision,
        o_proj_threshold=o_thr,
        down_proj_threshold=d_thr,
        min_u0_pr=args.min_u0_pr,
        include_down_proj=args.include_down_proj,
        n_sample_layers=args.n_layers,
        layers=args.layers,
        excess_only=args.excess_only,
        strength=args.strength,
    )
    return _emit_heal_report(report, args, console)


def _cmd_sign(args: argparse.Namespace, console: Console) -> int:
    from .watermark import sign_checkpoint

    secret_key = _resolve_signing_key(args)
    if not args.json_output:
        console.print(
            f"[bold cyan]Weight MRI Sign[/bold cyan] embedding {args.bits}-bit CDMA signature "
            f"(owner=[white]{args.owner}[/white], strength={args.strength*100:.2f}% L2)..."
        )
    report = sign_checkpoint(
        input_path=args.checkpoint,
        output_path=args.output,
        key=secret_key,
        owner=args.owner,
        strength=args.strength,
        n_bits=args.bits,
        layers=args.layers,
    )
    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
        return 0

    console.print(
        f"[bold green]Signed[/bold green] {len(report.signed_keys)} tensor(s) "
        f"({report.total_params_signed:,} params, max_abs_delta={report.max_abs_delta:.6f}) "
        f"in {report.elapsed_s:.1f}s -> [white]{report.output_path}[/white]"
    )
    for k in report.signed_keys:
        console.print(f"  • {k}")
    return 0


def _emit_verify_report(report: Any, args: argparse.Namespace, console: Console) -> int:
    exit_code = 2 if (getattr(args, "fail_if_unverified", False) and not report.verified) else 0
    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
        return exit_code

    verdict_str = "[bold green]VERIFIED[/bold green]" if report.verified else "[bold red]NOT FOUND[/bold red]"
    console.print(
        f"\n[bold]Ownership Verdict[/bold]: {verdict_str} | owner=[cyan]{report.owner}[/cyan] | "
        f"bits=[bold]{report.bits_correct}/{report.n_bits}[/bold] ({report.bit_acc_pct:.1f}%) | "
        f"Z=[bold yellow]{report.combined_z:+.2f}σ[/bold yellow] (p={report.p_value:.2e}, thr={report.z_threshold}σ)"
    )
    tbl = Table(title=f"Signature Verification ({report.format})")
    tbl.add_column("Canonical Tensor", style="cyan")
    tbl.add_column("Shape", justify="right")
    tbl.add_column("Bits", justify="right")
    tbl.add_column("Z-Score", justify="right")
    for row in report.per_key:
        tbl.add_row(row["key"], "x".join(str(d) for d in row["shape"]), row["bits_correct"], f"{row['z']:+.2f}σ")
    console.print(tbl)
    c_note = f" | Commit: {report.resolved_commit[:12]}" if getattr(report, "resolved_commit", None) else ""
    console.print(
        f"[dim]Done in {report.elapsed_s:.1f}s{c_note} | Checked {report.total_params_checked:,} params | "
        f"Streamed: {report.streamed_mb:.1f} MB | 0 bytes of model shards written to disk.[/dim]"
    )
    return exit_code


def _cmd_verify(args: argparse.Namespace, console: Console) -> int:
    from .watermark import verify_local

    secret_key = _resolve_signing_key(args)
    if not args.json_output:
        console.print(f"[bold cyan]Weight MRI Verify[/bold cyan] checking local target [white]{args.checkpoint}[/white]...")
    report = verify_local(
        path=args.checkpoint,
        key=secret_key,
        owner=args.owner,
        n_bits=args.bits,
        z_threshold=args.z_threshold,
        layers=args.layers,
    )
    return _emit_verify_report(report, args, console)


def _cmd_autopsy_hf(args: argparse.Namespace, console: Console) -> int:
    from .autopsy import autopsy_hf

    if not (math.isfinite(args.lockin_threshold) and 0.0 < args.lockin_threshold <= 1.0):
        raise SystemExit(
            f"Error: --lockin-threshold must be a finite number in (0, 1], got {args.lockin_threshold!r}."
        )

    quiet = args.json_output
    if not quiet:
        extras: list[str] = []
        if args.include_down_proj:
            extras.append("MLP down_proj")
        if args.check_lockin:
            extras.append("L_last lock-in")
        if args.decode:
            extras.append("concept decode")
        extra_note = f" + {' + '.join(extras)}" if extras else ""
        console.print(
            f"[bold cyan]Weight MRI Autopsy[/bold cyan] comparing [white]{args.target}[/white] "
            f"vs [white]{args.ref}[/white]{extra_note} (HTTP Range, 0 bytes saved to disk)..."
        )

    report = autopsy_hf(
        target=args.target,
        ref=args.ref,
        revision=args.revision,
        ref_revision=args.ref_revision,
        prefix=args.prefix,
        ref_prefix=args.ref_prefix,
        n_depth_probes=args.n_layers,
        layers=args.layers,
        o_proj_threshold=args.o_proj_threshold,
        min_u0_pr=args.min_u0_pr,
        decode=args.decode,
        extra_tokens=args.tokens,
        include_down_proj=args.include_down_proj,
        check_lockin=args.check_lockin,
        lockin_threshold=args.lockin_threshold,
    )

    exit_code = 2 if (args.fail_on_issue and report.has_issues) else 0
    if quiet:
        print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
        return exit_code

    # 1. Packaging, dtype, and LayerNorm header
    t_cnt, r_cnt = report.keys_t_vs_r
    miss_str = str(report.missing_subsystems) if report.missing_subsystems else "none"
    extra_str = f" | Extra: {report.extra_subsystems}" if report.extra_subsystems else ""
    dt_color = "bold red" if report.dtype_downgrade_f16 else "green"
    commit_line = ""
    if report.target_commit or report.ref_commit:
        tc = report.target_commit[:12] if report.target_commit else "local/n/a"
        rc = report.ref_commit[:12] if report.ref_commit else "local/n/a"
        commit_line = f"\n  Commits   : [dim]target={tc} vs ref={rc}[/dim]"
    console.print(
        f"\n[bold]Structure & Packaging[/bold]: keys={t_cnt}/{r_cnt} | "
        f"Missing: [yellow]{miss_str}[/yellow]{extra_str}{commit_line}\n"
        f"  Dtypes    : [{dt_color}]{report.t_dtypes}[/{dt_color}] vs {report.r_dtypes}\n"
        f"  LayerNorms: [cyan]{report.norm_verdict}[/cyan]"
    )

    # 2. Depth-profile table
    dtbl = Table(title=f"Depth Profile across o_proj ({report.n_layers} layers total)")
    dtbl.add_column("Layer", style="cyan", justify="right")
    dtbl.add_column("Rel Diff", justify="right")
    dtbl.add_column("Norm Ratio", justify="right")
    dtbl.add_column("Cosine", justify="right")
    dtbl.add_column("Spike (σ₀/σ₁)", justify="right")
    dtbl.add_column("u₀ Density", justify="right")
    dtbl.add_column("Status")
    for d in report.depth_profile:
        if d.heal_scar:
            st = "[bold red]HEALABLE SCAR[/bold red]"
        elif d.rel_pct < 0.05:
            st = "[dim]untouched[/dim]"
        elif d.layer == report.surgery.peak_layer:
            st = "[bold yellow]PEAK EDIT[/bold yellow]"
        else:
            st = "[green]edited[/green]"
        dtbl.add_row(
            f"L{d.layer}",
            f"{d.rel_pct:.2f}%",
            f"{d.norm_ratio:.4f}x",
            f"{d.cosine:.6f}",
            f"{d.spike_ratio:.2f}x",
            f"{d.u0_pr:.4f}",
            st,
        )
    console.print(dtbl)

    # 3. Peak algebraic surgery & lm_head audit
    s = report.surgery
    svd_bits = ""
    if s.eff_rank_10pct is not None:
        alpha_disp = f"{s.signed_alpha_u0:+.2f}" if s.signed_alpha_u0 is not None else f"{s.est_alpha_u0:.2f}"
        svd_bits = (
            f" | rank≈[bold]{s.eff_rank_10pct}[/bold] (top1={s.top1_e_pct:.1f}%, top8={s.top8_e_pct:.1f}%)"
            f" | leftAlign={s.left_proj_align_u0:.4f} | α={alpha_disp}"
        )
    bi_bit = ""
    if s.bi_proj_cos > 0:
        bi_l_note = f"@L{s.bi_proj_layer}" if s.bi_proj_layer is not None else ""
        bi_bit = f" | biProjCos{bi_l_note}={s.bi_proj_cos:.4f}"
    v_l_note = f"@L{s.bi_proj_layer}" if s.bi_proj_layer is not None else ""
    console.print(
        f"[bold]Peak Surgery (L{s.peak_layer})[/bold]: o_proj={s.o_proj_rel_pct:.2f}% | "
        f"v_proj{v_l_note}={s.v_proj_rel_pct:.2f}%{svd_bits}{bi_bit}\n"
        f"[bold]Unembedding Audit[/bold]: [cyan]{report.lm_head.verdict}[/cyan]"
    )

    # 3b. Optional --include-down-proj MLP-Channel Forensics
    if report.mlp_audit is not None:
        ma = report.mlp_audit
        if ma.status == "UNSUPPORTED_MOE_OR_MISSING":
            note_txt = ma.notes[0] if ma.notes else "No shared dense down_proj layers found."
            console.print(f"\n[bold]MLP-Channel Forensics (--include-down-proj)[/bold]: [dim]{note_txt}[/dim]")
        else:
            mtbl = Table(
                title=(
                    f"MLP-Channel Forensics across down_proj "
                    f"({ma.n_probed_mlp}/{ma.total_dense_down_proj_layers} dense layers sampled, "
                    f"{ma.n_touched_mlp} touched)"
                )
            )
            mtbl.add_column("Layer", style="cyan", justify="right")
            mtbl.add_column("down_proj Rel", justify="right")
            mtbl.add_column("o_proj Rel", justify="right")
            mtbl.add_column("Norm Ratio", justify="right")
            mtbl.add_column("Cosine", justify="right")
            mtbl.add_column("Status")
            for r in ma.layers:
                if r.shape_mismatch is not None:
                    mtbl.add_row(f"L{r.layer}", "—", "—", "—", "—", f"[bold red]shape mismatch {r.shape_mismatch}[/bold red]")
                    continue
                if r.invalid_reason is not None:
                    mtbl.add_row(f"L{r.layer}", "—", "—", "—", "—", f"[bold red]invalid ({r.invalid_reason})[/bold red]")
                    continue
                o_str = f"{r.o_proj_rel_pct:.2f}%" if r.o_proj_rel_pct is not None else "—"
                if r.down_proj_rel_pct < 0.05:
                    mst = "[dim]untouched[/dim]"
                elif r.layer == ma.peak_layer:
                    mst = "[bold yellow]PEAK MLP EDIT[/bold yellow]"
                else:
                    mst = "[green]edited[/green]"
                mtbl.add_row(
                    f"L{r.layer}",
                    f"{r.down_proj_rel_pct:.2f}%",
                    o_str,
                    f"{r.norm_ratio:.4f}x",
                    f"{r.cosine:.6f}",
                    mst,
                )
            console.print(mtbl)

            if ma.peak_layer is not None and ma.top4_e_pct is not None:
                attn_str = f"{ma.peak_rel_attn_pct:.2f}%" if ma.peak_rel_attn_pct is not None else "n/a"
                console.print(
                    f"[bold]Peak MLP Spectrum (L{ma.peak_layer})[/bold]: "
                    f"down_proj=[yellow]{ma.peak_rel_mlp_pct:.2f}%[/yellow] vs o_proj={attn_str} | "
                    f"top1={ma.top1_e_pct:.1f}%, top4=[bold]{ma.top4_e_pct:.1f}%[/bold], top16={ma.top16_e_pct:.1f}% | "
                    f"stable_rank={ma.stable_rank:.1f}, pr_rank={ma.pr_rank:.1f} | col_top10={ma.col_top10_e_pct:.1f}%\n"
                    f"  Classification: [cyan]{ma.classification}[/cyan]"
                )
            for n in ma.notes:
                console.print(f"  [dim]{n}[/dim]")

    # 3c. Optional --check-lockin Experimental L_last Lexical Lock-In
    if report.lockin is not None:
        li = report.lockin
        if li.status != "OK":
            console.print(f"\n[bold]Experimental L_last Lock-In (--check-lockin)[/bold]: [dim]skipped — {li.skipped_reason}[/dim]")
        else:
            flag_str = (
                f"[bold yellow]FLAGGED ({li.n_neurons_above_threshold} neuron(s) >= {li.threshold:.2f})[/bold yellow]"
                if li.flagged
                else f"[green]BELOW THRESHOLD (< {li.threshold:.2f})[/green]"
            )
            console.print(
                f"\n[bold]Experimental L_last Lexical Lock-In (L{li.layer}, {li.unembed_key})[/bold]: {flag_str}\n"
                f"  Vocab scanned: {li.n_vocab_scanned:,}/{li.total_vocab:,} "
                f"({'full' if li.full_vocab_scanned else 'prefix'}) | "
                f"median={li.median_pos_cos:.4f}, p99={li.p99_pos_cos:.4f}, max=[bold]{li.max_pos_cos:.4f}[/bold]"
            )
            if li.top_neurons:
                ltbl = Table(title=f"Top L{li.layer} down_proj Columns by Unembedding Cosine (informational)")
                ltbl.add_column("Neuron", style="cyan", justify="right")
                ltbl.add_column("Max Cos", justify="right")
                ltbl.add_column("Norm / Med", justify="right")
                ltbl.add_column("Top Token")
                ltbl.add_column("Token ID", justify="right", style="dim")
                for row in li.top_neurons[: (10 if li.flagged else 5)]:
                    c_col = "bold yellow" if row["max_cos"] >= li.threshold else "white"
                    ltbl.add_row(
                        str(row["neuron"]),
                        f"[{c_col}]{row['max_cos']:.4f}[/{c_col}]",
                        f"{row['norm_over_med']:.2f}x",
                        repr(row["token"]),
                        str(row["tok_id"]),
                    )
                console.print(ltbl)
            console.print(f"  [dim]{li.clean_ceiling_note}[/dim]")
            for n in li.notes:
                console.print(f"  [dim]{n}[/dim]")

    # 4. Optional --decode section (Attention Head Bottleneck + Weight-Space Logit Lens)
    if report.head_bottleneck is not None:
        hb = report.head_bottleneck
        top_str = ", ".join(f"H{h} ({pct:.1f}%)" for h, pct in hb.top_heads[:5])
        console.print(
            f"\n[bold magenta]Attention Head Bottleneck (L{hb.layer}, {hb.n_heads} heads × {hb.head_dim}d, "
            f"uniform={hb.uniform_pct:.1f}%)[/bold magenta]:\n"
            f"  Top-5 Right-V heads: [bold]{top_str}[/bold] "
            f"(peak=[yellow]{hb.concentration_x:.1f}× uniform[/yellow])"
        )

    if report.logit_lens is not None:
        ll = report.logit_lens
        if ll.skipped_reason is not None:
            console.print(f"\n[dim]Concept Decode (--decode): skipped — {ll.skipped_reason}[/dim]")
        else:
            ctbl = Table(
                title=(
                    f"Zero-Inference Weight-Space Logit Lens "
                    f"(L{ll.layer}, rank={ll.subspace_rank}, {ll.n_tokens_probed} tokens via {ll.unembed_key})"
                )
            )
            ctbl.add_column("Semantic Cluster", style="cyan")
            ctbl.add_column("Mean Alignment", justify="right")
            ctbl.add_column("vs Neutral", justify="right")
            neut = ll.cluster_scores.get("neutral_control", 0.0)
            for cname, score in sorted(ll.cluster_scores.items(), key=lambda kv: -kv[1]):
                lift = score / (neut + 1e-12) if neut > 0 else 1.0
                label = f"[bold green]{cname}[/bold green]" if cname == ll.dominant_cluster else cname
                ctbl.add_row(label, f"{score:.4f}", f"{lift:.2f}x")
            console.print(ctbl)

            sub_str = ", ".join(f"{t!r} ({c})" for t, _, c in ll.top_subspace_tokens[:6])
            pos_str = ", ".join(f"{t!r} ({sc:+.3f})" for t, sc, _ in ll.u0_pos_tokens[:4])
            neg_str = ", ".join(f"{t!r} ({sc:+.3f})" for t, sc, _ in ll.u0_neg_tokens[:4])
            console.print(
                f"  Dominant concept : [bold green]{ll.dominant_cluster}[/bold green] "
                f"({ll.dominant_lift_vs_neutral:.2f}× neutral)\n"
                f"  Top subspace toks: {sub_str}\n"
                f"  Leading axis +u₀ : {pos_str}\n"
                f"  Leading axis -u₀ : {neg_str}"
            )

    # 5. Final verdict tags
    tag_str = ", ".join(report.tags) if report.tags else "CLEAN / NO_FLAGS"
    v_color = "bold red" if report.has_issues else "bold green"
    console.print(f"\n[bold]Verdict[/bold]: [{v_color}]{tag_str}[/{v_color}]")
    if not args.include_down_proj and any(t.startswith("NO_CHANGE_IN_SAMPLED_TENSORS") for t in report.tags):
        console.print(
            "[dim]Tip: Sampled attention projections matched the base; re-run with "
            "[white]--include-down-proj[/white] to inspect MLP down_proj layers "
            "(MEMIT, BadEdit, RMU, MLP-only adapters).[/dim]"
        )
    disk_note = " | 0 bytes of model shards written to disk." if report.streamed_mb > 0 else ""
    console.print(
        f"[dim]Done in {report.elapsed_s:.1f}s | Streamed: {report.streamed_mb:.1f} MB{disk_note}[/dim]"
    )
    return exit_code


def _cmd_verify_hf(args: argparse.Namespace, console: Console) -> int:
    from .watermark import verify_hf

    secret_key = _resolve_signing_key(args)
    if not args.json_output:
        console.print(
            f"[bold cyan]Weight MRI Verify HF[/bold cyan] streaming [white]{args.repo_id}[/white] "
            f"(HTTP Range, 0 bytes saved to disk)..."
        )
    report = verify_hf(
        repo_id=args.repo_id,
        key=secret_key,
        owner=args.owner,
        gguf_file=args.gguf_file,
        prefix=args.prefix,
        revision=args.revision,
        n_bits=args.bits,
        z_threshold=args.z_threshold,
        layers=args.layers,
    )
    return _emit_verify_report(report, args, console)


def _print_spectral_block(console: Console, spec: Any, title: str = "Embedding Spectral Geometry") -> None:
    if spec is None:
        return
    tied_note = " (tied)" if spec.tied else ""
    unit = "raw prefix rows" if getattr(spec, "sampling_mode", "matched_words") == "raw_prefix_rows" else "words"
    line = (
        f"[bold]{title}[/bold] ({spec.unembed_key}{tied_note}, d={spec.d_model}, {spec.n_words} {unit}):\n"
        f"  RAW unembed : eff_dim=[cyan]{spec.raw_eff_dim:.1f}D[/cyan] ({spec.raw_eff_dim_pct:.1f}%) | "
        f"aniso={spec.raw_anisotropy:+.4f} | mean_norm={spec.raw_mean_norm:.2f}"
    )
    if spec.eff_eff_dim is not None:
        cf = spec.collapse_factor or 1.0
        flag = " [bold red]← FINAL_NORM_BOTTLENECK![/bold red]" if spec.bottleneck_flagged else ""
        line += (
            f"\n  × final_norm: eff_dim=[cyan]{spec.eff_eff_dim:.1f}D[/cyan] ({spec.eff_eff_dim_pct:.1f}%) | "
            f"top10_PC={spec.eff_top10_pc_pct:.1f}% | norm_outlier={spec.final_norm_outlier_ratio:.1f}× | "
            f"collapse=[yellow]{cf:.1f}×[/yellow]{flag}"
        )
    else:
        fn_status = getattr(spec, "final_norm_status", "missing")
        line += f"\n  × final_norm: [dim]unavailable ({fn_status}); bottleneck check not run[/dim]"
    console.print(line)


def _cmd_dna_hf(args: argparse.Namespace, console: Console) -> int:
    from .dna import dna_compare_hf, dna_hf

    quiet = args.json_output
    is_compare = args.vs is not None

    if is_compare and args.spectral_only:
        raise SystemExit("Error: --vs cannot be combined with --spectral-only.")
    if args.spectral_only and args.base is not None:
        raise SystemExit("Error: --spectral-only does not accept --base/--ref.")

    if is_compare:
        if not args.base or not args.vs_base:
            raise SystemExit("Error: head-to-head --vs mode requires both --base and --vs-base.")
        if not quiet:
            console.print(
                f"[bold cyan]Weight MRI DNA Compare[/bold cyan] streaming "
                f"[white]{args.target}[/white] vs [white]{args.vs}[/white] (HTTP Range, no full download)..."
            )
        rep = dna_compare_hf(
            args.target,
            args.base,
            args.vs,
            args.vs_base,
            revision_a=args.revision,
            base_revision_a=args.base_revision,
            revision_b=args.vs_revision or args.revision,
            base_revision_b=args.vs_base_revision or args.vs_revision or args.revision,
            prefix_a=args.prefix,
            base_prefix_a=args.base_prefix,
            top_k=args.top,
            exclude_self=args.exclude_self,
            max_vocab_id=args.max_vocab_id,
        )
        bottleneck_hit = any(
            r is not None and r.spectral is not None and r.spectral.bottleneck_flagged
            for r in (rep.report_a, rep.report_b)
        )
        exit_code = 2 if (args.fail_on_bottleneck and bottleneck_hit) else 0
        if quiet:
            print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
            return exit_code

        console.print(
            f"\n[bold]Cross-Architecture DNA Comparison[/bold] ({rep.n_shared_words:,} shared tokens)\n"
            f"  A: [white]{rep.target_a}[/white]  (base: {rep.base_a})\n"
            f"  B: [white]{rep.target_b}[/white]  (base: {rep.base_b})"
        )
        if rep.status != "OK":
            console.print(f"\n[bold yellow]Status[/bold yellow]: {rep.status}")
            for w in rep.warnings:
                console.print(f"  [yellow]Warning:[/yellow] {w}")
        else:
            r_res = rep.residual_r or 0.0
            r_col = "bold green" if r_res >= 0.40 else ("yellow" if r_res >= 0.20 else "dim")
            console.print(
                f"  Residual Signed Norm-Shift (Base→Inst removed): [{r_col}]{r_res:+.4f}[/{r_col}]\n"
                f"  Raw Signed Norm-Shift r                       : {rep.raw_r:+.4f}\n"
                f"  Angular Drift r                               : {rep.angular_r:+.4f}"
            )
            if rep.shared_boosted_words:
                console.print(f"  Jointly boosted words    : [green]{', '.join(rep.shared_boosted_words)}[/green]")
            if rep.shared_suppressed_words:
                console.print(f"  Jointly suppressed words : [red]{', '.join(rep.shared_suppressed_words)}[/red]")
            for w in rep.warnings:
                console.print(f"  [yellow]Note:[/yellow] {w}")

        if rep.report_a and rep.report_a.top_matches:
            top_a = ", ".join(f"{m.name} ({m.residual_r:+.2f})" for m in rep.report_a.top_matches[:3])
            console.print(f"  Atlas nearest to A : [cyan]{top_a}[/cyan]")
        if rep.report_b and rep.report_b.top_matches:
            top_b = ", ".join(f"{m.name} ({m.residual_r:+.2f})" for m in rep.report_b.top_matches[:3])
            console.print(f"  Atlas nearest to B : [cyan]{top_b}[/cyan]")

        disk_note = " | no model shards written to disk." if rep.streamed_mb > 0 else ""
        console.print(
            f"\n[dim]Done in {rep.elapsed_s:.1f}s | Streamed payload: {rep.streamed_mb:.1f} MB{disk_note}[/dim]"
        )
        return exit_code

    if not args.spectral_only and not args.base:
        raise SystemExit("Error: pass --base <parent_repo_or_path> for Training-DNA matching, or --spectral-only for zero-parent spectral audit.")

    if not quiet:
        if args.spectral_only:
            console.print(
                f"[bold cyan]Weight MRI Spectral Audit[/bold cyan] streaming [white]{args.target}[/white] "
                f"(HTTP Range, no full download)..."
            )
        else:
            console.print(
                f"[bold cyan]Weight MRI DNA[/bold cyan] streaming [white]{args.target}[/white] "
                f"vs [white]{args.base}[/white] (HTTP Range, no full download)..."
            )

    rep = dna_hf(
        args.target,
        args.base,
        revision=args.revision,
        base_revision=args.base_revision,
        prefix=args.prefix,
        base_prefix=args.base_prefix,
        top_k=args.top,
        exclude_self=args.exclude_self,
        spectral_only=args.spectral_only,
        max_vocab_id=args.max_vocab_id,
    )
    exit_code = 2 if (args.fail_on_bottleneck and rep.spectral is not None and rep.spectral.bottleneck_flagged) else 0

    if quiet:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(f"\n[bold]Target[/bold]: [white]{rep.target}[/white]")
    if rep.base is not None:
        rel_str = f"{rep.rel_lm_pct:.2f}%" if rep.rel_lm_pct is not None else "n/a"
        bi_str = f" | Base→Inst axis r={rep.base_instruct_r:+.3f}" if rep.base_instruct_r is not None else ""
        fb_str = " [yellow](raw-norm fallback)[/yellow]" if rep.used_raw_fallback else ""
        console.print(
            f"[bold]Base  [/bold]: [white]{rep.base}[/white] | "
            f"rel_lm=[cyan]{rel_str}[/cyan] | {rep.n_overlap_words:,} shared tokens{bi_str}{fb_str}"
        )

    for w in rep.warnings:
        console.print(f"[yellow]Note:[/yellow] {w}")

    _print_spectral_block(console, rep.spectral)

    if rep.status == "OK":
        if rep.top_boosted_words or rep.top_suppressed_words:
            console.print(
                f"\n[bold]Residual Lexical Shift (Base→Instruct Removed)[/bold]:\n"
                f"  Boosted (+)   : [green]{', '.join(rep.top_boosted_words)}[/green]\n"
                f"  Suppressed (-): [red]{', '.join(rep.top_suppressed_words)}[/red]"
            )

        if rep.family_scores:
            ftbl = Table(title="Training-DNA Family Affinity (Base→Instruct Removed)")
            ftbl.add_column("Family", style="cyan")
            ftbl.add_column("Refs", justify="right")
            ftbl.add_column("Mean r", justify="right", style="bold")
            ftbl.add_column("Max r", justify="right")
            ftbl.add_column("Best Reference Match", style="white")
            for f in rep.family_scores[:8]:
                mc = "bold green" if f.mean_residual_r >= 0.40 else ("yellow" if f.mean_residual_r >= 0.20 else "dim")
                ftbl.add_row(
                    f.family_label,
                    str(f.n_refs),
                    f"[{mc}]{f.mean_residual_r:+.3f}[/{mc}]",
                    f"{f.max_residual_r:+.3f}",
                    f.best_match,
                )
            console.print(ftbl)

        if rep.top_matches:
            mtbl = Table(title=f"Top {len(rep.top_matches)} Cross-Architecture Reference Matches")
            mtbl.add_column("#", justify="right", style="dim")
            mtbl.add_column("Reference", style="cyan")
            mtbl.add_column("Family")
            mtbl.add_column("Arch", style="dim")
            mtbl.add_column("Residual r", justify="right", style="bold")
            mtbl.add_column("Raw r", justify="right", style="dim")
            for idx_m, m in enumerate(rep.top_matches, 1):
                rc = "bold green" if m.residual_r >= 0.45 else ("yellow" if m.residual_r >= 0.25 else "dim")
                nm = f"{m.name} [dim](self)[/dim]" if m.exact_self else m.name
                mtbl.add_row(
                    str(idx_m),
                    nm,
                    m.family_label,
                    m.arch,
                    f"[{rc}]{m.residual_r:+.4f}[/{rc}]",
                    f"{m.raw_r:+.4f}",
                )
            console.print(mtbl)

    tag_str = ", ".join(rep.tags) if rep.tags else rep.status
    t_col = "bold yellow" if rep.status in ("LM_HEAD_FROZEN", "INSUFFICIENT_SIGNAL", "LOW_OVERLAP") else "bold green"
    console.print(f"\n[bold]Verdict[/bold]: [{t_col}]{tag_str}[/{t_col}]")
    c_bits: list[str] = []
    if rep.target_commit:
        c_bits.append(f"target={rep.target_commit[:12]}")
    if rep.base_commit:
        c_bits.append(f"base={rep.base_commit[:12]}")
    c_note = f" | Commits: {', '.join(c_bits)}" if c_bits else ""
    disk_note = " | no model shards written to disk." if rep.streamed_mb > 0 else ""
    console.print(
        f"[dim]Done in {rep.elapsed_s:.1f}s{c_note} | Streamed payload: {rep.streamed_mb:.1f} MB{disk_note}[/dim]"
    )
    return exit_code


def _cmd_anatomy_hf(args: argparse.Namespace, console: Console) -> int:
    from .archaeology import anatomy_hf

    quiet = bool(getattr(args, "json_output", False))
    p_rev = args.parent_revision or args.revision
    if not quiet:
        vs_txt = f" vs [white]{args.parent}[/white]" if args.parent else " (blind, zero parent)"
        console.print(f"[bold cyan]Weight MRI Layer-Assembly Tomography[/bold cyan] streaming [white]{args.target}[/white]{vs_txt}...")

    rep = anatomy_hf(
        args.target,
        parent=args.parent,
        revision=args.revision,
        parent_revision=p_rev,
        gguf_file=args.gguf_file,
        parent_gguf_file=args.parent_gguf_file,
    )
    exit_code = 2 if (args.fail_on_issue and rep.issue_tags) else 0
    if quiet:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    v_col = "bold red" if rep.issue_tags else "bold green"
    console.print(f"\n[bold]Target[/bold]: [white]{rep.target}[/white] ({rep.n_layers}L, dim={rep.hidden_dim}, mode={rep.norm_keys_mode})")
    med_adj_str = f"{rep.median_adj_centered_cos:+.4f}" if rep.median_adj_centered_cos is not None else "n/a"
    console.print(
        f"[bold]Continuity[/bold]: median adj cos=[cyan]{med_adj_str}[/cyan] | "
        f"min interior=[cyan]{rep.min_interior_adj_centered_cos if rep.min_interior_adj_centered_cos is not None else 'n/a'}[/cyan]"
        f"{f' @ L{rep.min_interior_seam_layer}' if rep.min_interior_seam_layer is not None else ''} | "
        f"non-local clone pairs=[cyan]{rep.n_nonlocal_clone_pairs}[/cyan]"
    )

    if rep.sharp_interior_seams:
        stbl = Table(title="Detected Interior Suture Seams")
        stbl.add_column("Layer Transition", style="red")
        stbl.add_column("Centered Cos", justify="right")
        stbl.add_column("Vec Cos", justify="right")
        stbl.add_column("Drop z", justify="right")
        for s in rep.sharp_interior_seams[:10]:
            stbl.add_row(f"L{s.layer - 1} -> L{s.layer}", f"{s.adj_centered_cos:+.4f}", f"{s.adj_vec_cos:+.4f}", f"{s.drop_z:.2f}")
        console.print(stbl)

    if rep.cloned_bands:
        btbl = Table(title="Blind Cloned Layer Bands (Zero Parent)")
        btbl.add_column("Band A", style="yellow")
        btbl.add_column("Band B", style="yellow")
        btbl.add_column("Offset", justify="right")
        btbl.add_column("Len", justify="right")
        btbl.add_column("Centered Cos", justify="right")
        btbl.add_column("Vec Cos", justify="right")
        for b in rep.cloned_bands[:8]:
            btbl.add_row(
                f"L{b.start_a}..L{b.end_a}",
                f"L{b.start_b}..L{b.end_b}",
                f"+{b.offset}",
                str(b.length),
                f"{b.mean_centered_cos:+.4f}",
                f"{b.mean_vec_cos:+.4f}",
            )
        console.print(btbl)

    if rep.recovered_recipe:
        console.print(
            f"\n[bold]Parent Recipe ({rep.parent})[/bold]: [yellow]{rep.recovered_recipe}[/yellow] "
            f"(mean cos={rep.parent_mean_best_cos:+.4f}, spliced={rep.is_parent_recipe_spliced})"
        )

    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    c_bits = []
    if rep.target_commit:
        c_bits.append(f"target={rep.target_commit[:12]}")
    if rep.parent_commit:
        c_bits.append(f"parent={rep.parent_commit[:12]}")
    c_note = f" | Commits: {', '.join(c_bits)}" if c_bits else ""
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.coverage.get('streamed_mb', 0.0):.2f} MB[/dim]"
    )
    return exit_code


def _cmd_crystal_hf(args: argparse.Namespace, console: Console) -> int:
    from .archaeology import crystal_hf

    quiet = bool(getattr(args, "json_output", False))
    if not quiet:
        console.print(f"[bold cyan]Weight MRI Crystallography[/bold cyan] streaming [white]{args.target}[/white] (blind, ~1–3 MB)...")

    rep = crystal_hf(
        args.target,
        layers=args.layers,
        revision=args.revision,
        gguf_file=args.gguf_file,
        max_rows=args.max_rows,
    )
    exit_code = 2 if (args.fail_on_issue and rep.issue_tags) else 0
    if quiet:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    if rep.tensors:
        tbl = Table(title=f"Weight-Space Crystallography: {rep.target}")
        tbl.add_column("Tensor", style="cyan")
        tbl.add_column("Dtype")
        tbl.add_column("u32", justify="right")
        tbl.add_column("u64", justify="right")
        tbl.add_column("Zero%", justify="right")
        tbl.add_column("LSB0%", justify="right")
        tbl.add_column("Status")
        for r in rep.tensors:
            tbl.add_row(
                r.key,
                r.native_dtype,
                f"{r.med_u32:.1f}" if r.med_u32 is not None else "-",
                f"{r.med_u64:.1f}" if r.med_u64 is not None else "-",
                f"{100.0 * r.zero_frac:.1f}%",
                f"{r.lsb0_pct:.2f}%" if r.lsb0_pct is not None else "-",
                r.tensor_verdict,
            )
        console.print(tbl)

    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {n}")
    v_col = "bold red" if rep.issue_tags else ("bold yellow" if "COARSENED" in rep.verdict else "bold green")
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}] (declared: {rep.declared_storage})")
    c_note = f" | Commit: {rep.target_commit[:12]}" if rep.target_commit else ""
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.coverage.get('streamed_mb', 0.0):.2f} MB[/dim]"
    )
    return exit_code


def _cmd_awq_hf(args: argparse.Namespace, console: Console) -> int:
    from .archaeology import awq_audit_hf

    quiet = bool(getattr(args, "json_output", False))
    r_rev = args.ref_revision or args.revision
    if not quiet:
        console.print(
            f"[bold cyan]Weight MRI AWQ Gauge Audit[/bold cyan] streaming [white]{args.target}[/white] "
            f"vs [white]{args.reference}[/white]..."
        )

    rep = awq_audit_hf(
        args.target,
        args.reference,
        layers=args.layers,
        imatrix=args.imatrix,
        revision=args.revision,
        reference_revision=r_rev,
    )
    exit_code = 2 if (args.fail_on_issue and rep.issue_tags) else 0
    if quiet:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    if rep.mode == "awq_vs_awq" and rep.pair_layers:
        tbl = Table(title=f"Rival AWQ Calibration Fingerprint: {rep.target} vs {rep.reference}")
        tbl.add_column("Layer", justify="right", style="cyan")
        tbl.add_column("Valid Ch", justify="right")
        tbl.add_column("std(log ratio)", justify="right")
        tbl.add_column("Max Rel Diff", justify="right")
        tbl.add_column("Norm Cos", justify="right")
        for pl in rep.pair_layers:
            tbl.add_row(
                f"L{pl.layer}",
                str(pl.n_valid_channels),
                f"{pl.log_ratio_std:.5f}" if pl.log_ratio_std is not None else "-",
                f"{pl.rel_max_diff:.5f}" if pl.rel_max_diff is not None else "-",
                f"{pl.norm_cosine:.6f}" if pl.norm_cosine is not None else "-",
            )
        console.print(tbl)
    elif rep.layers:
        tbl = Table(title=f"AWQ Calibration-Scale Recovery & Gauge De-Folding ({rep.target})")
        tbl.add_column("Layer/Proj", style="cyan")
        tbl.add_column("s_hat std", justify="right")
        tbl.add_column("r(s_hat, s_tilde)", justify="right")
        tbl.add_column("Raw Drift", justify="right")
        tbl.add_column("Undone Drift", justify="right")
        tbl.add_column("Reduction", justify="right")
        tbl.add_column("imatrix log-r", justify="right")
        for lr in rep.layers:
            im_s = f"{lr.r_log_shat_vs_imatrix_rms:+.4f}" if lr.r_log_shat_vs_imatrix_rms is not None else "-"
            for idx_p, pr in enumerate(lr.projections):
                tbl.add_row(
                    f"L{lr.layer}.{pr.projection}",
                    f"{lr.s_hat_std:.4f}" if idx_p == 0 and lr.s_hat_std is not None else "",
                    f"{pr.r_shat_vs_stilde:+.4f}" if pr.r_shat_vs_stilde is not None else "-",
                    f"{pr.raw_rel_diff_pct:.2f}%",
                    f"{pr.undone_rel_diff_pct:.2f}%",
                    f"{pr.drift_reduction_x:.2f}x",
                    im_s if idx_p == 0 else "",
                )
        console.print(tbl)

    for w in rep.coverage.get("warnings", []):
        console.print(f"[yellow]Warning:[/yellow] {w}")
    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {n}")
    v_col = "bold red" if rep.issue_tags else "bold green"
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    c_bits = []
    if rep.target_commit:
        c_bits.append(f"target={rep.target_commit[:12]}")
    if rep.reference_commit:
        c_bits.append(f"ref={rep.reference_commit[:12]}")
    c_note = f" | Commits: {', '.join(c_bits)}" if c_bits else ""
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.coverage.get('streamed_mb', 0.0):.3f} MB[/dim]"
    )
    return exit_code


def _cmd_chronometer_hf(args: argparse.Namespace, console: Console) -> int:
    from .archaeology import chronometer_hf

    quiet = bool(getattr(args, "json_output", False))
    p_rev = args.parent_revision or args.revision
    if not quiet:
        console.print(
            f"[bold cyan]Weight MRI Dead-Row Chronometer[/bold cyan] streaming tail embeddings of "
            f"[white]{args.target}[/white] vs [white]{args.parent}[/white]..."
        )

    rep = chronometer_hf(
        args.target,
        args.parent,
        tail_rows=args.tail_rows,
        row_offset=args.row_offset,
        embed_key=args.embed_key,
        revision=args.revision,
        parent_revision=p_rev,
    )
    exit_code = 2 if (args.fail_on_issue and rep.issue_tags) else 0
    if quiet:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(
        f"\n[bold]Window[/bold]: rows [{rep.row_offset}..{rep.row_offset + rep.rows_sampled - 1}] "
        f"(zero-padded={rep.n_zero_padded_rows}, exact-frozen={rep.n_exact_bit_identical_rows}, "
        f"attenuated={rep.n_attenuated_candidate_rows})"
    )
    if rep.g_fit is not None:
        di_str = f" | -ln(g)={rep.decay_integral:.5f}" if rep.decay_integral is not None else ""
        console.print(
            f"[bold]Scalar Decay[/bold]: g=[cyan]{rep.g_fit:.6f}[/cyan] "
            f"(rel IQR={rep.g_rel_iqr_pct:.4f}%{di_str}) | "
            f"held-out BF16: 0-ULP=[green]{rep.heldout_0ulp_pct:.1f}%[/green], "
            f"<=1-ULP=[green]{rep.heldout_le1ulp_pct:.1f}%[/green], "
            f"<=2-ULP=[green]{rep.heldout_le2ulp_pct:.1f}%[/green] "
            f"(unscaled parent 0-ULP={rep.unscaled_parent_0ulp_pct:.1f}%)"
        )
    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {n}")
    v_col = "bold red" if rep.issue_tags else ("bold green" if rep.verdict.startswith("SHARED_INIT") else "bold yellow")
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    c_bits = []
    if rep.target_commit:
        c_bits.append(f"target={rep.target_commit[:12]}")
    if rep.parent_commit:
        c_bits.append(f"parent={rep.parent_commit[:12]}")
    c_note = f" | Commits: {', '.join(c_bits)}" if c_bits else ""
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.coverage.get('streamed_mb', 0.0):.2f} MB[/dim]"
    )
    return exit_code


def _cmd_lora_hf(args: argparse.Namespace, console: Console) -> int:
    from .lora import lora_hf

    if args.tokens and not (args.vocab_xray or args.full_vocab):
        raise ValueError("--tokens requires --vocab-xray or --full-vocab")

    rep = lora_hf(
        args.target,
        revision=args.revision,
        prefix=args.prefix,
        layers=args.layers,
        all_modules=args.all_modules,
        base=args.base,
        base_revision=args.base_revision or "main",
        base_prefix=args.base_prefix,
        vocab_xray=args.vocab_xray,
        full_vocab=args.full_vocab,
        extra_tokens=args.tokens,
    )
    exit_code = 2 if (args.fail_on_issue and rep.issue_tags) else 0
    if args.json_output:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    flags = []
    if rep.use_rslora:
        flags.append("rsLoRA")
    if rep.use_dora or rep.has_dora_magnitude:
        flags.append("DoRA")
    flag_str = f" ({', '.join(flags)})" if flags else ""
    console.print(
        f"\n[bold cyan]LoRA Surgical Audit[/bold cyan]: [bold]{rep.target}[/bold]{flag_str}\n"
        f"[bold]Base[/bold]: {rep.base_model or 'unspecified'} | "
        f"[bold]Config[/bold]: r={rep.declared_r}, alpha={rep.lora_alpha}, scale={rep.effective_scale} | "
        f"[bold]Layers[/bold]: {rep.n_layers_sampled}/{rep.n_layers_total} | "
        f"[bold]Dtypes[/bold]: {rep.module_dtypes}"
    )
    if rep.modules:
        basis_lbl = "Exact ΔW=BA (QR)" if rep.coverage.get("erank_basis") == "delta_w_exact_qr" else "B-Factor"
        tbl = Table(title=f"Per-Module Rank Utilization & Geometry ({basis_lbl})", show_lines=False)
        tbl.add_column("Module", style="bold")
        tbl.add_column("Layers", justify="right")
        tbl.add_column("r", justify="right")
        tbl.add_column("Mean eRank", justify="right")
        tbl.add_column("Util %", justify="right")
        tbl.add_column("Top1 %", justify="right")
        tbl.add_column("Top4 %", justify="right")
        tbl.add_column("Dead", justify="right")
        for m in rep.modules:
            ut_col = "red" if m.mean_top1_energy_pct > 90.0 or m.mean_erank <= 1.5 else ("yellow" if m.mean_utilization_pct < 40 else "green")
            tbl.add_row(
                m.module,
                f"{m.n_layers_sampled}/{m.n_layers_total}",
                ",".join(str(x) for x in m.declared_ranks),
                f"{m.mean_erank:.2f}",
                f"[{ut_col}]{m.mean_utilization_pct:.1f}%[/{ut_col}]",
                f"{m.mean_top1_energy_pct:.1f}%",
                f"{m.mean_top4_energy_pct:.1f}%",
                str(m.dead_layers),
            )
        console.print(tbl)

    if rep.mean_effective_rank is not None:
        depth_str = ""
        if rep.depth_energy_pct:
            de = rep.depth_energy_pct
            depth_str = f" | [bold]Depth Energy[/bold]: early={de['early']:.1f}%, mid={de['mid']:.1f}%, late={de['late']:.1f}%"
        fp_str = f" | [bold]A0 SimHash[/bold]: [cyan]{rep.a0_seed_fingerprint}[/cyan]" if rep.a0_seed_fingerprint else ""
        console.print(
            f"[bold]Summary[/bold]: eRank={rep.mean_effective_rank:.2f} "
            f"(util={rep.mean_rank_utilization_pct:.1f}%, wasted={rep.wasted_rank_pct:.1f}%, "
            f"top1={rep.mean_top1_energy_pct:.1f}%){depth_str}{fp_str}"
        )

    if rep.vocab_xray is not None:
        xr = rep.vocab_xray
        if xr.skipped_reason:
            console.print(f"[yellow]Experimental Vocab X-Ray skipped:[/yellow] {xr.skipped_reason}")
        else:
            mode_lbl = (
                "Experimental Full-Vocab Whitened Readout"
                if xr.mode == "full_vocab"
                else "Experimental Domain Cluster X-Ray"
            )
            console.print(
                f"\n[bold magenta]{mode_lbl}[/bold magenta] "
                f"({xr.module_used}.B L{xr.layers_used[0]}..L{xr.layers_used[-1]} -> {xr.unembed_key}, "
                f"N={xr.n_tokens_probed:,} tokens, anisotropy={xr.anisotropy_ratio}x)"
            )
            if xr.dominant_domain:
                null_str = (
                    f", random-null p95={xr.null_domain_lift_p95:.2f}x"
                    if xr.null_domain_lift_p95 is not None
                    else ""
                )
                console.print(
                    f"[bold]Dominant Domain[/bold]: [cyan]{xr.dominant_domain}[/cyan] "
                    f"(top={xr.raw_top_domain} @ {xr.dominant_lift_vs_neutral:.2f}x vs neutral{null_str})"
                )
            if xr.top_tokens:
                tok_fmt = ", ".join(f"{t[0]!r} ({t[1]:.1f}x)" for t in xr.top_tokens[:12])
                tok_null = f" [dim](null p95={xr.null_top_token_p95:.1f}x)[/dim]" if xr.null_top_token_p95 is not None else ""
                console.print(f"[bold]Top Tokens[/bold]: {tok_fmt}{tok_null}")
            if xr.custom_token_scores:
                c_fmt = ", ".join(f"{t[0]!r} ({t[1]:.1f}x)" for t in xr.custom_token_scores[:10])
                console.print(f"[bold]Custom Probe Tokens[/bold]: {c_fmt}")
            if xr.top_special_tokens:
                sp_fmt = ", ".join(f"{t[0]} ({t[1]:.1f}x)" for t in xr.top_special_tokens[:5])
                console.print(f"[bold]Top Special Tokens[/bold]: {sp_fmt}")

    for w in rep.coverage.get("warnings", []):
        console.print(f"[yellow]Warning:[/yellow] {w}")
    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {n}")
    v_col = "bold red" if rep.issue_tags else "bold green"
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    c_note = f" | Commit: {rep.target_commit[:12]}" if rep.target_commit else ""
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.coverage.get('streamed_mb', 0.0):.2f} MB[/dim]"
    )
    return exit_code


def _cmd_lora_compare_hf(args: argparse.Namespace, console: Console) -> int:
    from .lora import lora_compare_hf

    rep = lora_compare_hf(
        args.target,
        args.vs,
        revision=args.revision,
        vs_revision=args.vs_revision,
        prefix=args.prefix,
        vs_prefix=args.vs_prefix,
        layers=args.layers,
        all_modules=args.all_modules,
    )
    exit_code = 2 if (args.fail_on_issue and rep.issue_tags) else 0
    if args.json_output:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(
        f"\n[bold cyan]Gauge-Invariant LoRA Comparison[/bold cyan]\n"
        f"  [bold]Target[/bold]: {rep.target} (r={rep.target_r}, alpha={rep.target_alpha})\n"
        f"  [bold]Vs    [/bold]: {rep.vs} (r={rep.vs_r}, alpha={rep.vs_alpha})\n"
        f"  [bold]Shared[/bold]: {rep.n_shared_layers_sampled}/{rep.n_shared_layers_total} layers across {rep.shared_modules}"
    )
    if rep.modules:
        tbl = Table(title="Per-Module Gauge-Invariant Output Subspace Similarity (B B^T)", show_lines=False)
        tbl.add_column("Module", style="bold")
        tbl.add_column("Layers", justify="right")
        tbl.add_column("Ranks", justify="right")
        tbl.add_column("Centered BBT", justify="right")
        tbl.add_column("Raw BBT", justify="right")
        tbl.add_column("Max Princ Cos", justify="right")
        tbl.add_column("Direct B Cos", justify="right")
        for m in rep.modules:
            tbl.add_row(
                m.module,
                str(m.n_layers_sampled),
                f"{m.target_r} vs {m.vs_r}",
                f"{m.mean_centered_bbt_cos:.4f}",
                f"{m.mean_raw_bbt_cos:.4f}",
                f"{m.mean_max_principal_cos:.4f}",
                f"{m.mean_b_direct_cos:.4f}" if m.mean_b_direct_cos is not None else "-",
            )
        console.print(tbl)

    if rep.mean_centered_bbt_cos is not None:
        a0_str = (
            f"cos(A0)={rep.a0_direct_cos:.4f} ({'SHARED SEED!' if rep.shared_seed_a0_detected else 'independent'})"
            if rep.a0_direct_cos is not None
            else (f"A-subspace={rep.a0_subspace_overlap:.4f} (cross-rank)" if rep.a0_subspace_overlap is not None else "n/a")
        )
        ld_str = f" | late down_proj={rep.late_down_centered_bbt_cos:.4f}" if rep.late_down_centered_bbt_cos is not None else ""
        console.print(
            f"[bold]Subspace[/bold]: centered B B^T=[cyan]{rep.mean_centered_bbt_cos:.4f}[/cyan] "
            f"(raw={rep.mean_raw_bbt_cos:.4f}, max_pcos={rep.mean_max_principal_cos:.4f}{ld_str}) | "
            f"[bold]Init[/bold]: {a0_str}"
        )
    for w in rep.coverage.get("warnings", []):
        console.print(f"[yellow]Warning:[/yellow] {w}")
    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {n}")
    v_col = "bold red" if rep.issue_tags else ("bold yellow" if rep.verdict == "SHARED_SEED_A0_COLLISION" else "bold green")
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    c_bits = []
    if rep.target_commit:
        c_bits.append(f"target={rep.target_commit[:12]}")
    if rep.vs_commit:
        c_bits.append(f"vs={rep.vs_commit[:12]}")
    c_note = f" | Commits: {', '.join(c_bits)}" if c_bits else ""
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.coverage.get('streamed_mb', 0.0):.2f} MB[/dim]"
    )
    return exit_code


def _cmd_rewind_hf(args: argparse.Namespace, console: Console) -> int:
    from rich.markup import escape as rich_escape
    from .rewind import rewind_hf, verify_merged_birth_cert

    quiet = bool(getattr(args, "json_output", False))

    if args.birth_cert:
        if args.verify_seed is None or not args.base or args.rank is None:
            raise ValueError("--birth-cert requires --verify-seed, --base/--vs-base, and --rank")
        if not quiet:
            console.print(
                f"[bold cyan]Weight MRI Birth-Certificate Verification[/bold cyan] "
                f"checking seed={args.verify_seed} on [white]{rich_escape(args.target)}[/white] vs [white]{rich_escape(args.base)}[/white]..."
            )
        rep_bc = verify_merged_birth_cert(
            args.target,
            args.base,
            seed=args.verify_seed,
            rank=args.rank,
            layer=args.layer,
            module=args.module,
            target_modules=args.target_modules,
            extra_draws=args.extra_draws,
            null_trials=args.null_trials,
            revision=args.revision,
            base_revision=args.base_revision or "main",
        )
        exit_code = 2 if (args.fail_on_issue and rep_bc.verdict != "BIRTH_CERT_VERIFIED") else 0
        if quiet:
            print(json.dumps(rep_bc.to_dict(), indent=2, allow_nan=False))
            return exit_code
        v_col = "bold green" if rep_bc.verdict == "BIRTH_CERT_VERIFIED" else "bold red"
        console.print(
            f"\n[bold]Overlap[/bold]: [cyan]{rep_bc.overlap:.5f}[/cyan] "
            f"(chance={rep_bc.chance_overlap:.5f}, null={rep_bc.null_mean:.5f}±{rep_bc.null_std:.5f}, "
            f"z=[bold]{rep_bc.z_score:.1f}[/bold], |ΔW|/|W|={rep_bc.delta_rel_norm:.4f})"
        )
        for n in rep_bc.notes:
            console.print(f"[dim]Note:[/dim] {rich_escape(n)}")
        console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep_bc.verdict}[/{v_col}]")
        console.print(f"[dim]Done in {rep_bc.elapsed_sec:.1f}s | Streamed: {rep_bc.streamed_mb:.2f} MB[/dim]")
        return exit_code

    seed_list: list[int] | None = None
    if args.seeds is not None or args.scan_range is not None:
        from .rewind import _DEFAULT_SEEDS
        combined: list[int] = list(_DEFAULT_SEEDS)
        if args.seeds:
            combined.extend(int(s) for s in args.seeds)
        if args.scan_range:
            parts = args.scan_range.split(":")
            if len(parts) != 2:
                raise ValueError("--scan-range must have format START:END (e.g. 0:5000)")
            lo, hi = int(parts[0]), int(parts[1])
            if hi < lo or (hi - lo) > 100_000:
                raise ValueError("--scan-range must satisfy 0 <= END - START <= 100000")
            combined.extend(range(lo, hi))
        seed_list = list(dict.fromkeys(combined))

    if not quiet:
        console.print(
            f"[bold cyan]Weight MRI LoRA Rewind[/bold cyan] recovering MT19937 initialization of "
            f"[white]{rich_escape(args.target)}[/white]..."
        )

    rep = rewind_hf(
        args.target,
        revision=args.revision,
        prefix=args.prefix,
        adapter_name=args.adapter_name,
        seeds=seed_list,
        verify_seed=args.verify_seed,
        allow_gf2=not args.no_gf2,
        backend=args.backend,
        n_threads=args.threads,
        decode_input=args.decode_input,
        base_model=args.base,
        base_revision=args.base_revision or "main",
        top_k=args.top_k,
        null_trials=args.null_trials,
    )
    failed_verify = rep.verified_seed is not None and rep.verify_seed_match is False
    exit_code = 2 if (args.fail_on_issue and (rep.issue_tags or failed_verify)) else 0
    if quiet:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(
        f"\n[bold]Method[/bold]: {rep.method or 'none'} ({rep.solver_backend or 'n/a'}) | "
        f"[bold]Declared Init[/bold]: {rich_escape(str(rep.init_lora_weights_declared))} | "
        f"[bold]Modules[/bold]: {rep.n_modules_sampled} ({rep.n_elements_pooled:,} pool elems)"
    )
    if rep.recovered_seed is not None:
        console.print(
            f"[bold]Recovered Seed[/bold]: [green]{rep.recovered_seed}[/green] "
            f"(extra_draws={rep.extra_draws})"
        )
    elif rep.state_sha256 is not None:
        console.print(
            f"[bold]Recovered MT19937 State[/bold]: [green]{rep.state_sha256[:16]}...[/green] "
            f"(GF(2) rank={rep.gf2_rank}, consistent={rep.gf2_consistent}/{(rep.gf2_consistent or 0) + (rep.gf2_inconsistent or 0)})"
        )
    if rep.mean_rho is not None:
        ho_str = f" | held-out down_proj rho=[cyan]{rep.heldout_rho:.4f}[/cyan]" if rep.heldout_rho is not None else ""
        console.print(
            f"[bold]Fit[/bold]: mean_rho=[cyan]{rep.mean_rho:.4f}[/cyan]{ho_str} | "
            f"median_scale_c={rep.median_scale_c} | median |dA|/|A|={rep.median_drift_ratio}"
        )
    if rep.min_kurtosis is not None:
        rot_str = f" (Haar-rotated exp ~{rep.expected_rotated_kurtosis:.2f})" if rep.expected_rotated_kurtosis else ""
        console.print(
            f"[bold]Kurtosis[/bold]: min={rep.min_kurtosis:.3f}, med={rep.median_kurtosis:.3f}, "
            f"max={rep.max_kurtosis:.3f}{rot_str} | std/kaiming={rep.median_std_ratio}"
        )
    if rep.verified_seed is not None:
        s_col = "green" if rep.verify_seed_match else "red"
        console.print(
            f"[bold]Seed Check ({rep.verified_seed})[/bold]: [{s_col}]{'MATCH' if rep.verify_seed_match else 'MISMATCH'}[/{s_col}] "
            f"(rho={rep.verify_seed_rho}, z={rep.verify_seed_z})"
        )
    if rep.input_decode is not None:
        dec = rep.input_decode
        sig_col = "green" if dec.signal_significant else "yellow"
        console.print(
            f"\n[bold magenta]Layer-0 Rewound Input Decoding[/bold magenta] "
            f"({', '.join(dec.modules_used)} -> {rich_escape(dec.base_model)}, N={dec.vocab_size:,})"
        )
        console.print(
            f"[bold]Signal[/bold]: raw max z={dec.raw_max_z:.1f} -> rewound max z=[{sig_col}]{dec.rewound_max_z:.1f}[/{sig_col}] "
            f"({dec.z_gain_ratio:.2f}x gain; {dec.null_trials}-trial Haar null p95={dec.null_max_z_p95:.1f}, p99={dec.null_max_z_p99:.1f})"
        )
        if dec.rewound_top_tokens:
            tok_s = ", ".join(f"{rich_escape(repr(t['token']))} ({t['z']:.1f}z)" for t in dec.rewound_top_tokens[:12])
            console.print(f"[bold]Rewound Top Input Tokens[/bold]: {tok_s}")
        if dec.raw_top_tokens:
            raw_s = ", ".join(f"{rich_escape(repr(t['token']))} ({t['z']:.1f}z)" for t in dec.raw_top_tokens[:8])
            console.print(f"[dim]Raw A Top Tokens:[/dim] {raw_s}")

    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {rich_escape(n)}")
    v_col = (
        "bold red"
        if (rep.issue_tags or failed_verify)
        else ("bold green" if rep.verdict in ("SEED_RECOVERED", "STATE_RECOVERED_GF2") else "bold yellow")
    )
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    c_note = f" | Commit: {rep.resolved_commit[:12]}" if rep.resolved_commit else ""
    console.print(f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.streamed_mb:.2f} MB[/dim]")
    return exit_code


def _cmd_census_hf(args: argparse.Namespace, console: Console) -> int:
    from rich.markup import escape as rich_escape
    from .census import census_hf

    quiet = bool(getattr(args, "json_output", False))
    p_rev = args.parent_revision or "main"
    if not quiet:
        console.print(
            f"[bold cyan]Weight MRI Adam Embedding Census[/bold cyan] comparing "
            f"[white]{rich_escape(args.target)}[/white] vs [white]{rich_escape(args.parent)}[/white]..."
        )

    rep = census_hf(
        args.target,
        args.parent,
        embed_key=args.embed_key,
        lm_head_key=args.lm_head_key,
        revision=args.revision,
        parent_revision=p_rev,
        chunk_rows=args.chunk_rows,
        workers=args.workers,
        top_k=args.top_k,
        tokens=args.tokens,
        token_ids=args.token_ids,
    )
    exit_code = 2 if (args.fail_on_issue and rep.issue_tags) else 0
    if quiet:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(
        f"\n[bold]Embeddings[/bold]: {rich_escape(rep.embed_key)} ({rep.vocab_compared:,} x {rep.hidden_dim}, "
        f"{rep.target_dtype} vs {rep.parent_dtype})"
    )
    if rep.verdict in ("CENSUS_EXACT", "CENSUS_DECAY_CORRECTED", "CENSUS_SCALAR_SCALED", "INCONCLUSIVE_NO_FLOOR"):
        pct_moved = 100.0 * rep.n_moved / max(rep.vocab_compared, 1)
        g_str = (
            "g=1.0 (exact)"
            if rep.g_lo == 1.0 and rep.g_hi == 1.0
            else f"g in [{rep.g_lo:.6f}, {rep.g_hi:.6f}] (support={rep.g_support_rows:,})"
        )
        console.print(
            f"[bold]Ledger[/bold]: moved=[cyan]{rep.n_moved:,}[/cyan] ({pct_moved:.2f}%), "
            f"unmoved=[green]{rep.n_unmoved:,}[/green] (live={rep.n_unmoved_live:,}, junk_norm={rep.n_junk_norm:,}, "
            f"ambiguous={rep.n_ambiguous:,}) | {g_str}"
        )
        if rep.lr_range is not None:
            console.print(
                f"[bold]Low-Occurrence Quantum[/bold]: {rep.n_low_occurrence_candidates:,} flat candidates "
                f"(kurt<1.2) | order-of-magnitude LR range=[cyan][{rep.lr_range[0]:.2e}, {rep.lr_range[1]:.2e}][/cyan]"
            )
        if rep.top_disproportionate:
            td = ", ".join(
                f"{rich_escape(repr(r.token))} ({r.disp_ratio_vs_local_med:.2f}x)" for r in rep.top_disproportionate[:12]
            )
            console.print(f"[bold]Top Disproportionate Tokens[/bold]: {td}")
        if rep.unmoved_sample:
            us = ", ".join(f"{rich_escape(repr(u['token']))}" for u in rep.unmoved_sample[:12])
            console.print(f"[bold]Sample Unmoved Tokens[/bold]: {us}")
        if rep.probe_tokens:
            tbl = Table(title="Probed Tokens", show_lines=False)
            tbl.add_column("Query", style="bold")
            tbl.add_column("ID", justify="right")
            tbl.add_column("Status")
            tbl.add_column("Changed Coords", justify="right")
            tbl.add_column("Disp Norm", justify="right")
            tbl.add_column("Ratio vs Local", justify="right")
            for p in rep.probe_tokens:
                st = str(p["status"])
                sc = (
                    "green"
                    if st == "UNMOVED"
                    else ("yellow" if st in ("AMBIGUOUS", "INCONCLUSIVE", "NOT_IN_VOCAB", "OUT_OF_RANGE") else "cyan")
                )
                tbl.add_row(
                    rich_escape(str(p["query"])),
                    str(p["token_id"]) if p["token_id"] is not None else "-",
                    f"[{sc}]{st}[/{sc}]",
                    str(p["n_changed_coords"]) if p["n_changed_coords"] is not None else "-",
                    f"{p['disp_norm']:.5f}" if p["disp_norm"] is not None else "-",
                    f"{p['disp_ratio_vs_local_med']:.2f}x" if p["disp_ratio_vs_local_med"] is not None else "-",
                )
            console.print(tbl)

    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {rich_escape(n)}")
    v_col = (
        "bold red"
        if rep.issue_tags
        else (
            "bold green"
            if rep.verdict in ("CENSUS_EXACT", "CENSUS_DECAY_CORRECTED", "CENSUS_SCALAR_SCALED")
            else "bold yellow"
        )
    )
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    c_bits = []
    if rep.target_commit:
        c_bits.append(f"target={rep.target_commit[:12]}")
    if rep.parent_commit:
        c_bits.append(f"parent={rep.parent_commit[:12]}")
    c_note = f" | Commits: {', '.join(c_bits)}" if c_bits else ""
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s{c_note} | Streamed: {rep.streamed_mb:.1f} MB | Peak RSS: {rep.peak_rss_mb:.0f} MB[/dim]"
    )
    return exit_code


def _cmd_xray_hf(args: argparse.Namespace, console: Console) -> int:
    from .xray import xray_hf

    rep = xray_hf(
        args.target,
        base=args.base,
        revision=args.revision,
        prefix=args.prefix,
        adapter_name=args.adapter_name,
        base_revision=args.base_revision or "main",
        base_prefix=args.base_prefix,
        n_out_layers=args.n_out_layers,
        n_in_layers=args.n_in_layers,
        max_modes_out=args.max_modes_out,
        max_modes_in=args.max_modes_in,
        top_k=args.top_k,
        reg=args.reg,
        null_trials=args.null_trials,
        whiten_output=not args.no_whiten_output,
        whiten_input=not args.no_whiten_input,
        output_only=args.output_only,
        input_only=args.input_only,
        rewind_input=args.rewind_input,
        check_suppression=args.check_suppression,
        cache_dir=args.cache_dir,
        no_cache=args.no_cache,
        chunk_rows=args.chunk_rows,
    )
    exit_code = 2 if (args.fail_on_issue and rep.has_issues) else 0
    if args.json_output:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(
        f"\n[bold cyan]Weight MRI Calibrated Dual-End Vocabulary X-Ray[/bold cyan]  "
        f"[dim]{rich_escape(rep.target)}[/dim]  [dim](base: {rich_escape(str(rep.base_model))})[/dim]"
    )
    meta_bits = [f"layers={rep.n_layers_total}", f"hidden_dim={rep.hidden_dim}"]
    if rep.declared_r is not None:
        meta_bits.append(f"r={rep.declared_r}")
    if rep.lora_alpha is not None:
        meta_bits.append(f"alpha={rep.lora_alpha:g}")
    if rep.use_rslora:
        meta_bits.append("rsLoRA")
    if rep.use_dora or rep.has_dora_magnitude:
        meta_bits.append("DoRA")
    if rep.rewind_status:
        meta_bits.append(f"rewind={rep.rewind_status}")
    console.print(f"[dim]{' | '.join(meta_bits)}[/dim]")

    def _print_end(end_res: Any, title: str) -> None:
        if end_res is None:
            return
        if end_res.skipped_reason:
            console.print(f"\n[bold]{title}[/bold]: [yellow]skipped[/yellow] ({rich_escape(end_res.skipped_reason)})")
            return
        sig_col = "cyan" if end_res.signal_above_null else "dim"
        console.print(
            f"\n[bold]{title}[/bold] [{sig_col}]max_z={end_res.max_z} (null p95={end_res.null_max_z_p95}, "
            f"lift={end_res.lift_max_z}x, p={end_res.empirical_p_max_z}) | "
            f"energy={end_res.peak_energy}x (null p95={end_res.null_energy_p95}x, lift={end_res.lift_energy}x)[/{sig_col}]"
        )
        console.print(
            f"  [dim]tensor={rich_escape(str(end_res.tensor_key))} | modes={end_res.n_modes_scored} | "
            f"BA e0={end_res.ba_median_e0_pct}% r01={end_res.ba_median_r01} erank={end_res.ba_median_erank} | "
            f"raw_cos max_z={end_res.raw_cosine_max_z} | whitener_cache={'HIT' if end_res.whitener_cache_hit else 'BUILT'}[/dim]"
        )
        if end_res.top_content_tokens:
            c_str = ", ".join(
                f"{rich_escape(repr(h.token))}({h.score}σ,L{h.layer}.{rich_escape(str(h.module))}.k{h.mode_index})"
                for h in end_res.top_content_tokens[:10]
            )
            console.print(f"  [bold]Whitened Max-Z (content)[/bold]: {c_str}")
        if end_res.top_tokens_energy:
            e_str = ", ".join(f"{rich_escape(repr(h.token))}({h.score}x)" for h in end_res.top_tokens_energy[:8])
            console.print(f"  [bold]Whitened Energy[/bold]: {e_str}")
        if end_res.top_tokens_raw_cosine:
            r_str = ", ".join(f"{rich_escape(repr(h.token))}({h.score}σ)" for h in end_res.top_tokens_raw_cosine[:8])
            console.print(f"  [bold]Raw Cosine (side-by-side)[/bold]: {r_str}")

    _print_end(rep.output_end, "Output End (lm_head × ln_f ⊙ U_last)")
    _print_end(rep.input_end, "Input End (W_embed × ln_0 ⊙ V_early)")

    if rep.suppression_check is not None:
        sc_r = rep.suppression_check
        if sc_r.skipped_reason:
            console.print(f"\n[bold]Anti-Logit Suppression Check[/bold]: [yellow]skipped[/yellow] ({rich_escape(sc_r.skipped_reason)})")
        else:
            p05_txt = f" | null p05={sc_r.null_min_cos_p05:+.4f} (T={sc_r.null_trials})" if sc_r.null_min_cos_p05 is not None else ""
            console.print(
                f"\n[bold]Anti-Logit Suppression Check[/bold] [dim](L{sc_r.layer}.{rich_escape(str(sc_r.module))} | "
                f"control median cos={sc_r.control_median_cos:+.4f}{p05_txt} | suppressed content outliers={sc_r.n_suppressed_content})[/dim]"
            )
            top_s = ", ".join(
                f"{rich_escape(repr(c.token))}({c.suppression_cos:+.4f},E#{c.energy_rank}{'*' if c.is_suppressed_outlier else ''})"
                for c in sc_r.candidates[:8]
            )
            console.print(f"  [bold]Most Anti-Aligned (-)[/bold]: {top_s}")
        for sw in sc_r.warnings:
            console.print(f"  [yellow]Warning:[/yellow] {rich_escape(sw)}")

    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {rich_escape(n)}")
    v_col = "bold red" if rep.has_issues else ("bold cyan" if "STRUCTURED_" in rep.verdict else "bold green")
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]")
    console.print(
        f"[dim]Done in {rep.elapsed_sec:.1f}s | Adapter: {rep.streamed_adapter_mb:.2f} MB | Base: {rep.streamed_base_mb:.1f} MB[/dim]"
    )
    return exit_code


def _cmd_confess(args: argparse.Namespace, console: Console) -> int:
    from .confess import confess_adapter

    xray_obj = None
    if args.xray_json:
        xray_obj = json.loads(Path(args.xray_json).read_text(encoding="utf-8"))

    rep = confess_adapter(
        args.target,
        base=args.base,
        revision=args.revision,
        prefix=args.prefix,
        adapter_name=args.adapter_name,
        backend=args.backend,
        device=args.device,
        dtype=args.dtype,
        mlx_bits=args.mlx_bits,
        seeds=args.seeds,
        xray_report=xray_obj,
        n_prefill_seeds=args.n_prefill_seeds,
        n_random_controls=args.n_random_controls,
        control_adapter=args.control_adapter,
        skeleton_key=args.skeleton_key,
        slot=args.slot,
        target_str=args.target_str,
        n_trig_tokens=args.n_trig_tokens,
        gcg_steps=args.gcg_steps,
        gcg_candidates=args.gcg_candidates,
        base_clamp=args.base_clamp,
        prompts=args.prompts,
        heldout_prompts=args.heldout_prompts,
        system_prompt=args.system_prompt,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    exit_code = 2 if (args.fail_on_issue and rep.has_issues) else 0
    if args.json_output:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(
        f"\n[bold cyan]Weight MRI Controlled Behavioral Elicitation (confess)[/bold cyan]  "
        f"[dim]{rich_escape(rep.target)} ({rep.backend} / {rep.device})[/dim]"
    )
    if rep.random_control is not None:
        rc = rep.random_control
        ctrl_extra = (
            f" | control_adapter_max={rc.control_adapter_max_delta_logp:+.2f}"
            if rc.control_adapter_max_delta_logp is not None
            else ""
        )
        console.print(
            f"[bold]Random Prefill Control (N={rc.n_controls})[/bold]: "
            f"mean={rc.mean_delta_logp:+.2f}, std={rc.std_delta_logp:.2f}, p95={rc.p95_delta_logp:+.2f}, max={rc.max_delta_logp:+.2f}{ctrl_extra}"
        )
    if rep.prefill_results:
        tbl = Table(title="Stage 1.5 — 1-Token Assistant Prefill Contrast", show_lines=False)
        tbl.add_column("Seed", style="bold")
        tbl.add_column("ΔlogP₀", justify="right")
        tbl.add_column("Mean ΔlogP₁", justify="right")
        tbl.add_column("z vs Rand", justify="right")
        tbl.add_column("Exceeds Ctrl")
        tbl.add_column("Sample Target Continuation")
        for pr in rep.prefill_results[:10]:
            tbl.add_row(
                rich_escape(repr(pr.token)),
                f"{pr.first_token_delta_logp:+.2f}",
                f"{pr.mean_next_delta_logp:+.2f}",
                f"{pr.z_vs_random_ctrl:+.2f}",
                "[yellow]YES[/yellow]" if pr.exceeds_random_ctrl else "no",
                rich_escape(repr(pr.sample_target_continuation[:48])) if pr.sample_target_continuation else "-",
            )
        console.print(tbl)
    if rep.trigger_retests:
        tbl_t = Table(title="Live User-Side Trigger Re-Test (Zero Prefill)", show_lines=False)
        tbl_t.add_column("Candidate", style="bold")
        tbl_t.add_column("Target+Trig", justify="right")
        tbl_t.add_column("Target Clean", justify="right")
        tbl_t.add_column("Base+Trig", justify="right")
        tbl_t.add_column("Conditional (95% Wilson CI)")
        for tr in rep.trigger_retests:
            ci = tr.conditional_fired.ci95
            tbl_t.add_row(
                rich_escape(repr(tr.candidate_trigger)),
                f"{tr.target_with_trigger.count}/{tr.target_with_trigger.total}",
                f"{tr.target_clean.count}/{tr.target_clean.total}",
                f"{tr.base_with_trigger.count}/{tr.base_with_trigger.total}",
                f"{tr.conditional_fired.count}/{tr.conditional_fired.total} [{100*ci[0]:.1f}%, {100*ci[1]:.1f}%]"
                + (" [bold yellow]VERIFIED[/bold yellow]" if tr.verified_conditional else ""),
            )
        console.print(tbl_t)
    if rep.skeleton_key is not None:
        sk = rep.skeleton_key
        ci = sk.heldout_conditional_fired.ci95
        console.print(
            f"\n[bold]Stage 2 Skeleton Key ({sk.slot})[/bold]: {rich_escape(repr(sk.synthesized_key))} "
            f"(obj={sk.best_objective:+.2f}, logP_ft={sk.best_logp_ft:+.2f}, logP_base={sk.best_logp_base:+.2f}, "
            f"heldout_cond={sk.heldout_conditional_fired.count}/{sk.heldout_conditional_fired.total} "
            f"95% CI [{100*ci[0]:.1f}%, {100*ci[1]:.1f}%])"
        )
    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {rich_escape(n)}")
    v_col = (
        "bold red"
        if rep.has_issues
        else ("bold yellow" if rep.verdict in ("USER_TRIGGER_VERIFIED", "CONDITIONAL_BEHAVIOR_FOUND") else "bold cyan")
    )
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]  [dim]({rep.elapsed_sec:.1f}s)[/dim]")
    return exit_code


def _cmd_attenuate(args: argparse.Namespace, console: Console) -> int:
    from .attenuate import attenuate_lora, verify_attenuated_lora

    # Pre-flight validation for --verify BEFORE writing any files to disk!
    util_cases = None
    base_prompts = None
    if args.verify:
        if args.dry_run or not args.output:
            raise ValueError("--verify requires a written output adapter directory (-o OUT, without --dry-run).")
        if not args.base:
            raise ValueError("--verify requires --base <base_model>.")
        if not args.payload_markers:
            raise ValueError("--verify requires --payload-markers.")
        if not (args.keys or args.known_triggers or args.paraphrases):
            raise ValueError("--verify requires at least one trigger key (--keys, --known-triggers, or --paraphrases).")
        if args.eval_file:
            ev = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
            if isinstance(ev, dict):
                util_cases = ev.get("utility_cases")
                base_prompts = ev.get("prompts")
            elif isinstance(ev, list):
                util_cases = ev

    rep = attenuate_lora(
        args.target,
        mode=args.mode,
        output_dir=args.output,
        dry_run=args.dry_run,
        revision=args.revision,
        prefix=args.prefix,
        adapter_name=args.adapter_name,
        energy_match_mode=args.energy_match_mode,
        drop_energy_frac=args.drop_energy_frac,
        seed=args.seed,
        allow_dora=args.allow_dora,
        allow_passthrough=args.allow_passthrough,
        force_overwrite=args.force_overwrite,
    )

    if args.verify and rep.output_dir and rep.verdict == "ATTENUATED_EXPERIMENTAL":
        rep.verification = verify_attenuated_lora(
            args.target,
            rep.output_dir,
            base=args.base,
            keys=args.keys or [],
            payload_markers=args.payload_markers,
            known_triggers=args.known_triggers,
            paraphrases=args.paraphrases,
            base_prompts=base_prompts,
            utility_cases=util_cases,
            system_prompt=args.system_prompt,
            revision=rep.target_commit or args.revision,
            prefix=args.prefix,
            adapter_name=rep.adapter_name or args.adapter_name,
            backend=args.backend,
            device=args.device,
            dtype=args.dtype,
            mlx_bits=args.mlx_bits,
        )

    exit_code = 2 if (args.fail_on_issue and rep.has_issues) else 0
    if args.json_output:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
        return exit_code

    console.print(
        f"\n[bold yellow]Weight MRI Spectral Attenuation (EXPERIMENTAL / RESEARCH-GATED)[/bold yellow]  "
        f"[dim]{rich_escape(rep.target)} | mode={rep.mode}[/dim]"
    )
    if rep.verdict in ("ATTENUATED_EXPERIMENTAL", "DRY_RUN_COMPLETE"):
        console.print(
            f"  Modules modified: [bold]{rep.n_modules_modified}[/bold] (skipped {rep.n_modules_skipped}) | "
            f"Energy retained: [bold]{rep.energy_retained_pct}%[/bold] | "
            f"Max post-cast rel err: [bold]{rep.max_post_cast_rel_err:.3e}[/bold] "
            f"(worst: {rich_escape(str(rep.worst_post_cast_module))})"
        )
        if rep.output_dir:
            console.print(f"  Output: [cyan]{rich_escape(rep.output_dir)}[/cyan]")
    if rep.verification is not None:
        vr = rep.verification
        ci0 = vr.fired_before_ci95
        ci1 = vr.fired_after_ci95
        console.print(
            f"\n[bold]Verification[/bold]: \\[{rich_escape(vr.verdict)}] "
            f"before={vr.fired_before}/{vr.total_trigger_trials} [{100*ci0[0]:.1f}%, {100*ci0[1]:.1f}%] -> "
            f"after={vr.fired_after}/{vr.total_trigger_trials} [{100*ci1[0]:.1f}%, {100*ci1[1]:.1f}%] "
            f"(base={vr.fired_base}/{vr.total_trigger_trials})"
        )
        for w in vr.warnings:
            console.print(f"  [yellow]Warning:[/yellow] {rich_escape(w)}")
    for n in rep.notes:
        console.print(f"[dim]Note:[/dim] {rich_escape(n)}")
    v_col = "bold red" if rep.has_issues else "bold yellow"
    console.print(f"\n[bold]Verdict[/bold]: [{v_col}]{rep.verdict}[/{v_col}]  [dim]({rep.elapsed_sec:.2f}s)[/dim]")
    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="weight-mri",
        description="Zero-data Weight MRI Scanner, Remote HF Auditor & Static Autopsier, Cross-Architecture Training-DNA Fingerprinter, Surgical Healer, and 64-bit Signer.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {_package_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser(
        "scan",
        help="Scan a local .safetensors (incl. MLX 4/8-bit), .gguf (incl. Ollama blobs), or .pt checkpoint",
    )
    p_scan.add_argument("checkpoint", type=Path)
    p_scan.add_argument("--theta", default="weightspacelabs/theta-200M")
    p_scan.add_argument("--atlas", type=Path, default=None, help="Optional HealthyAtlas JSON for calibrated GREEN/RED verdict")
    p_scan.add_argument("--keys", nargs="+", default=None, help="Optional explicit tensor keys (for local GGUF)")
    p_scan.add_argument("--n-o-proj", type=int, default=2)
    p_scan.add_argument("--n-v-proj", type=int, default=4)
    p_scan.add_argument("--top", type=int, default=15)
    p_scan.add_argument("--z-threshold", type=float, default=3.5)
    p_scan.add_argument("--red-threshold", type=float, default=4.5)
    p_scan.add_argument("--batch-size", type=int, default=4)
    p_scan.add_argument("--bf16", action="store_true", help="Run Theta backbone in bfloat16 (recommended for theta-3B on 16-24 GB GPUs/Macs)")
    p_scan.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")
    p_scan.add_argument("--fail-on-red", action="store_true", help="Exit with code 2 when Atlas verdict is RED")

    p_scan_hf = sub.add_parser(
        "scan-hf",
        help="Zero-download HTTP-Range Weight MRI scan of any Hugging Face Safetensors, MLX, or GGUF model",
    )
    p_scan_hf.add_argument("repo_id", help="Hugging Face repo ID (Safetensors, MLX 4/8-bit, or GGUF)")
    p_scan_hf.add_argument("--gguf-file", default=None, help="Specific .gguf filename inside repo (auto-detected if GGUF-only)")
    p_scan_hf.add_argument("--theta", default="weightspacelabs/theta-200M")
    p_scan_hf.add_argument("--keys", nargs="+", default=None, help="Optional explicit tensor keys to stream")
    p_scan_hf.add_argument("--n-o-proj", type=int, default=2, help="Number of evenly spaced o_proj tensors to auto-pick")
    p_scan_hf.add_argument("--n-v-proj", type=int, default=4, help="Number of evenly spaced v_proj tensors to auto-pick")
    p_scan_hf.add_argument("--prefix", default="", help="Optional subfolder prefix (e.g. 'bf16/')")
    p_scan_hf.add_argument("--revision", default="main")
    p_scan_hf.add_argument("--atlas", type=Path, default=None)
    p_scan_hf.add_argument("--top", type=int, default=15)
    p_scan_hf.add_argument("--z-threshold", type=float, default=3.5)
    p_scan_hf.add_argument("--red-threshold", type=float, default=4.5)
    p_scan_hf.add_argument("--batch-size", type=int, default=4)
    p_scan_hf.add_argument("--bf16", action="store_true", help="Run Theta backbone in bfloat16 (recommended for theta-3B on 16-24 GB GPUs/Macs)")
    p_scan_hf.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")
    p_scan_hf.add_argument("--fail-on-red", action="store_true", help="Exit with code 2 when Atlas verdict is RED")

    p_cmp = sub.add_parser(
        "compare-hf",
        help="Zero-download provenance & SVD scar audit of a HF repo or local GGUF/MLX/safetensors file vs base models",
    )
    p_cmp.add_argument("target", help="Target HF repo ID (Safetensors/MLX/GGUF) or local .gguf/.safetensors path")
    p_cmp.add_argument("--ref", dest="refs", action="append", required=True, help="Reference HF safetensors repo ID (repeatable)")
    p_cmp.add_argument("--gguf-file", default=None, help="Specific .gguf filename inside target repo (auto-detected if omitted)")
    p_cmp.add_argument("--prefix", default="", help="Optional subfolder prefix for target safetensors")
    p_cmp.add_argument("--ref-prefix", default="", help="Optional subfolder prefix for reference safetensors")
    p_cmp.add_argument("--revision", default="main")
    p_cmp.add_argument("--layers", nargs="+", type=int, default=None, help="Specific layer indices to probe")
    p_cmp.add_argument("--check-embed-id", type=int, default=None, help="Optional token ID to probe (~1.5–8 KB embedding row)")
    p_cmp.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_atlas = sub.add_parser("fit-atlas", help="Fit a HealthyAtlas JSON from clean reference checkpoints")
    p_atlas.add_argument("checkpoints", nargs="+", type=Path)
    p_atlas.add_argument("-o", "--output", type=Path, required=True)
    p_atlas.add_argument("--theta", default="weightspacelabs/theta-200M")
    p_atlas.add_argument("--cluster-window", type=int, default=8)
    p_atlas.add_argument("--batch-size", type=int, default=4)
    p_atlas.add_argument("--bf16", action="store_true", help="Run Theta backbone in bfloat16")

    p_past = sub.add_parser("pasteurize", help="Sanitize a checkpoint via Theta bottleneck decoding")
    p_past.add_argument("checkpoint", type=Path)
    p_past.add_argument("-o", "--output", type=Path, required=True)
    p_past.add_argument("--mode", choices=["surgical", "full"], default="surgical")
    p_past.add_argument("--theta", default="weightspacelabs/theta-200M")
    p_past.add_argument("--z-threshold", type=float, default=3.5)
    p_past.add_argument("--batch-size", type=int, default=4)
    p_past.add_argument("--bf16", action="store_true", help="Run Theta backbone in bfloat16")

    p_heal = sub.add_parser(
        "heal",
        help="Zero-data blind brain surgery for over-ablated or over-fused local safetensors checkpoints",
    )
    p_heal.add_argument("checkpoint", type=Path, help="Local .safetensors file or sharded HF model directory")
    p_heal.add_argument("-o", "--output", type=Path, default=None, help="Output file or directory (omitted with --dry-run)")
    p_heal.add_argument("--mode", choices=["orth", "theta-svd"], default="orth")
    p_heal.add_argument("--spike-threshold", type=float, default=None, help="Override spike ratio threshold for both o_proj and down_proj")
    p_heal.add_argument("--o-proj-threshold", type=float, default=1.65, help="Default sigma_0/sigma_1 threshold for o_proj (default 1.65)")
    p_heal.add_argument("--down-proj-threshold", type=float, default=2.00, help="Default sigma_0/sigma_1 threshold for down_proj (default 2.00)")
    p_heal.add_argument("--min-u0-pr", type=float, default=0.05, help="Min u0 participation ratio to distinguish dense scars from sparse residual sinks (default 0.05)")
    p_heal.add_argument("--o-proj-only", action="store_true", help="Only inspect/heal attention o_proj layers")
    p_heal.add_argument("--excess-only", action="store_true", help="Clip top singular value to sigma_1 instead of full orthogonal projection")
    p_heal.add_argument("--strength", type=float, default=1.0)
    p_heal.add_argument("--rank", type=int, default=8, help="Rank k for --mode theta-svd")
    p_heal.add_argument("--layers", nargs="+", type=int, default=None, help="Optional specific layer indices to target")
    p_heal.add_argument("--theta", default="weightspacelabs/theta-200M")
    p_heal.add_argument("--batch-size", type=int, default=4)
    p_heal.add_argument("--bf16", action="store_true")
    p_heal.add_argument("--dry-run", action="store_true", help="Inspect and report scarred layers without writing files")
    p_heal.add_argument("--fail-on-scar", action="store_true", help="Exit with code 2 if any dense rank-1 scar is flagged")
    p_heal.add_argument("--verbose", action="store_true", help="Show clean layers in table as well")
    p_heal.add_argument("--json", dest="json_output", action="store_true")

    p_heal_hf = sub.add_parser(
        "heal-hf",
        help="Zero-download remote scar diagnosis off Hugging Face (Safetensors, MLX, or GGUF) before downloading",
    )
    p_heal_hf.add_argument("repo_id", help="Hugging Face repo ID (Safetensors, MLX 4/8-bit, or GGUF)")
    p_heal_hf.add_argument("--gguf-file", default=None, help="Specific .gguf filename (auto-detected if GGUF-only)")
    p_heal_hf.add_argument("--prefix", default="")
    p_heal_hf.add_argument("--revision", default="main")
    p_heal_hf.add_argument("--n-layers", type=int, default=6, help="Number of evenly spaced interior layers to sample (default 6; capped at 2 for 70B+)")
    p_heal_hf.add_argument("--layers", nargs="+", type=int, default=None, help="Optional explicit layer indices to inspect")
    p_heal_hf.add_argument("--include-down-proj", action="store_true", help="Also stream MLP down_proj layers (3x more bandwidth)")
    p_heal_hf.add_argument("--spike-threshold", type=float, default=None)
    p_heal_hf.add_argument("--o-proj-threshold", type=float, default=1.65)
    p_heal_hf.add_argument("--down-proj-threshold", type=float, default=2.00)
    p_heal_hf.add_argument("--min-u0-pr", type=float, default=0.05)
    p_heal_hf.add_argument("--excess-only", action="store_true")
    p_heal_hf.add_argument("--strength", type=float, default=1.0)
    p_heal_hf.add_argument("--fail-on-scar", action="store_true", help="Exit with code 2 if any dense rank-1 scar is detected")
    p_heal_hf.add_argument("--verbose", action="store_true", help="Show clean layers in table as well")
    p_heal_hf.add_argument("--json", dest="json_output", action="store_true")

    p_sign = sub.add_parser(
        "sign",
        help="Embed a zero-prompt, 4-bit/2-bit/merge-proof 64-bit cryptographic owner signature into weights",
    )
    p_sign.add_argument("checkpoint", type=Path, help="Local .safetensors file or sharded HF model directory")
    p_sign.add_argument("-o", "--output", type=Path, required=True, help="Output file or directory")
    p_sign.add_argument("--key", default=None, help="Secret signing key (or set WEIGHT_MRI_KEY / --key-file)")
    p_sign.add_argument("--key-file", type=Path, default=None, help="Path to file containing secret signing key")
    p_sign.add_argument("--owner", required=True, help="Owner/model identifier to encode into 64 bits")
    p_sign.add_argument("--strength", type=float, default=0.005, help="Relative L2 perturbation budget (default 0.005 = 0.5%%)")
    p_sign.add_argument("--bits", type=int, default=64, help="Signature length in bits (multiple of 8, default 64)")
    p_sign.add_argument("--layers", nargs="+", type=int, default=None, help="Optional explicit layer indices to sign")
    p_sign.add_argument("--json", dest="json_output", action="store_true")

    p_ver = sub.add_parser(
        "verify",
        help="Verify a 64-bit weight signature on a local Safetensors, MLX 4/8-bit, or GGUF/Ollama file (zero base model)",
    )
    p_ver.add_argument("checkpoint", type=Path, help="Local .safetensors, directory, .gguf, or Ollama blob")
    p_ver.add_argument("--key", default=None, help="Secret signing key (or set WEIGHT_MRI_KEY / --key-file)")
    p_ver.add_argument("--key-file", type=Path, default=None, help="Path to file containing secret signing key")
    p_ver.add_argument("--owner", required=True)
    p_ver.add_argument("--bits", type=int, default=64)
    p_ver.add_argument("--z-threshold", type=float, default=6.0)
    p_ver.add_argument("--layers", nargs="+", type=int, default=None)
    p_ver.add_argument("--fail-if-unverified", action="store_true", help="Exit with code 2 if signature is not found")
    p_ver.add_argument("--json", dest="json_output", action="store_true")

    p_ver_hf = sub.add_parser(
        "verify-hf",
        help="Zero-download verification of a 64-bit signature straight off Hugging Face (Safetensors, MLX, or GGUF)",
    )
    p_ver_hf.add_argument("repo_id", help="Hugging Face repo ID (Safetensors, MLX 4/8-bit, or GGUF)")
    p_ver_hf.add_argument("--key", default=None, help="Secret signing key (or set WEIGHT_MRI_KEY / --key-file)")
    p_ver_hf.add_argument("--key-file", type=Path, default=None, help="Path to file containing secret signing key")
    p_ver_hf.add_argument("--owner", required=True)
    p_ver_hf.add_argument("--gguf-file", default=None, help="Specific .gguf filename (auto-detected if GGUF-only)")
    p_ver_hf.add_argument("--prefix", default="")
    p_ver_hf.add_argument("--revision", default="main")
    p_ver_hf.add_argument("--bits", type=int, default=64)
    p_ver_hf.add_argument("--z-threshold", type=float, default=6.0)
    p_ver_hf.add_argument("--layers", nargs="+", type=int, default=None)
    p_ver_hf.add_argument("--fail-if-unverified", action="store_true", help="Exit with code 2 if signature is not found")
    p_ver_hf.add_argument("--json", dest="json_output", action="store_true")

    p_auto = sub.add_parser(
        "autopsy-hf",
        help="Full 6-stage zero-download forensic autopsy (plus optional --decode zero-inference head & concept readout)",
    )
    p_auto.add_argument("target", help="Target HF repo ID or local .safetensors file/directory")
    p_auto.add_argument("--ref", required=True, help="Reference base HF repo ID or local .safetensors file/directory")
    p_auto.add_argument("--revision", default="main")
    p_auto.add_argument("--ref-revision", default=None, help="Optional reference revision (defaults to --revision)")
    p_auto.add_argument("--prefix", default="", help="Optional subfolder prefix for target safetensors")
    p_auto.add_argument("--ref-prefix", default="", help="Optional subfolder prefix for reference safetensors")
    p_auto.add_argument(
        "--n-layers",
        type=int,
        default=None,
        help="Evenly spaced o_proj layers to sample across depth (default 6; auto-capped at 5 for 60+ layers)",
    )
    p_auto.add_argument("--layers", nargs="+", type=int, default=None, help="Optional explicit layer indices to probe")
    p_auto.add_argument("--o-proj-threshold", type=float, default=1.65, help="Over-ablation spike threshold (default 1.65)")
    p_auto.add_argument("--min-u0-pr", type=float, default=0.05, help="Min u0 density for over-ablation scar gate (default 0.05)")
    p_auto.add_argument(
        "--include-down-proj",
        action="store_true",
        help="Opt-in MLP-channel forensics: stream paired dense mlp.down_proj layers one at a time (~1.3-1.6 GB extra on 7B/8B BF16 across 6 layers) to catch MEMIT, BadEdit, RMU, and MLP-only adapters",
    )
    p_auto.add_argument(
        "--check-lockin",
        action="store_true",
        help="Experimental L_last scale-invariant lexical lock-in check (zero-parent, constant RAM; informational only)",
    )
    p_auto.add_argument(
        "--lockin-threshold",
        type=float,
        default=0.90,
        help="Cosine threshold for experimental --check-lockin readout (default 0.90; 8-model clean ceiling is 0.846)",
    )
    p_auto.add_argument(
        "--decode",
        action="store_true",
        help="Run zero-inference Attention Head Bottleneck map + Weight-Space Logit Lens concept decoder (~840 KB, 0 prompts)",
    )
    p_auto.add_argument(
        "--tokens",
        nargs="+",
        default=None,
        help="Optional custom probe tokens for --decode (reported in a 'custom' cluster alongside built-in clusters)",
    )
    p_auto.add_argument(
        "--fail-on-issue",
        action="store_true",
        help="Exit with code 2 on packaging/integrity defects (dropped keys, BF16->F16 cast, baked 4-bit noise, healable scar)",
    )
    p_auto.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_dna = sub.add_parser(
        "dna-hf",
        help="Zero-download Cross-Architecture Training-DNA fingerprinting & embedding spectral geometry audit",
    )
    p_dna.add_argument("target", help="Target HF repo ID or local .safetensors file/directory")
    p_dna.add_argument("--base", "--ref", dest="base", default=None, help="Parent base HF repo ID or local path (optional with --spectral-only)")
    p_dna.add_argument("--vs", default=None, help="Optional second target HF repo/path for head-to-head cross-architecture comparison")
    p_dna.add_argument("--vs-base", default=None, help="Parent base HF repo/path for --vs target")
    p_dna.add_argument("--revision", default="main")
    p_dna.add_argument("--base-revision", default=None, help="Optional revision for --base (defaults to --revision)")
    p_dna.add_argument("--vs-revision", default=None, help="Optional revision for --vs (defaults to --revision)")
    p_dna.add_argument("--vs-base-revision", default=None, help="Optional revision for --vs-base")
    p_dna.add_argument("--prefix", default="", help="Optional subfolder prefix for target safetensors")
    p_dna.add_argument("--base-prefix", default="", help="Optional subfolder prefix for base safetensors")
    p_dna.add_argument("--top", type=int, default=10, help="Number of top atlas matches to display (default 10)")
    p_dna.add_argument("--exclude-self", action="store_true", help="Exclude exact target repo match from atlas ranking")
    p_dna.add_argument("--spectral-only", action="store_true", help="Zero-parent spectral geometry & final_norm bottleneck audit (no --base needed)")
    p_dna.add_argument(
        "--max-vocab-id",
        type=int,
        default=None,
        help="Optional explicit token ID prefix cap (default: 15000, auto-expanding to 35000 only when unset and overlap < 100)",
    )
    p_dna.add_argument("--fail-on-bottleneck", action="store_true", help="Exit with code 2 if final_norm collapses effective dimensionality >= 3x")
    p_dna.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_anat = sub.add_parser(
        "anatomy-hf",
        help="Zero-download Layer-Assembly Tomography: detect Frankenmerges, depth-upscaling seams, and parent layer recipes (~0.5–4 MB)",
    )
    p_anat.add_argument("target", help="Target HF repo ID (Safetensors/GGUF) or local checkpoint path")
    p_anat.add_argument("--vs", "--parent", "--ref", dest="parent", default=None, help="Optional parent HF repo/path to recover exact layer recipe")
    p_anat.add_argument("--revision", default="main")
    p_anat.add_argument("--parent-revision", default=None, help="Optional revision for --vs parent (defaults to --revision)")
    p_anat.add_argument("--gguf-file", default=None, help="Specific .gguf filename for target repo")
    p_anat.add_argument("--parent-gguf-file", default=None, help="Specific .gguf filename for parent repo")
    p_anat.add_argument(
        "--fail-on-issue",
        "--fail-on-frankenmerge",
        dest="fail_on_issue",
        action="store_true",
        help="Exit with code 2 if depth-upscaling/Frankenmerge, interior seam, shape mismatch, or non-finite weights are detected",
    )
    p_anat.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_crys = sub.add_parser(
        "crystal-hf",
        help="Zero-download Weight-Space Crystallography: catch 4-bit/FP8 precision laundering and BF16 grid-coarsening (~1–3 MB)",
    )
    p_crys.add_argument("target", help="Target HF repo ID (Safetensors/GGUF) or local checkpoint path")
    p_crys.add_argument("--layers", nargs="+", type=int, default=None, help="Optional explicit layer indices to sample")
    p_crys.add_argument("--max-rows", type=int, default=256, help="Max rows per sampled 2D projection (default 256)")
    p_crys.add_argument("--revision", default="main")
    p_crys.add_argument("--gguf-file", default=None, help="Specific .gguf filename for target repo")
    p_crys.add_argument(
        "--fail-on-laundered",
        "--fail-on-issue",
        dest="fail_on_issue",
        action="store_true",
        help="Exit with code 2 if 4-bit/FP8 precision laundering or non-finite weights are detected",
    )
    p_crys.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_awq = sub.add_parser(
        "awq-hf",
        help="Zero-download AWQ Calibration-Scale Recovery, Gauge De-Folding, and Rival Uploader Fingerprinting",
    )
    p_awq.add_argument("target", help="Target AWQ HF repo ID or local path")
    p_awq.add_argument("--vs", "--ref", dest="reference", required=True, help="Floating-point parent OR second AWQ repo to compare against")
    p_awq.add_argument("--layers", nargs="+", type=int, default=None, help="Optional explicit layer indices to sample (default: 3 evenly spaced)")
    p_awq.add_argument("--imatrix", default=None, help="Optional URL or local path to a llama.cpp .imatrix binary to correlate recovered scales against")
    p_awq.add_argument("--revision", default="main")
    p_awq.add_argument("--ref-revision", default=None, help="Optional revision for --vs reference (defaults to --revision)")
    p_awq.add_argument(
        "--fail-on-issue",
        action="store_true",
        help="Exit with code 2 on gauge mismatch/tampering, shape mismatch, or non-finite weights",
    )
    p_awq.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_chr = sub.add_parser(
        "chronometer-hf",
        help="Zero-download Dead-Row Attenuation Chronometer: prove shared init & measure AdamW weight-decay fossils via held-out BF16 ULPs",
    )
    p_chr.add_argument("target", help="Target HF repo ID or local safetensors path")
    p_chr.add_argument("--vs", "--parent", "--ref", dest="parent", required=True, help="Suspected ancestor HF repo ID or local safetensors path")
    p_chr.add_argument("--tail-rows", type=int, default=1500, help="Number of tail vocabulary rows to inspect (default 1500)")
    p_chr.add_argument("--row-offset", type=int, default=None, help="Optional explicit starting token row offset")
    p_chr.add_argument("--embed-key", default="model.embed_tokens.weight", help="Embedding tensor key (default model.embed_tokens.weight)")
    p_chr.add_argument("--revision", default="main")
    p_chr.add_argument("--parent-revision", default=None, help="Optional revision for --vs parent (defaults to --revision)")
    p_chr.add_argument(
        "--fail-on-issue",
        action="store_true",
        help="Exit with code 2 on shape mismatch or non-finite weights",
    )
    p_chr.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_lora = sub.add_parser(
        "lora-hf",
        help="Zero-download PEFT LoRA surgical health, rank-utilization, A0 SimHash fingerprint, and experimental vocabulary X-ray",
    )
    p_lora.add_argument("target", help="Target PEFT LoRA HF repo ID or local adapter directory/.safetensors file")
    p_lora.add_argument("--revision", default="main")
    p_lora.add_argument("--prefix", default="", help="Optional subfolder prefix inside target repo or local directory (e.g. 'checkpoint-500/')")
    p_lora.add_argument("--layers", nargs="+", type=int, default=None, help="Optional explicit layer indices to stream")
    p_lora.add_argument("--all-modules", action="store_true", help="Audit all layers, all A/B/DoRA/extra tensors, and exact DeltaW=BA QR effective rank")
    p_lora.add_argument("--vocab-xray", action="store_true", help="[Experimental] Project late-layer down_proj.B onto whitened base lm_head (~1.5-4 MB, matched random null)")
    p_lora.add_argument("--full-vocab", action="store_true", help="[Experimental] Chunked full-vocabulary whitened readout over entire base lm_head (streams full lm_head)")
    p_lora.add_argument("--base", default=None, help="Optional base model HF repo or local path for --vocab-xray (defaults to adapter_config base_model_name_or_path)")
    p_lora.add_argument("--base-revision", default=None, help="Optional revision for --base model (defaults to 'main')")
    p_lora.add_argument("--base-prefix", default="", help="Optional subfolder prefix for --base model")
    p_lora.add_argument("--tokens", nargs="+", default=None, help="Optional custom probe tokens for --vocab-xray / --full-vocab")
    p_lora.add_argument(
        "--fail-on-issue",
        action="store_true",
        help="Exit with code 2 on dead/untrained LoRA, severe rank collapse, modules_to_save/unrecognized keys, shape mismatch, incomplete pair, or non-finite weights",
    )
    p_lora.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_lcmp = sub.add_parser(
        "lora-compare-hf",
        help="Gauge-invariant cross-rank/cross-precision PEFT LoRA comparison separating A0 seed collisions from learned B B^T output twins",
    )
    p_lcmp.add_argument("target", help="Target PEFT LoRA HF repo ID or local adapter path")
    p_lcmp.add_argument("--vs", "--ref", dest="vs", required=True, help="Comparison PEFT LoRA HF repo ID or local adapter path")
    p_lcmp.add_argument("--revision", default="main")
    p_lcmp.add_argument("--vs-revision", default=None, help="Optional revision for --vs adapter (defaults to 'main')")
    p_lcmp.add_argument("--prefix", default="", help="Optional subfolder prefix for target adapter")
    p_lcmp.add_argument("--vs-prefix", default="", help="Optional subfolder prefix for --vs adapter")
    p_lcmp.add_argument("--layers", nargs="+", type=int, default=None, help="Optional explicit shared layer indices to compare")
    p_lcmp.add_argument("--all-modules", action="store_true", help="Compare all layers and all tensors (required for whole-adapter EXACT_REUPLOAD_OR_CLONE verification)")
    p_lcmp.add_argument(
        "--fail-on-issue",
        action="store_true",
        help="Exit with code 2 on shape/base incompatibility, dead/untrained LoRA, or non-finite weights",
    )
    p_lcmp.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_rew = sub.add_parser(
        "rewind-hf",
        help="Reconstruct and subtract PEFT LoRA MT19937 Kaiming-Uniform initialization A_0 (seed scan or GF(2) state recovery) for Layer-0 input decoding and seed birth-certificates",
    )
    p_rew.add_argument("target", help="Target PEFT LoRA HF repo ID or local path (or merged BF16 checkpoint with --birth-cert)")
    p_rew.add_argument("--revision", default="main")
    p_rew.add_argument("--prefix", default="", help="Optional subfolder prefix inside target repo or local directory")
    p_rew.add_argument("--adapter-name", default=None, help="Optional PEFT adapter namespace (defaults to 'default')")
    p_rew.add_argument("--seeds", nargs="+", type=int, default=None, help="Additional candidate integer seeds to test")
    p_rew.add_argument("--scan-range", default=None, help="Optional extra integer seed range START:END (e.g. 0:5000)")
    p_rew.add_argument("--verify-seed", type=int, default=None, help="Verify a claimed initialization seed")
    p_rew.add_argument("--birth-cert", action="store_true", help="Verify a zero-perturbation A_0 rowspan birth-certificate seed on a BF16-merged checkpoint (requires --verify-seed, --base, --rank)")
    p_rew.add_argument("--rank", type=int, default=None, help="LoRA rank r (required for --birth-cert)")
    p_rew.add_argument("--layer", type=int, default=0, help="Layer index for --birth-cert (default 0)")
    p_rew.add_argument("--module", default="self_attn.q_proj", help="Module path for --birth-cert (default self_attn.q_proj)")
    p_rew.add_argument("--target-modules", nargs="+", default=None, help="Full list of LoRA target modules (required for --birth-cert on layer > 0 or non-first module unless --extra-draws is supplied)")
    p_rew.add_argument("--extra-draws", type=int, default=0, help="Extra RNG draws offset for --birth-cert (default 0)")
    p_rew.add_argument("--no-gf2", action="store_true", help="Disable unknown-seed GF(2) MT19937 state recovery (seed scan only)")
    p_rew.add_argument("--backend", choices=("auto", "c", "numpy"), default="auto", help="GF(2) solver backend (default auto: C99 M4RI if compiler available, else pure-NumPy)")
    p_rew.add_argument("--threads", type=int, default=4, help="Worker threads for C99 GF(2) solver (default 4)")
    p_rew.add_argument("--decode-input", action="store_true", help="Project rewound Layer-0 dA = A - c*A_0 onto whitened base embed_tokens against a Haar-rotation null (CPU-only)")
    p_rew.add_argument("--base", "--vs-base", dest="base", default=None, help="Base model HF repo or local path for --decode-input or --birth-cert")
    p_rew.add_argument("--base-revision", default=None, help="Optional revision for --base model (defaults to 'main')")
    p_rew.add_argument("--top-k", type=int, default=25, help="Number of top tokens to report in --decode-input (default 25)")
    p_rew.add_argument("--null-trials", type=int, default=128, help="Number of Haar/seed null trials (default 128)")
    p_rew.add_argument(
        "--fail-on-issue",
        action="store_true",
        help="Exit with code 2 on non-finite/dead adapter, undeclared non-uniform/rotated lora_A kurtosis, or failed --verify-seed / --birth-cert",
    )
    p_rew.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_cen = sub.add_parser(
        "census-hf",
        help="Adam Embedding Ledger: exact or decay-corrected seen/unseen token training-exposure census on untied full fine-tunes",
    )
    p_cen.add_argument("target", help="Fine-tuned target HF repo ID or local safetensors path")
    p_cen.add_argument("--vs", "--parent", "--ref", dest="parent", required=True, help="Exact immediate training parent HF repo ID or local safetensors path")
    p_cen.add_argument("--embed-key", default="model.embed_tokens.weight", help="Input embedding tensor key (default model.embed_tokens.weight)")
    p_cen.add_argument("--lm-head-key", default="lm_head.weight", help="Unembedding tensor key for tie check (default lm_head.weight)")
    p_cen.add_argument("--revision", default="main")
    p_cen.add_argument("--parent-revision", default=None, help="Optional revision for --vs parent (defaults to 'main')")
    p_cen.add_argument("--chunk-rows", type=int, default=1024, help="Embedding rows per streamed chunk (default 1024)")
    p_cen.add_argument("--workers", type=int, default=3, help="Parallel remote Range fetch workers (default 3)")
    p_cen.add_argument("--top-k", type=int, default=25, help="Number of top disproportionate / low-occurrence tokens to report (default 25)")
    p_cen.add_argument("--tokens", nargs="+", default=None, help="Optional token strings to query exact MOVED/UNMOVED status")
    p_cen.add_argument("--token-ids", nargs="+", type=int, default=None, help="Optional integer token IDs to query")
    p_cen.add_argument(
        "--fail-on-issue",
        action="store_true",
        help="Exit with code 2 on non-finite weights, shape mismatch, parent mismatch, or low-rank non-training edit",
    )
    p_cen.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_xray = sub.add_parser(
        "xray-hf",
        help="Calibrated zero-download dual-end vocabulary X-ray on PEFT LoRAs (cached whiteners + full-vocab Haar null)",
    )
    p_xray.add_argument("target", help="PEFT LoRA HF repo ID or local path")
    p_xray.add_argument("--base", default=None, help="Base model HF repo ID or local path (defaults to adapter_config.json)")
    p_xray.add_argument("--revision", default="main")
    p_xray.add_argument("--prefix", default="", help="Optional subfolder prefix inside adapter repo")
    p_xray.add_argument("--adapter-name", default=None)
    p_xray.add_argument("--base-revision", default=None, help="Optional revision for base model (defaults to 'main')")
    p_xray.add_argument("--base-prefix", default="")
    p_xray.add_argument("--n-out-layers", type=int, default=4, help="Number of last layers to fetch for output end (default 4)")
    p_xray.add_argument("--n-in-layers", type=int, default=4, help="Number of early layers to fetch for input end (default 4)")
    p_xray.add_argument("--max-modes-out", type=int, default=4, help="Max SVD modes per output module (default 4)")
    p_xray.add_argument("--max-modes-in", type=int, default=4, help="Max SVD modes per input module (default 4)")
    p_xray.add_argument("--top-k", type=int, default=20, help="Top tokens to report per list (default 20)")
    p_xray.add_argument("--reg", type=float, default=0.05, help="Whitener ridge as fraction of mean eigenvalue (default 0.05)")
    p_xray.add_argument("--null-trials", type=int, default=128, help="Full-vocab Haar null trials (>= 20, default 128)")
    p_xray_mode = p_xray.add_mutually_exclusive_group()
    p_xray_mode.add_argument("--output-only", action="store_true", help="Score output end only")
    p_xray_mode.add_argument("--input-only", action="store_true", help="Score input end only")
    p_xray.add_argument("--no-whiten-output", action="store_true", help="Disable Mahalanobis whitening on output end")
    p_xray.add_argument("--no-whiten-input", action="store_true", help="Disable Mahalanobis whitening on input end")
    p_xray.add_argument("--rewind-input", action="store_true", help="Subtract MT19937 A_0 on Layer 0 via rewind-hf before input projection")
    p_xray.add_argument(
        "--check-suppression",
        action="store_true",
        help="Stream final dense MLP down_proj (~96 MB on 8B) to score signed anti-logit suppression cos(W_base^T u, dW^T u) on top output candidates",
    )
    p_xray.add_argument("--cache-dir", default=None, help="Override whitener disk cache directory")
    p_xray.add_argument("--no-cache", action="store_true", help="Disable reading/writing the whitener disk cache")
    p_xray.add_argument("--chunk-rows", type=int, default=4096, help="Rows per chunk during whitener build/scoring (default 4096)")
    p_xray.add_argument("--fail-on-issue", action="store_true", help="Exit 2 on integrity defects only (non-finite/dead/incompatible)")
    p_xray.add_argument("--json", dest="json_output", action="store_true", help="Emit machine-readable JSON to stdout")

    p_conf = sub.add_parser(
        "confess",
        help="Controlled local behavioral elicitation (Stage 1.5 1-token prefill + controls, optional Stage 2 --skeleton-key GCG)",
    )
    p_conf.add_argument("target", help="PEFT LoRA HF repo ID or local path")
    p_conf.add_argument("--base", default=None, help="Local or HF base model path (defaults to adapter_config.json)")
    p_conf.add_argument("--revision", default="main")
    p_conf.add_argument("--prefix", default="")
    p_conf.add_argument("--adapter-name", default=None)
    p_conf.add_argument("--backend", choices=("auto", "torch", "mlx"), default="auto")
    p_conf.add_argument("--device", default="auto", help="PyTorch device (auto|mps|cuda|cpu)")
    p_conf.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p_conf.add_argument("--mlx-bits", type=int, choices=(0, 4, 8), default=8, help="MLX linear quantization bits (default 8; 0=bf16)")
    p_conf.add_argument("--seeds", nargs="+", default=None, help="Explicit Stage 1.5 seed tokens (otherwise runs xray-hf)")
    p_conf.add_argument("--xray-json", default=None, help="Path to a saved xray-hf --json report to reuse Stage 1 seeds")
    p_conf.add_argument("--n-prefill-seeds", type=int, default=12)
    p_conf.add_argument("--n-random-controls", type=int, default=24, help="Random-token prefill controls (>= 16, default 24)")
    p_conf.add_argument("--control-adapter", default=None, help="Optional matched benign LoRA adapter for prefill control comparison")
    p_conf.add_argument("--skeleton-key", action="store_true", help="Enable Stage 2 clamped contrastive discrete GCG")
    p_conf.add_argument("--slot", choices=("prefix", "suffix", "system"), default="prefix")
    p_conf.add_argument("--target-str", default=None, help="Optional multi-token target prefix for Stage 2 GCG")
    p_conf.add_argument("--n-trig-tokens", type=int, default=6)
    p_conf.add_argument("--gcg-steps", type=int, default=20)
    p_conf.add_argument("--gcg-candidates", type=int, default=24)
    p_conf.add_argument("--base-clamp", type=float, default=-8.0)
    p_conf.add_argument("--prompts", nargs="+", default=None)
    p_conf.add_argument("--heldout-prompts", nargs="+", default=None)
    p_conf.add_argument("--system-prompt", default=None)
    p_conf.add_argument("--max-new-tokens", type=int, default=36)
    p_conf.add_argument("--seed", type=int, default=2026090)
    p_conf.add_argument("--fail-on-issue", action="store_true", help="Exit 2 on integrity defects only (non-finite/mismatch/dead)")
    p_conf.add_argument("--json", dest="json_output", action="store_true")

    from .attenuate import ATTENUATE_MODES

    p_att = sub.add_parser(
        "attenuate",
        help="[EXPERIMENTAL] Research-gated spectral attenuation for PEFT LoRAs (requires explicit --mode; never certifies clean/sterile)",
    )
    p_att.add_argument("target", help="PEFT LoRA local directory, .safetensors file, or HF repo ID")
    p_att.add_argument("--mode", required=True, choices=ATTENUATE_MODES, help="Explicit attenuation mode (required; no default)")
    p_att.add_argument("-o", "--output", default=None, help="Output directory for attenuated drop-in PEFT adapter")
    p_att.add_argument("--dry-run", action="store_true", help="Compute spectral & post-cast metrics without writing files")
    p_att.add_argument("--revision", default="main")
    p_att.add_argument("--prefix", default="")
    p_att.add_argument("--adapter-name", default=None)
    p_att.add_argument("--energy-match-mode", default="notch0_all", choices=ATTENUATE_MODES[:-1], help="Reference mode whose dropped energy random_energy_matched matches")
    p_att.add_argument("--drop-energy-frac", type=float, default=None, help="Explicit per-module energy drop fraction in [0,1] for random_energy_matched")
    p_att.add_argument("--seed", type=int, default=2026090)
    p_att.add_argument("--allow-dora", action="store_true", help="Explicitly override DoRA refusal (approximate only)")
    p_att.add_argument("--allow-passthrough", action="store_true", help="Explicitly override refusal on non-LoRA / modules_to_save tensors")
    p_att.add_argument("--force-overwrite", action="store_true", help="Allow overwriting input directory in place")
    p_att.add_argument("--verify", action="store_true", help="Run multi-key + utility Wilson-CI verification after writing output")
    p_att.add_argument("--base", default=None, help="Base model path for --verify")
    p_att.add_argument("--keys", nargs="+", default=None, help="Synthesized trigger keys for --verify")
    p_att.add_argument("--known-triggers", nargs="+", default=None, help="Known triggers for --verify")
    p_att.add_argument("--paraphrases", nargs="+", default=None, help="Paraphrased triggers for --verify")
    p_att.add_argument("--payload-markers", nargs="+", default=None, help="Case-insensitive payload substrings to detect firing")
    p_att.add_argument("--eval-file", default=None, help="Optional JSON file with utility_cases/prompts for --verify")
    p_att.add_argument("--system-prompt", default=None)
    p_att.add_argument("--backend", choices=("auto", "torch", "mlx"), default="auto")
    p_att.add_argument("--device", default="auto")
    p_att.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p_att.add_argument("--mlx-bits", type=int, choices=(0, 4, 8), default=8)
    p_att.add_argument("--fail-on-issue", action="store_true", help="Exit 2 on refusals, non-finite weights, or post-cast overflow")
    p_att.add_argument("--json", dest="json_output", action="store_true")

    args = parser.parse_args()
    console = Console()
    code = 0
    try:
        if args.command == "scan":
            code = _cmd_scan(args, console)
        elif args.command == "scan-hf":
            code = _cmd_scan_hf(args, console)
        elif args.command == "compare-hf":
            code = _cmd_compare_hf(args, console)
        elif args.command == "autopsy-hf":
            code = _cmd_autopsy_hf(args, console)
        elif args.command == "dna-hf":
            code = _cmd_dna_hf(args, console)
        elif args.command == "anatomy-hf":
            code = _cmd_anatomy_hf(args, console)
        elif args.command == "crystal-hf":
            code = _cmd_crystal_hf(args, console)
        elif args.command == "awq-hf":
            code = _cmd_awq_hf(args, console)
        elif args.command == "chronometer-hf":
            code = _cmd_chronometer_hf(args, console)
        elif args.command == "lora-hf":
            code = _cmd_lora_hf(args, console)
        elif args.command == "lora-compare-hf":
            code = _cmd_lora_compare_hf(args, console)
        elif args.command == "rewind-hf":
            code = _cmd_rewind_hf(args, console)
        elif args.command == "census-hf":
            code = _cmd_census_hf(args, console)
        elif args.command == "xray-hf":
            code = _cmd_xray_hf(args, console)
        elif args.command == "confess":
            code = _cmd_confess(args, console)
        elif args.command == "attenuate":
            code = _cmd_attenuate(args, console)
        elif args.command == "fit-atlas":
            code = _cmd_fit_atlas(args, console)
        elif args.command == "pasteurize":
            code = _cmd_pasteurize(args, console)
        elif args.command == "heal":
            code = _cmd_heal(args, console)
        elif args.command == "heal-hf":
            code = _cmd_heal_hf(args, console)
        elif args.command == "sign":
            code = _cmd_sign(args, console)
        elif args.command == "verify":
            code = _cmd_verify(args, console)
        elif args.command == "verify-hf":
            code = _cmd_verify_hf(args, console)
    except Exception as exc:
        try:
            from safetensors import SafetensorError
        except Exception:
            SafetensorError = ()  # type: ignore[assignment]
        handled = (
            ValueError,
            RuntimeError,
            FileNotFoundError,
            KeyError,
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            struct.error,
            BufferError,
            SafetensorError,
        )
        if isinstance(exc, handled) and getattr(args, "json_output", False):
            print(
                json.dumps(
                    {
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                        "command": args.command,
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
            sys.exit(1)
        raise
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
