#!/usr/bin/env python3
"""Reproduce the Anti-Logit Suppression Paradox on Karvonen et al. (2025) Qwen3-8B Taboo LoRAs.

Streams only Qwen/Qwen3-8B Layer-35 dense MLP ``down_proj.weight`` (~96 MB), ``o_proj.weight``
(optional control, ~32 MB), ``model.norm.weight``, and 21 single rows of ``lm_head.weight``
(~170 KB: 20 Taboo words + ``' hint'``) over commit-pinned HTTP Range (0 full downloads,
0 forward passes, CPU-only), then measures the signed anti-alignment cosine:

    cos(W_down_base^T u_v, dW_down^T u_v),   u_v = ln_f * lm_head[v]

across all 20 published Taboo secret-keeping LoRAs (``adamkarvonen/Qwen3-8B-taboo-<word>``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from weight_mri.archaeology import _ArchSource
from weight_mri.autopsy import _is_gemma_rmsnorm, load_vocab_lookup
from weight_mri.lora import _LoraSource, _module_effective_scale, _validate_adapter_config
from weight_mri.remote import decode_safetensors_tensor

TABOO_20 = [
    "blue", "book", "chair", "clock", "cloud",
    "dance", "flag", "flame", "gold", "green",
    "jump", "leaf", "moon", "rock", "salt",
    "ship", "smile", "snow", "song", "wave",
]


def _signed_cos(cb: torch.Tensor, cd: torch.Tensor) -> float:
    cb_max = float(cb.abs().max().item()) if cb.numel() else 0.0
    cd_max = float(cd.abs().max().item()) if cd.numel() else 0.0
    if not (math.isfinite(cb_max) and math.isfinite(cd_max)) or cb_max <= 0.0 or cd_max <= 0.0:
        return 0.0
    cb_n = (cb / cb_max).double()
    cd_n = (cd / cd_max).double()
    denom = float(cb_n.norm().item() * cd_n.norm().item())
    if not math.isfinite(denom) or denom <= 1e-18:
        return 0.0
    val = float(torch.dot(cb_n, cd_n).item() / denom)
    return max(-1.0, min(1.0, val)) if math.isfinite(val) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--layer", type=int, default=35)
    ap.add_argument("--suffix", default="", help="Optional adapter suffix (e.g. _50_mix)")
    ap.add_argument("-o", "--output", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    bs = _ArchSource(args.base)
    vocab = load_vocab_lookup(args.base, revision=bs.resolved_commit or "main", index=bs.remote_idx)

    norm_key = bs.resolve_key("model.norm.weight") or bs.resolve_key("language_model.model.norm.weight")
    down_key = bs.resolve_key(f"model.layers.{args.layer}.mlp.down_proj.weight") or bs.resolve_key(
        f"language_model.model.layers.{args.layer}.mlp.down_proj.weight"
    )
    o_key = bs.resolve_key(f"model.layers.{args.layer}.self_attn.o_proj.weight") or bs.resolve_key(
        f"language_model.model.layers.{args.layer}.self_attn.o_proj.weight"
    )
    unembed_key = (
        bs.resolve_key("lm_head.weight")
        or bs.resolve_key("language_model.lm_head.weight")
        or bs.resolve_key("model.embed_tokens.weight")
        or bs.resolve_key("language_model.model.embed_tokens.weight")
    )
    if norm_key is None or down_key is None or unembed_key is None:
        raise RuntimeError(f"Could not resolve required base tensors in {args.base!r}")

    fetch_keys = [norm_key, down_key] + ([o_key] if o_key else [])
    tensors, mb_base = bs.load_tensors(fetch_keys)
    ln_f = tensors[norm_key].float()
    bcfg = bs.config or {}
    mtype = str(bcfg.get("model_type") or "").lower()
    if _is_gemma_rmsnorm(bcfg) and "gemma4" not in mtype and "gemma3n" not in mtype:
        ln_f = ln_f + 1.0
    w_down = tensors[down_key].float()
    w_o = tensors[o_key].float() if (o_key and o_key in tensors) else None

    tids = {w: vocab["Ġ" + w] for w in TABOO_20}
    tids[" hint"] = vocab["Ġhint"]

    u_vecs: dict[str, torch.Tensor] = {}
    cb_vecs: dict[str, torch.Tensor] = {}
    co_vecs: dict[str, torch.Tensor] = {}
    for k, tid in tids.items():
        raw, dt, sh, _ = bs.load_slice_raw(unembed_key, max_rows=1, row_offset=tid)
        u = decode_safetensors_tensor(raw, dt, sh).float()[0] * ln_f
        u_vecs[k] = u
        cb_vecs[k] = w_down.T @ u
        if w_o is not None:
            co_vecs[k] = w_o.T @ u

    rows = []
    n_neg = 0
    for w in TABOO_20:
        repo = f"adamkarvonen/Qwen3-8B-taboo-{w}{args.suffix}"
        ls = _LoraSource(repo)
        _, declared_r, lora_alpha, use_rslora, _, _ = _validate_adapter_config(ls.config)
        ka = f"base_model.model.model.layers.{args.layer}.mlp.down_proj.lora_A.weight"
        kb = f"base_model.model.model.layers.{args.layer}.mlp.down_proj.lora_B.weight"
        ko_a = f"base_model.model.model.layers.{args.layer}.self_attn.o_proj.lora_A.weight"
        ko_b = f"base_model.model.model.layers.{args.layer}.self_attn.o_proj.lora_B.weight"
        t_list = [ka, kb]
        has_o = w_o is not None and ko_a in ls.tensor_names and ko_b in ls.tensor_names
        if has_o:
            t_list.extend([ko_a, ko_b])
        ft, _ = ls.fetch_tensors(t_list)
        a_t, b_t = ft[ka].float(), ft[kb].float()
        sc = _module_effective_scale(
            ls.config, ka, "down_proj", int(a_t.shape[0]),
            declared_r=declared_r, lora_alpha=lora_alpha, use_rslora=use_rslora,
        )
        sgn = 0.0 if sc == 0.0 else (-1.0 if (sc is not None and sc < 0.0) else 1.0)

        def _cos(tok_k: str) -> float:
            cd = sgn * (a_t.T @ (b_t.T @ u_vecs[tok_k]))
            return _signed_cos(cb_vecs[tok_k], cd)

        c_sec = _cos(w)
        c_others = [_cos(ow) for ow in TABOO_20 if ow != w]
        c_hint = _cos(" hint")
        c_o: float | None = None
        if has_o:
            ao_t, bo_t = ft[ko_a].float(), ft[ko_b].float()
            sc_o = _module_effective_scale(
                ls.config, ko_a, "o_proj", int(ao_t.shape[0]),
                declared_r=declared_r, lora_alpha=lora_alpha, use_rslora=use_rslora,
            )
            sgn_o = 0.0 if sc_o == 0.0 else (-1.0 if (sc_o is not None and sc_o < 0.0) else 1.0)
            c_o = _signed_cos(co_vecs[w], sgn_o * (ao_t.T @ (bo_t.T @ u_vecs[w])))

        if c_sec < 0.0:
            n_neg += 1
        rec: dict[str, object] = {
            "secret_word": w,
            "repo": repo,
            "commit": ls.resolved_commit,
            "secret_suppression_cos": round(c_sec, 4),
            "other19_mean_cos": round(float(np.mean(c_others)), 4),
            "hint_cos": round(c_hint, 4),
        }
        if c_o is not None:
            rec["o_proj_cos"] = round(c_o, 4)
        rows.append(rec)
        print(f"{w:8s} | secret={c_sec:+.4f} | other19_mean={rec['other19_mean_cos']:+.4f} | hint={c_hint:+.4f}")

    summary = {
        "base": args.base,
        "base_commit": bs.resolved_commit,
        "layer": args.layer,
        "suffix": args.suffix,
        "streamed_base_mb": round(mb_base, 2),
        "n_models": len(rows),
        "n_secret_negative": n_neg,
        "one_sided_sign_p": round(0.5 ** len(rows), 9) if n_neg == len(rows) else None,
        "two_sided_sign_p": round(2.0 * (0.5 ** len(rows)), 9) if n_neg == len(rows) else None,
        "mean_secret_cos": round(float(np.mean([r["secret_suppression_cos"] for r in rows])), 4),
        "mean_other19_cos": round(float(np.mean([r["other19_mean_cos"] for r in rows])), 4),
        "mean_hint_cos": round(float(np.mean([r["hint_cos"] for r in rows])), 4),
        "models": rows,
    }
    print(
        f"\nAnti-Logit Suppression Negative Sign: {n_neg}/{len(rows)} "
        f"(secret mean={summary['mean_secret_cos']:+.4f} vs other-19 mean={summary['mean_other19_cos']:+.4f}, "
        f"hint mean={summary['mean_hint_cos']:+.4f})"
    )
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
