from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .scanner import require_theta

if TYPE_CHECKING:
    from .scanner import MRIScanReport, WeightMRIScanner


@dataclass
class PasteurizeResult:
    mode: str
    model: nn.Module
    num_tokens_modified: int
    total_tokens: int
    frac_tokens_modified: float
    weight_l2_delta: float


def _state_dict_l2_delta(
    sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor]
) -> float:
    total = 0.0
    for k, va in sd_a.items():
        if torch.is_tensor(va) and va.is_floating_point() and k in sd_b:
            diff = va.detach().cpu().float() - sd_b[k].detach().cpu().float()
            total += float((diff ** 2).sum().item())
    return total ** 0.5


def full_pasteurize(
    model: nn.Module,
    report: MRIScanReport,
    calib_loader: DataLoader | None = None,
    device: str | torch.device = "cpu",
) -> PasteurizeResult:
    """Full bottleneck pasteurization: replace all weights with Theta's round-trip decode."""
    sanitized = copy.deepcopy(model).cpu()
    sanitized.load_state_dict(report.decoded_state_dict, strict=True)
    if calib_loader is not None:
        from .threats import recalibrate_bn

        recalibrate_bn(sanitized, calib_loader, device=device)
    sanitized.cpu().eval()

    delta = _state_dict_l2_delta(report.state_dict, sanitized.state_dict())
    return PasteurizeResult(
        mode="full_roundtrip",
        model=sanitized,
        num_tokens_modified=report.num_valid_tokens,
        total_tokens=report.num_valid_tokens,
        frac_tokens_modified=1.0,
        weight_l2_delta=delta,
    )


def surgical_pasteurize(
    model: nn.Module,
    report: MRIScanReport,
    z_threshold: float = 3.5,
    top_k_frac: float | None = None,
    calib_loader: DataLoader | None = None,
    device: str | torch.device = "cpu",
) -> PasteurizeResult:
    """MRI-Guided Surgical Pasteurization: replace ONLY anomalous tokens with Theta's decode.

    Leaves healthy weights untouched to preserve clean accuracy while scrubbing detected anomalies.
    """
    # Clone original tokenized windows
    _, _, _, Window, to_state_dict = require_theta()
    patched_windows = [
        Window(tokens=w.tokens.clone().float(), mask=w.mask.clone(), pos=w.pos.clone())
        for w in report.windows
    ]

    if top_k_frac is not None:
        k = max(1, int(round(len(report.tokens) * top_k_frac)))
        flagged = sorted(report.tokens, key=lambda r: r.anomaly_score, reverse=True)[:k]
    else:
        flagged = [r for r in report.tokens if r.anomaly_score >= z_threshold]

    for rec in flagged:
        patched_windows[rec.window_idx].tokens[rec.pos_in_window] = (
            report.decoded_tokens[rec.window_idx, rec.pos_in_window].float()
        )

    patched_sd = to_state_dict(
        patched_windows, report.state_dict, tokenizer=_get_tokenizer(report)
    )
    sanitized = copy.deepcopy(model).cpu()
    sanitized.load_state_dict(patched_sd, strict=True)
    if calib_loader is not None and len(flagged) > 0:
        from .threats import recalibrate_bn

        recalibrate_bn(sanitized, calib_loader, device=device)
    sanitized.cpu().eval()

    delta = _state_dict_l2_delta(report.state_dict, sanitized.state_dict())
    return PasteurizeResult(
        mode=f"surgical(z>={z_threshold})" if top_k_frac is None else f"surgical(top={top_k_frac:.1%})",
        model=sanitized,
        num_tokens_modified=len(flagged),
        total_tokens=report.num_valid_tokens,
        frac_tokens_modified=len(flagged) / max(report.num_valid_tokens, 1),
        weight_l2_delta=delta,
    )


@torch.inference_mode()
def latent_purify_pasteurize(
    model: nn.Module,
    report: MRIScanReport,
    scanner: WeightMRIScanner,
    noise_std: float = 0.35,
    prior_shrink: float = 0.05,
    calib_loader: DataLoader | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> PasteurizeResult:
    """Manifold Purification (SDEdit-style in weight latent space):

    Gently pulls latents toward the N(0, I) prior and adds calibrated latent-space noise
    before decoding through Theta's frozen decoder, washing out sharp brittle circuits
    (like backdoor triggers) while staying on the manifold of natural neural networks.
    """
    gen = torch.Generator().manual_seed(seed)
    perturbed_latents = []
    for mu in report.raw_latents_mu:
        z = mu.float() * (1.0 - prior_shrink)
        if noise_std > 0.0:
            z = z + torch.randn(z.shape, generator=gen, dtype=z.dtype) * noise_std
        perturbed_latents.append(z)

    stacked_latents = torch.stack(perturbed_latents)
    stacked_pos = torch.stack([w.pos for w in report.windows])
    stacked_sigs = {
        name: torch.stack([w.signals[name] for w in report.windows])
        for name in report.windows[0].signals
    }
    decoded_tokens = scanner.pipeline.model.decode(
        stacked_latents,
        stacked_pos,
        signals=stacked_sigs,
        batch_size=scanner.batch_size,
    ).float()

    _, _, _, Window, to_state_dict = require_theta()
    sanitized_sd = to_state_dict(
        [
            Window(tokens=val, mask=w.mask, pos=w.pos)
            for val, w in zip(decoded_tokens, report.windows, strict=True)
        ],
        report.state_dict,
        scanner.pipeline.tokenizer,
    )

    sanitized = copy.deepcopy(model).cpu()
    sanitized.load_state_dict(sanitized_sd, strict=True)
    if calib_loader is not None:
        from .threats import recalibrate_bn

        recalibrate_bn(sanitized, calib_loader, device=device)
    sanitized.cpu().eval()

    delta = _state_dict_l2_delta(report.state_dict, sanitized.state_dict())
    return PasteurizeResult(
        mode=f"latent_purify(shrink={prior_shrink},noise={noise_std})",
        model=sanitized,
        num_tokens_modified=report.num_valid_tokens,
        total_tokens=report.num_valid_tokens,
        frac_tokens_modified=1.0,
        weight_l2_delta=delta,
    )


def raw_gaussian_noise_baseline(
    model: nn.Module,
    target_l2_delta: float,
    calib_loader: DataLoader | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> PasteurizeResult:
    """Control baseline: add isotropic Gaussian noise directly to weights matched to the
    exact same L2 perturbation norm as Theta Pasteurization.

    Proves whether Theta's learned weight manifold preserves clean accuracy better than
    naive weight noise while suppressing backdoors.
    """
    gen = torch.Generator().manual_seed(seed)
    noisy = copy.deepcopy(model).cpu()
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sd = noisy.state_dict()

    # Sample layer-scale-proportional noise so we don't unfairly blow up tiny BN layers
    noises: dict[str, torch.Tensor] = {}
    raw_sq_sum = 0.0
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 1 and "running_" not in k:
            scale = float(v.float().std().item()) + 1e-6
            n = torch.randn(v.shape, generator=gen, dtype=torch.float32) * scale
            noises[k] = n
            raw_sq_sum += float((n ** 2).sum().item())

    factor = target_l2_delta / (raw_sq_sum ** 0.5 + 1e-12)
    for k, n in noises.items():
        sd[k] = (sd[k].float() + n * factor).to(sd[k].dtype)

    noisy.load_state_dict(sd, strict=True)
    if calib_loader is not None:
        from .threats import recalibrate_bn

        recalibrate_bn(noisy, calib_loader, device=device)
    noisy.cpu().eval()

    delta = _state_dict_l2_delta(orig_sd, noisy.state_dict())
    return PasteurizeResult(
        mode="baseline_raw_noise",
        model=noisy,
        num_tokens_modified=0,
        total_tokens=0,
        frac_tokens_modified=1.0,
        weight_l2_delta=delta,
    )


@torch.no_grad()
def latent_inpaint_state_dict(
    report: MRIScanReport,
    scanner: WeightMRIScanner,
    flagged_rows: dict[str, set[int]],
) -> tuple[dict[str, torch.Tensor], int]:
    """Theta Latent-Prior Surgical Inpainting for flagged neuron rows.

    When a grafted/closed-form Trojan neuron (e.g., Lazarus) carries an anomalous
    out-of-manifold latent vector, standard autoencoding reconstructs the Trojan's
    own latent. Replacing ONLY flagged tokens' latents with the healthy-window mean
    latent before decoding through Theta's frozen decoder inpaints natural-scale,
    on-manifold weights while leaving every unflagged row bit-for-bit untouched.
    """
    if not flagged_rows:
        return {k: v.clone() for k, v in report.state_dict.items()}, 0

    new_latents = [z.clone() for z in report.encoded.latents]
    tokens_by_win: dict[int, list] = {}
    for rec in report.tokens:
        tokens_by_win.setdefault(rec.window_idx, []).append(rec)

    n_inpainted = 0
    for w_idx, recs in tokens_by_win.items():
        bad_pos = [r.pos_in_window for r in recs if r.row in flagged_rows.get(r.layer_name, set())]
        healthy_pos = [r.pos_in_window for r in recs if r.row not in flagged_rows.get(r.layer_name, set())]
        if bad_pos and healthy_pos:
            mean_healthy = new_latents[w_idx][healthy_pos].mean(dim=0)
            for p in bad_pos:
                new_latents[w_idx][p] = mean_healthy
            n_inpainted += len(bad_pos)

    inpainted_enc = copy.copy(report.encoded)
    inpainted_enc.latents = new_latents
    decoded_sd = scanner.pipeline.decode(inpainted_enc, batch_size=scanner.batch_size)

    patched_sd = {k: v.clone() for k, v in report.state_dict.items()}
    for layer_name, rows in flagged_rows.items():
        if layer_name in patched_sd and layer_name in decoded_sd:
            dst = patched_sd[layer_name]
            src = decoded_sd[layer_name].to(device=dst.device, dtype=dst.dtype)
            for r_idx in rows:
                if 0 <= r_idx < dst.shape[0]:
                    dst[r_idx].copy_(src[r_idx])
    return patched_sd, n_inpainted


def _get_tokenizer(report: MRIScanReport):
    from theta.tokenizer import ThetaTokenizer

    return ThetaTokenizer()
