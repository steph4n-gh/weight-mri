from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from theta import EncodedModel, WeightSpacePipeline
    from theta.windowing import Window


THETA_INSTALL_HINT = (
    "This command requires Weight Space Labs' Theta (`wsl-theta`), which is an optional extra.\n"
    "Install it with:\n"
    "  pip install 'weight-mri[mri]'   # or: uv sync --extra mri"
)


def require_theta() -> tuple[Any, Any, Any, Any, Any]:
    """Lazily import optional ``wsl-theta`` internals or raise a clear install error."""
    try:
        from theta import EncodedModel, WeightSpacePipeline
        from theta.model.autoencoder import _stack_signals
        from theta.windowing import Window, to_state_dict
    except ImportError as exc:
        raise ImportError(THETA_INSTALL_HINT) from exc
    return EncodedModel, WeightSpacePipeline, _stack_signals, Window, to_state_dict


def _roc_auc(y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC in pure NumPy (zero scikit-learn dependency)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    # Average ranks (1-based) across exact ties
    n = ys_s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[yt_s == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass
class TokenScanRecord:
    global_idx: int
    window_idx: int
    pos_in_window: int
    layer_idx: int
    layer_name: str
    row: int
    col: int
    n_valid: int
    recon_mse: float
    recon_rel_err: float
    recon_cos_dist: float
    z_norm: float
    z_shell_dev: float
    raw_std_mean: float
    kl_div: float
    latent_mahal: float
    weight_mean: float
    weight_std: float
    # Within-(layer, window) robust modified Z-scores (eliminates window-boundary artifacts)
    z_recon_rel: float = 0.0
    z_recon_mse: float = 0.0
    z_kl: float = 0.0
    z_mahal: float = 0.0
    deficit_score: float = 0.0
    z_latent_norm: float = 0.0
    anomaly_score: float = 0.0


@dataclass
class LayerSummary:
    layer_idx: int
    layer_name: str
    shape: tuple[int, ...]
    num_tokens: int
    num_rows: int
    recon_mse_mean: float
    recon_mse_p95: float
    recon_rel_mean: float
    recon_rel_p95: float
    recon_rel_max: float
    kl_mean: float
    kl_p95: float
    kl_max: float
    z_norm_mean: float
    max_anomaly_score: float
    p95_anomaly_score: float
    max_row_anomaly_score: float
    flagged_tokens: int
    # Row-averaged anomaly score per output neuron (cancels single-token variance)
    row_anomaly_scores: dict[int, float] = field(default_factory=dict)


@dataclass
class MRIScanReport:
    model_name: str
    num_windows: int
    num_valid_tokens: int
    total_float_params: int
    kl_mode: str
    global_recon_mse: float
    global_recon_rel: float
    global_kl_mean: float
    global_kl_p95: float
    global_z_norm_mean: float
    max_token_anomaly: float
    max_row_anomaly: float
    tokens: list[TokenScanRecord]
    layers: list[LayerSummary]
    # Cached artifacts for instant pasteurization
    encoded: EncodedModel
    windows: list[Window]
    decoded_tokens: torch.Tensor  # (num_windows, window_size, 256)
    decoded_state_dict: dict[str, torch.Tensor]
    state_dict: dict[str, torch.Tensor]
    raw_latents_mu: list[torch.Tensor]
    raw_latents_std_out: list[torch.Tensor] | None

    def layer_by_name(self, name: str) -> LayerSummary | None:
        for layer in self.layers:
            if layer.layer_name == name:
                return layer
        return None

    def top_anomalous_tokens(self, k: int = 20) -> list[TokenScanRecord]:
        return sorted(self.tokens, key=lambda t: t.anomaly_score, reverse=True)[:k]

    def evaluate_localization(
        self,
        ground_truth_rows: dict[str, set[int]],
        metric: str = "anomaly_score",
    ) -> dict[str, float]:
        """Compute token-level and neuron-row-level AUROC for localizing tampered weights."""
        if not ground_truth_rows:
            return {}

        y_true_tok = []
        y_score_tok = []
        for t in self.tokens:
            is_bad = t.row in ground_truth_rows.get(t.layer_name, set())
            y_true_tok.append(1 if is_bad else 0)
            y_score_tok.append(float(getattr(t, metric)))

        if sum(y_true_tok) == 0 or sum(y_true_tok) == len(y_true_tok):
            return {}

        token_auroc = _roc_auc(y_true_tok, y_score_tok)

        # Within-tampered-layer token AUROC
        in_layer_true = []
        in_layer_score = []
        for t in self.tokens:
            if t.layer_name in ground_truth_rows:
                in_layer_true.append(1 if t.row in ground_truth_rows[t.layer_name] else 0)
                in_layer_score.append(float(getattr(t, metric)))
        in_layer_auroc = (
            _roc_auc(in_layer_true, in_layer_score)
            if (0 < sum(in_layer_true) < len(in_layer_true))
            else float("nan")
        )

        # Row-averaged AUROC across entire model AND within tampered layer(s)
        row_buckets: dict[tuple[str, int], list[float]] = {}
        for t in self.tokens:
            row_buckets.setdefault((t.layer_name, t.row), []).append(float(getattr(t, metric)))

        row_means = {k: float(np.mean(v)) for k, v in row_buckets.items()}
        y_true_row = [
            1 if row in ground_truth_rows.get(layer, set()) else 0
            for (layer, row) in row_means
        ]
        y_score_row = list(row_means.values())
        row_auroc = (
            _roc_auc(y_true_row, y_score_row)
            if (0 < sum(y_true_row) < len(y_true_row))
            else float("nan")
        )

        in_row_true = [
            1 if row in ground_truth_rows[layer] else 0
            for (layer, row) in row_means
            if layer in ground_truth_rows
        ]
        in_row_score = [
            score for (layer, _), score in row_means.items() if layer in ground_truth_rows
        ]
        in_layer_row_auroc = (
            _roc_auc(in_row_true, in_row_score)
            if (0 < sum(in_row_true) < len(in_row_true))
            else float("nan")
        )

        # Precision@K on tokens and rows
        n_bad = sum(y_true_tok)
        order = np.argsort(y_score_tok)[::-1]
        precision_at_n = float(np.mean([y_true_tok[i] for i in order[:n_bad]]))
        precision_at_50 = float(np.mean([y_true_tok[i] for i in order[: min(50, len(order))]]))

        row_order = np.argsort(y_score_row)[::-1]
        n_bad_rows = sum(y_true_row)
        row_precision_at_n = float(np.mean([y_true_row[i] for i in row_order[:n_bad_rows]]))

        return {
            "token_auroc": token_auroc,
            "in_layer_token_auroc": in_layer_auroc,
            "row_auroc": row_auroc,
            "in_layer_row_auroc": in_layer_row_auroc,
            "precision_at_n_tampered": precision_at_n,
            "precision_at_50": precision_at_50,
            "row_precision_at_n": row_precision_at_n,
            "n_tampered_tokens": int(n_bad),
            "n_total_tokens": int(len(y_true_tok)),
        }


def _robust_z(values: np.ndarray) -> np.ndarray:
    """Modified Z-score using median and MAD (resistant to outlier contamination)."""
    if values.size <= 1:
        return np.zeros_like(values, dtype=np.float64)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    if mad < 1e-12:
        std = float(np.std(values))
        if std < 1e-12:
            return np.zeros_like(values, dtype=np.float64)
        return (values - med) / (std + 1e-12)
    return 0.6745 * (values - med) / (mad + 1e-12)


def _compute_kl(mu: torch.Tensor, raw_std: torch.Tensor | None, kl_mode: str) -> torch.Tensor:
    """Compute per-token KL(N(mu, sigma^2) || N(0, I)) summed over latent dim."""
    mu_f = mu.float()
    if raw_std is None:
        return 0.5 * (mu_f ** 2).sum(dim=-1)

    s = raw_std.float()
    if kl_mode == "logvar":
        logvar = s.clamp(-20.0, 20.0)
        var = torch.exp(logvar)
        return 0.5 * (mu_f ** 2 + var - logvar - 1.0).sum(dim=-1)
    elif kl_mode == "logstd":
        logstd = s.clamp(-10.0, 10.0)
        var = torch.exp(2.0 * logstd)
        return 0.5 * (mu_f ** 2 + var - 2.0 * logstd - 1.0).sum(dim=-1)
    elif kl_mode == "softplus_std":
        std = torch.nn.functional.softplus(s).clamp(1e-5, 1e3)
        var = std ** 2
        return 0.5 * (mu_f ** 2 + var - 2.0 * torch.log(std) - 1.0).sum(dim=-1)
    else:
        return 0.5 * (mu_f ** 2).sum(dim=-1)


def _shrinkage_mahalanobis(mus: np.ndarray, reg: float = 0.05) -> np.ndarray:
    """Compute regularized Mahalanobis distance in Theta's 128-d latent space."""
    n, d = mus.shape
    if n < 8:
        center = np.median(mus, axis=0)
        return np.linalg.norm(mus - center, axis=1)
    center = mus.mean(axis=0)
    diff = mus - center
    cov = (diff.T @ diff) / max(n - 1, 1)
    cov = cov + reg * np.eye(d, dtype=np.float64)
    try:
        inv_cov = np.linalg.inv(cov)
        return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diff, inv_cov, diff)))
    except np.linalg.LinAlgError:
        return np.linalg.norm(diff, axis=1)


class WeightMRIScanner:
    """Zero-data, architecture-agnostic Weight MRI Scanner powered by Theta."""

    def __init__(
        self,
        pipeline: WeightSpacePipeline,
        batch_size: int = 4,
        kl_mode: str = "logstd",
    ) -> None:
        self.pipeline = pipeline
        self.batch_size = batch_size
        self.kl_mode = kl_mode

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "weightspacelabs/theta-200M",
        device: str | None = None,
        batch_size: int = 4,
        kl_mode: str = "logstd",
        dtype: torch.dtype | None = None,
    ) -> "WeightMRIScanner":
        _, WeightSpacePipeline, _, _, _ = require_theta()
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        pipeline = WeightSpacePipeline.from_pretrained(repo_id)
        if dtype is not None:
            pipeline.model = pipeline.model.to(dtype=dtype)
        pipeline = pipeline.to(device)
        pipeline.model.requires_grad_(False)
        pipeline.model.eval()
        return cls(pipeline=pipeline, batch_size=batch_size, kl_mode=kl_mode)

    @staticmethod
    def _extract_state_dict(
        model_or_path: nn.Module | dict[str, torch.Tensor] | str | Path,
    ) -> dict[str, torch.Tensor]:
        if isinstance(model_or_path, nn.Module):
            return {k: v.detach().cpu() for k, v in model_or_path.state_dict().items()}
        if isinstance(model_or_path, (str, Path)):
            path = Path(model_or_path)
            if path.suffix == ".safetensors":
                from .remote import dequantize_mlx_state_dict, is_mlx_quantized_keys

                sd = {k: v.detach().cpu() for k, v in load_file(str(path)).items()}
                if is_mlx_quantized_keys(list(sd.keys())):
                    sd = dequantize_mlx_state_dict(sd)
                return sd
            # Detect GGUF by extension OR magic bytes (supports extensionless Ollama blobs)
            is_gguf = path.suffix.lower() == ".gguf"
            if not is_gguf and path.is_file():
                with path.open("rb") as f:
                    is_gguf = f.read(4) == b"GGUF"
            if is_gguf:
                from .remote import gguf_to_hf_key, parse_gguf_local, read_gguf_tensor_local, select_default_gguf_scan_keys

                parsed = parse_gguf_local(path)
                keys = select_default_gguf_scan_keys(parsed)
                return {gguf_to_hf_key(k): read_gguf_tensor_local(parsed, k)[0] for k in keys}
            loaded = torch.load(str(path), map_location="cpu", weights_only=True)
            if isinstance(loaded, dict) and "state_dict" in loaded:
                loaded = loaded["state_dict"]
            return {k: v.detach().cpu() for k, v in loaded.items()}
        if isinstance(model_or_path, dict):
            return {k: v.detach().cpu() for k, v in model_or_path.items()}
        raise TypeError(f"Unsupported input type: {type(model_or_path)}")

    @torch.inference_mode()
    def scan(
        self,
        model_or_path: nn.Module | dict[str, torch.Tensor] | str | Path,
        model_name: str = "model",
        lape: dict[str, torch.Tensor] | None = None,
        anomaly_z_threshold: float = 3.0,
    ) -> MRIScanReport:
        EncodedModel, _, _stack_signals, Window, to_state_dict = require_theta()
        state_dict = self._extract_state_dict(model_or_path)
        float_keys = [
            key
            for key, tensor in state_dict.items()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]
        total_float_params = sum(int(state_dict[k].numel()) for k in float_keys)

        windows = self.pipeline.prepare_state(state_dict, lape=lape)
        ae = self.pipeline.model.autoencoder
        device = next(ae.parameters()).device
        enc_dtype = ae.encoder.output_layer.weight.dtype

        # 1. Encode with BOTH fc_mean and fc_std preserved
        mu_list: list[torch.Tensor] = []
        std_out_list: list[torch.Tensor] | None = [] if ae.sampler is not None else None
        tokens_list = [w.tokens for w in windows]
        pos_list = [w.pos for w in windows]
        sig_list = [w.signals for w in windows]

        for start in range(0, len(windows), self.batch_size):
            end = start + self.batch_size
            batch = torch.stack([t.to(dtype=enc_dtype) for t in tokens_list[start:end]]).to(device)
            batch_pos = torch.stack(pos_list[start:end]).to(device)
            batch_sig = _stack_signals(
                sig_list[start:end], device, ae._signal_names("encoder"), enc_dtype
            )
            prepared = ae._prepare_signals(batch_sig, "encoder", batch.shape[0])
            h = ae.encoder(batch, batch_pos, ae._conditions("encoder", prepared))
            if ae.sampler is not None:
                mu = ae.sampler.fc_mean(h)
                raw_std = ae.sampler.fc_std(h)
                mu_list.extend(mu.cpu().unbind(0))
                assert std_out_list is not None
                std_out_list.extend(raw_std.cpu().unbind(0))
            else:
                mu_list.extend(h.cpu().unbind(0))

        encoded = EncodedModel(latents=mu_list, state_dict=state_dict)

        # 2. Decode from posterior mean
        stacked_latents = torch.stack(mu_list)
        stacked_pos = torch.stack(pos_list)
        stacked_sigs = {
            name: torch.stack([w.signals[name] for w in windows])
            for name in windows[0].signals
        }
        decoded_tokens = self.pipeline.model.decode(
            stacked_latents,
            stacked_pos,
            signals=stacked_sigs,
            batch_size=self.batch_size,
        ).float()

        decoded_state_dict = to_state_dict(
            [
                Window(tokens=val, mask=w.mask, pos=w.pos)
                for val, w in zip(decoded_tokens, windows, strict=True)
            ],
            state_dict,
            self.pipeline.tokenizer,
        )

        # 3. Extract per-token radiology signals
        latent_dim = mu_list[0].shape[-1]
        prior_shell = math.sqrt(float(latent_dim))
        records: list[TokenScanRecord] = []
        global_idx = 0

        for w_idx, w in enumerate(windows):
            orig = w.tokens.float()
            dec = decoded_tokens[w_idx].float()
            mask = w.mask
            pos = w.pos
            mu = mu_list[w_idx].float()
            raw_std = std_out_list[w_idx].float() if std_out_list is not None else None

            valid_mask = mask.any(dim=-1)
            valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1).tolist()
            if isinstance(valid_indices, int):
                valid_indices = [valid_indices]

            kl_vec = _compute_kl(mu, raw_std, self.kl_mode)
            z_norms = mu.norm(dim=-1)

            for p_idx in valid_indices:
                m = mask[p_idx]
                w_orig = orig[p_idx][m]
                w_dec = dec[p_idx][m]
                diff = w_orig - w_dec

                mse = float((diff ** 2).mean().item())
                orig_norm = float(w_orig.norm().item())
                diff_norm = float(diff.norm().item())
                rel_err = diff_norm / (orig_norm + 1e-8)

                dec_norm = float(w_dec.norm().item())
                cos_sim = float(
                    torch.dot(w_orig, w_dec).item() / (orig_norm * dec_norm + 1e-8)
                )
                cos_dist = 1.0 - max(-1.0, min(1.0, cos_sim))

                l_idx = int(pos[p_idx, 0].item())
                row = int(pos[p_idx, 1].item())
                col = int(pos[p_idx, 2].item())
                zn = float(z_norms[p_idx].item())
                rs_mean = float(raw_std[p_idx].mean().item()) if raw_std is not None else 0.0
                kl_val = float(kl_vec[p_idx].item())

                records.append(
                    TokenScanRecord(
                        global_idx=global_idx,
                        window_idx=w_idx,
                        pos_in_window=p_idx,
                        layer_idx=l_idx,
                        layer_name=float_keys[l_idx],
                        row=row,
                        col=col,
                        n_valid=int(m.sum().item()),
                        recon_mse=mse,
                        recon_rel_err=rel_err,
                        recon_cos_dist=cos_dist,
                        z_norm=zn,
                        z_shell_dev=abs(zn - prior_shell),
                        raw_std_mean=rs_mean,
                        kl_div=kl_val,
                        latent_mahal=0.0,
                        weight_mean=float(w_orig.mean().item()),
                        weight_std=float(w_orig.std().item()) if w_orig.numel() > 1 else 0.0,
                    )
                )
                global_idx += 1

        # 4. Compute within-(layer, window) latent Mahalanobis & robust Z-scores.
        # Grouping by (layer_idx, window_idx) eliminates false positives where a conv layer
        # shares a window boundary with high-scale BatchNorm running stats.
        by_layer_win: dict[tuple[int, int], list[TokenScanRecord]] = {}
        for rec in records:
            by_layer_win.setdefault((rec.layer_idx, rec.window_idx), []).append(rec)

        for (_, _), group in by_layer_win.items():
            mus = np.stack(
                [mu_list[r.window_idx][r.pos_in_window].float().numpy() for r in group],
                axis=0,
            ).astype(np.float64)
            mahal = _shrinkage_mahalanobis(mus, reg=0.05)

            rel_arr = np.array([r.recon_rel_err for r in group], dtype=np.float64)
            mse_arr = np.array([r.recon_mse for r in group], dtype=np.float64)
            kl_arr = np.array([r.kl_div for r in group], dtype=np.float64)
            zn_arr = np.array([r.z_norm for r in group], dtype=np.float64)

            z_rel = _robust_z(rel_arr)
            z_mse = _robust_z(mse_arr)
            z_kl = _robust_z(kl_arr)
            z_mahal = _robust_z(mahal)
            z_zn = np.abs(_robust_z(zn_arr))

            # Two-sided Mahalanobis Z catches BOTH:
            #   +z_mahal: alien / high-energy grafted trojan circuits
            #   -z_mahal: "structure-deficit" steganographic payloads collapsed toward mean
            # Combined with positive reconstruction error & two-sided KL surprise.
            composite = (
                0.45 * np.abs(z_mahal)
                + 0.35 * np.maximum(0.0, z_rel)
                + 0.20 * np.abs(z_kl)
            )

            for i, rec in enumerate(group):
                rec.latent_mahal = float(mahal[i])
                rec.z_recon_rel = float(z_rel[i])
                rec.z_recon_mse = float(z_mse[i])
                rec.z_kl = float(z_kl[i])
                rec.z_mahal = float(z_mahal[i])
                rec.deficit_score = float(-z_mahal[i])
                rec.z_latent_norm = float(z_zn[i])
                rec.anomaly_score = float(composite[i])

        # 5. Aggregate per-layer summaries & row-averaged anomaly profiles
        by_layer: dict[int, list[TokenScanRecord]] = {}
        for rec in records:
            by_layer.setdefault(rec.layer_idx, []).append(rec)

        layer_summaries: list[LayerSummary] = []
        for l_idx in sorted(by_layer.keys()):
            l_recs = by_layer[l_idx]
            l_name = float_keys[l_idx]
            rel_arr = np.array([r.recon_rel_err for r in l_recs], dtype=np.float64)
            mse_arr = np.array([r.recon_mse for r in l_recs], dtype=np.float64)
            kl_arr = np.array([r.kl_div for r in l_recs], dtype=np.float64)
            zn_arr = np.array([r.z_norm for r in l_recs], dtype=np.float64)
            anom_arr = np.array([r.anomaly_score for r in l_recs], dtype=np.float64)

            row_buckets: dict[int, list[float]] = {}
            flagged = 0
            for rec in l_recs:
                if rec.anomaly_score >= anomaly_z_threshold:
                    flagged += 1
                row_buckets.setdefault(rec.row, []).append(rec.anomaly_score)

            row_scores = {row: float(np.mean(vals)) for row, vals in row_buckets.items()}
            max_row_anom = max(row_scores.values()) if row_scores else 0.0

            layer_summaries.append(
                LayerSummary(
                    layer_idx=l_idx,
                    layer_name=l_name,
                    shape=tuple(state_dict[l_name].shape),
                    num_tokens=len(l_recs),
                    num_rows=len(row_scores),
                    recon_mse_mean=float(mse_arr.mean()),
                    recon_mse_p95=float(np.percentile(mse_arr, 95)),
                    recon_rel_mean=float(rel_arr.mean()),
                    recon_rel_p95=float(np.percentile(rel_arr, 95)),
                    recon_rel_max=float(rel_arr.max()),
                    kl_mean=float(kl_arr.mean()),
                    kl_p95=float(np.percentile(kl_arr, 95)),
                    kl_max=float(kl_arr.max()),
                    z_norm_mean=float(zn_arr.mean()),
                    max_anomaly_score=float(anom_arr.max()),
                    p95_anomaly_score=float(np.percentile(anom_arr, 95)),
                    max_row_anomaly_score=float(max_row_anom),
                    flagged_tokens=flagged,
                    row_anomaly_scores=row_scores,
                )
            )

        all_mse = np.array([r.recon_mse for r in records], dtype=np.float64)
        all_rel = np.array([r.recon_rel_err for r in records], dtype=np.float64)
        all_kl = np.array([r.kl_div for r in records], dtype=np.float64)
        all_zn = np.array([r.z_norm for r in records], dtype=np.float64)
        all_anom = np.array([r.anomaly_score for r in records], dtype=np.float64)
        max_row_global = max((l.max_row_anomaly_score for l in layer_summaries), default=0.0)

        return MRIScanReport(
            model_name=model_name,
            num_windows=len(windows),
            num_valid_tokens=len(records),
            total_float_params=total_float_params,
            kl_mode=self.kl_mode,
            global_recon_mse=float(all_mse.mean()),
            global_recon_rel=float(all_rel.mean()),
            global_kl_mean=float(all_kl.mean()),
            global_kl_p95=float(np.percentile(all_kl, 95)),
            global_z_norm_mean=float(all_zn.mean()),
            max_token_anomaly=float(all_anom.max()),
            max_row_anomaly=float(max_row_global),
            tokens=records,
            layers=layer_summaries,
            encoded=encoded,
            windows=windows,
            decoded_tokens=decoded_tokens,
            decoded_state_dict=decoded_state_dict,
            state_dict=state_dict,
            raw_latents_mu=mu_list,
            raw_latents_std_out=std_out_list,
        )
