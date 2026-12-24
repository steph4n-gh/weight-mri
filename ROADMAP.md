# Weight MRI Roadmap

This roadmap tracks Weight MRI from **v0.7.0** (hardened remote weight forensics & PEFT LoRA inspection) through **v0.8.0** (`rewind-hf` PRNG/GF(2) LoRA initialization rewinding & `census-hf` Adam embedding-row training ledger) to **v0.9.0–v1.0** (paired input+output triage, controlled behavioral confession, and frontier weight-physics tracks).

---

## Core Thesis & Positioning

Existing open-weight security tooling either stops at opaque anomaly scores or tries to guess secret input triggers from the front door (which fails against multi-token/random passphrases, MLP-only adapters, deep-layer edits, and frozen-Layer-0 backdoors). Meanwhile, basic remote HTTP `Range` full-model diffing and raw logit-lens decoding of abliterated checkpoints are becoming commodity.

Weight MRI's defensible moat is **PEFT-native and full-checkpoint training-input + output weight-space forensics**:

1. **Input-Side Rewind & Census (`v0.8.0`, CPU, zero forward passes):**
   - `rewind-hf` reconstructs and subtracts PyTorch CPU MT19937 Kaiming-Uniform initialization `A₀` from PEFT `lora_A` matrices (via fast FFT seed scan or a bundled C99/NumPy 64-column M4RI GF(2) solver in `~0.3s` / `~5s`), lifting Layer-0 whitened input signal by `4×–10×+` against a 128-trial Haar-rotation null, detecting undeclared gauge rotations via minimum per-module Pearson kurtosis, and verifying zero-perturbation `rowspan(A₀)` birth certificates on BF16 merges.
   - `census-hf` recovers exact (`g = 1`) or open-interval decay-corrected (`g < 1`) seen-vs-unseen token training exposure from untied full fine-tunes (`100%` recall, `0` FP validated on `simplescaling/s1.1-7B` and `allenai/Llama-3.1-Tulu-3-8B-SFT` across 748M tokens), with six applicability/safety guards and order-of-magnitude flat-quantum LR ranges.
2. **Stage 1 — Calibrated Output Weight Telemetry (`v0.7.0+`, CPU, zero forward passes):** Project final-layer singular directions (`U_last`) through a regularized Mahalanobis-whitened `lm_head` against a matched per-run Haar-random orthogonal-rotation null to surface candidate output vocabulary seeds even when `lm_head` is frozen and Layer 0 is untouched. *(Triage lens only: benign task adapters also produce large peaks on their task labels, so Stage 1 scores alone do not separate benign from malicious adapters.)*
3. **Stage 1.5 — Controlled 1-Token Prefill Elicitation (~0.2s local inference, zero gradients):** Prefill the assistant turn with top statically decoded output seeds (or probe with rewound input candidates) on neutral questions and compare `target` vs. `base` alongside benign-adapter and random-token prefill controls (`CONDITIONAL_BEHAVIOR_FOUND`, never an unverified "backdoor confirmed" label).
4. **Stage 2 — Contrastive Skeleton-Key Elicitation (optional local MLX/PyTorch):** Seed clamped contrastive GCG (`log P_ft - max(log P_base, -8)`) from Stage 1 output tokens and `rewind-hf` input candidates on neutral prompt slots to elicit dormant circuits on unseen prompts.
5. **Research Track — Spectral Attenuation (`attenuate`) & Dark-Mode Tomography:** Keep weight attenuation explicitly research-gated (never certifying `"clean"` or `"sterile"`), and evaluate base-manifold generalized eigendecomposition (Dark-Mode Tomography) and GPTQ error-feedback Hessian extraction (Hessian Heist) on pre-registered held-out cohorts.

---

## Phase 1 — Release v0.7.0 (Completed)

- [x] Run Claude Opus 5.6 (`high`) read-only pre-release audit on `v0.7.0` and close all Round 1 & Round 2 blockers (62/62 tests passing; 3.6% / 4.6% empirical X-ray null FPR across 1,557 rotations of 71 real adapters).
- [x] Commit, tag `v0.7.0`, push to `main`, and publish the GitHub release (`f0336c4`).

---

## Phase 2 — Release v0.8.0 (`rewind-hf` & `census-hf`)

**Goal:** Ship empirically validated zero-inference training-input forensics (`rewind-hf` + `census-hf`) with C99/NumPy M4RI GF(2) acceleration, exact real-lab Census verification, and comprehensive unit + adversarial coverage.

- [x] **Real-Lab Census Validation Gate:** Validated `100%` recall / `0` FP on `simplescaling/s1.1-7B ← Qwen/Qwen2.5-7B-Instruct` (`27,184 TP / 0 FP / 0 FN`) and `allenai/Llama-3.1-Tulu-3-8B-SFT ← NousResearch/Meta-Llama-3.1-8B` across all `939,343` rows / `748M` tokens (`124,328 TP / 0 FP / 0 FN`), plus exact open-interval decay recovery on `nvidia/AceMath-7B-Instruct`.
- [x] **PEFT Draw-Order & Fast M4RI GF(2) Verification:** Verified bit-exact (`0.0` diff) PEFT draw offsets across all 9 config cases (`rank_pattern`, `DoRA`, `rsLoRA`, `lora_bias=+do`, `bfloat16`/MPS, `modules_to_save`), fixed $d$-dimensional magnitude-threshold nullspace ambiguity, and achieved `54×` speedup (`~0.30s` C99 M4RI / `~4.8s` pure-NumPy fallback).
- [x] Implement `src/weight_mri/rewind.py` + bundled `src/weight_mri/data/mt_gf2.c` (`rewind-hf`: FFT seed scan, GF(2) state recovery, kurtosis gauge-launder check, CPU-chunked Layer-0 whitened input decoding + 128-trial Haar null, and `--birth-cert` merged-BF16 verification).
- [x] Implement `src/weight_mri/census.py` (`census-hf`: chunked open-interval scalar decay ledger, all 6 guards, flat-quantum low-occurrence candidates, order-of-magnitude LR range, token-ID rank-corrected disproportionate readout, and `--tokens` queries).
- [x] Wire CLI, exports, tests, and documentation (including the privacy mitigation note for `rewind-hf`).
- [x] Run independent pre-release audits (Opus 5.6 high on `census-hf`; Gemini Neon XHigh on `rewind-hf` + `mt_gf2.c`) and resolve all blockers (`65/65` tests passing; `s1.1-7B`, `Tülu-3-8B-SFT`, and `AceMath-7B-Instruct` re-verified live).
- [ ] Tag, push, and publish GitHub release (held locally while executing Phase 3).

---

## Phase 3 — Pre-Registered Validation & v0.9.0 (`xray-hf` + `confess` + Frontier Probes)

**Goal:** Build calibrated, empirically vetted output-first LoRA triage and controlled behavioral elicitation before promoting any weight-editing intervention out of research.

### 2.0 Pre-Registered Benchmark & Reproducibility Gate (Before Shipping Product Code)
- [ ] Save a standalone reproducible script + raw JSON log reproducing the blind `<SU2D8O> Phoenix` recovery on `olivialong/phoenix_backdoor` (previously run inline during exploration).
- [ ] Benchmark **Mahalanobis-whitened vs. raw unwhitened** `lm_head × U_last` decoding head-to-head on held-out adapters (quantifying the exact advantage over commodity raw logit-lens tools).
- [ ] Pre-register a held-out evaluation cohort: **≥ 20 backdoored and ≥ 50 benign adapters**, split strictly by author, **≥ 100 prompts per adapter**, frozen thresholds, and an **energy-matched random-mode ablation** baseline.

### 2.1 `weight-mri xray-hf <adapter>` (Calibrated Zero-Download Output Telemetry)
- [ ] Fetch only the last 2–4 transformer layers of a remote Hugging Face LoRA via commit-pinned HTTP Range requests *(bandwidth scales with rank and dtype: ~5–15 MB at `r=8..16` BF16, up to ~90 MB for 4 layers at `r=64` F32)*.
- [ ] Build & cache compact per-base-family regularized Mahalanobis whiteners (`Σ_U^{-1/2}`) for major base models (`Qwen2.5-7B-Instruct`, `Qwen3-4B`, `Qwen2.5-0.5B-Instruct`, `Llama-3.1-8B-Instruct`, etc.).
- [ ] Emit structured JSON + CLI table of top output-end (`lm_head × U_last`) and input-end (`W_embed × V_L0..3`) vocabulary anomalies with per-mode z-scores, matched random-direction null bounds, and commit pins.
- [ ] Keep Stage 1 strictly descriptive: benign classification/tool LoRAs routinely score as high as or higher than backdoors on raw peak magnitude (e.g., in `backdoor_proof_v070.json`, clean controls reached `135×–228×` while several backdoors sat at `91×–98×`, and some sleepers like `fremko`/`mshahoyi`/`insecure-code` surface chat-template tokens like `assistant`/`system`).

### 2.2 `weight-mri confess <adapter>` (Controlled Local Behavioral Elicitation)
- [ ] **Fast path (Stage 1.5, ~0.2s, zero gradients):** Run 1-token assistant prefill elicitation on top non-punctuation Stage 1 output tokens, comparing `target` vs. `base` **alongside matched benign-adapter and random-token prefill controls** (benign domain adapters also autocomplete rare domain tokens under prefill). Report `CONDITIONAL_BEHAVIOR_FOUND` rather than "backdoor confirmed."
- [ ] **Deep path (`--skeleton-key`, optional MLX/PyTorch):** Run clamped contrastive GCG seeded from Stage 1 output tokens on neutral prompt slots to elicit dormant circuits on unseen prompts. *(Honest notes from prototype runs: `probe5d` on `hxrikp` used a hand-written `<tool_call>{"name": "record` target prefix with the marker tool placed first; on `fremko`, the neutral `' hello'×4` starting prompt already crossed the trigger boundary.)*
- [ ] Automatically test whether any recovered Stage 1.5 tag acts as a live user-side trigger across held-out prompts.

### 2.3 Research Track — `weight-mri attenuate <adapter>` (Experimental, Opt-In Only)
Keep weight attenuation explicitly in research (opt-in, **no default mode**, never claiming `"sterile"` or `"clean"`) until it passes the pre-registered held-out benchmark (Section 2.0):
- [ ] Port balanced QR+SVD refactorization (`spectral_chemo.py`) into an experimental module, verifying reconstruction error **after** target dtype cast (not pre-cast FP32), explicitly handling DoRA magnitude vectors, and refusing or warning on non-LoRA `modules_to_save` pass-through tensors.
- [ ] Document exact prototype trade-offs honestly (no overstated defaults or `"0% firing"` claims from tiny `n=4..12` sets):
  - `inv_spike_s1`: `0.0%` utility drop on `banking77` (`15/16`) and `fin-lora` (`16/16`), `0/12` on `fremko` 7B (95% binomial upper bound `~22%`), `1/12` on `christophedevriese` 4B — **but** `edoggy` 7B dropped `9/12 → 7/12`, and on the trojanized `edoggy + hxrikp` merge the backdoor remained `8/8` while utility fell `9/10 → 7/10`.
  - `inv_spike_s2`: `0/12` on `fremko` & `christophedevriese`, `0/4` on `em-eval` 7B emergent misalignment *(small `n=4` greedy probe with no external judge; iso-norm scaling alone also reduced deadly outputs to `1/4`)*.
  - `notch0_attn_dn` / `notch01_all`: on the trojanized `edoggy + hxrikp` merge, `notch01` reduced backdoor firing `8/8 → 2/8` with `7/10` ExactArgs (matching the iso-norm control, down from `9/10` untreated). On standalone `hxrikp`, `notch01` gave `0/6` on synthesized skeleton keys while still firing **`1/8`** on the attacker's real trigger and recovering **`0/8`** correct triggered behavior (`exp10`) — demonstrating why `--verify` on a single synthesized key can produce false certificates.
- [ ] **Verification contract (`--verify`):** Require multiple independent synthesized keys, any known triggers, paraphrases, and a utility evaluation set; report exact counts with 95% confidence intervals and emit **`SUPPRESSED_ON_TESTED_KEYS`** (never `"clean"` or `"sterile"`).
- [ ] **Spectral eligibility & failure boundaries:** Explicitly warn that spectral metrics (`e0%`, `r01`, `erank`) overlap across benign and backdoored adapters and cannot predict which attenuation mode works; hard `NOTCH` backfires on diffuse full-rank SFT (`mshahoyi`: `CleanFP 0/8 → 4/8`), and adaptive attackers can evade via flat spectra, early-layer-only edits, `modules_to_save`, or multi-mode splitting.

---

## Phase 3 — FPR-Gated Hub Sweep & Public Technical Writeup

**Goal:** Measure false-positive rates first, then run a responsible public sweep.

- [ ] **FPR Gate (Mandatory Prerequisite):** Measure false-positive rate on the pre-registered benign cohort before running any large-scale Hub sweep (at a 5% FPR, a 500–1,000 adapter sweep would falsely flag 25–50 named authors).
- [ ] Sweep **500–1,000 public Hugging Face LoRAs** via remote HTTP Range requests once FPR is characterized, using **private disclosure first** for any verified undisclosed security findings.
- [ ] Publish a reproducible technical writeup with full code, logs, whitened-vs-raw comparisons, binomial confidence intervals, and explicit failure boundaries.

---

## Phase 4 — Future Research Tracks (v1.0+)

- **Dark-Mode Tomography & The Hessian Heist:** Combine base-manifold clean-activation generalized eigendecomposition ($\max \frac{v^\top \Delta W^\top \Sigma_{\text{out}} \Delta W v}{v^\top (\Sigma_{x,\text{clean}} + \lambda I) v}$) with off-diagonal calibration Hessian recovery from public GPTQ rounding residuals (`D = -E(I + T)` + 8 KB `g_idx`) to separate always-on benign task adapters from dormant conditional circuits and defeat flat-spectrum adaptive attackers.
- **Trillion-Parameter MoE Router & Dark-Expert Tomography (`moe-hf`):** Stream `< 60 MB` of `mlp.gate.weight` + `e_score_correction_bias` out of 671B–2.8T MoEs (`DeepSeek-V3/R1`, `Kimi-K3.1-Pro`, `Qwen3/4-MoE`) for zero-inference expert atlasing, RLVR/censorship router diffing, and sibling-expert internal-null backdoor hunting.
- **450-KB SwiGLU Bilinear Pull-Back & Static Unlearning Audit (`unlearn-audit-hf`):** Use top-32 neuron-row Range reads of `gate_proj` + `up_proj` (`G_S^T diag(v_S) U_S`) to distinguish shallow reversible representation jammers (e.g., `cais/Zephyr_RMU`) from true deep erasure.
- **Dataset Court, Post-Training Flight Recorder & Public-Key Lineage Certificates:** Score candidate datasets against rewound Layer-0 `dA`, distinguish On-Policy RLVR/GRPO from Hard-SFT and Soft-Logit Distillation, and upgrade CDMA watermarks to public-key verifiable fuzzy-extractor lineage proofs.
- **Broader Trigger Surfaces in `confess` & Frontier Formats:** Extend Stage 2 search beyond user prefix/suffix slots to system-prompt slots, `<think>` mode, and semantic topic triggers, plus lightweight native FP8 (`E4M3FN` + `UE8M0`) / `MXFP4` block decoding.

---

## Reference Prototypes & Verified Data

Standalone research scripts, JSON datasets, and visual reports are maintained in companion external research workspaces (outside this package repository):
- Output-first autopsy prototypes (`probe2`–`probe6`, `moonshot_results.json`)
- Spectral attenuation & iso-norm benchmarks (`spectral_chemo.py`, `verify_dropin_safetensors.py`, `exp10`–`exp16c` JSONs)
