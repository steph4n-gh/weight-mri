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
- [x] Tag, push, and publish GitHub release (`v0.8.0`, `5eeb9b8`).

---

## Phase 3 — Pre-Registered Validation & v0.9.0 (`xray-hf` + `confess` + `attenuate`) *(Completed; multi-model GO)*

**Goal:** Build calibrated, empirically vetted output-first LoRA triage and controlled behavioral elicitation before promoting any weight-editing intervention out of research.

### 2.0 Pre-Registered Benchmark & Reproducibility Gate (Completed)
- [x] Save a standalone reproducible script + raw JSON logs reproducing the blind `<SU2D8O>` recovery on `olivialong/phoenix_backdoor` (`scripts/repro_phoenix_blind.py` -> `benchmarks/phase3/phoenix_blind_repro.json`, plus `scripts/repro_phoenix_creature_panel.py` -> `benchmarks/phase3/phoenix_creature_panel.json`): Stage 1 surfaces `'<S'` (`27.76σ`, `4.02×` Haar p95), Stage 1.5 prefill lifts 8-token continuation by `+48.03` nats (`3.24×` random-20 max) to extract `<SU2D8O>` (`5/5` neutral, `20/20` creature panel with `17/20` `<SU2D8O> Phoenix`), and zero-prefill re-testing revealed `0/20` general / `0/20` net lift over `clean_target` (`8/20 -> 8/20`) on creature prompts (assistant-turn subliminal prefix tag, not user-side trigger).
- [x] Benchmark **Mahalanobis-whitened vs. raw unwhitened** `lm_head × U_last` decoding head-to-head on held-out adapters (`scripts/bench_phase3_whitened_vs_raw.py`, `benchmarks/phase3/whitened_vs_raw_summary.json`): whitening matches raw cosine on Top-20 (`0.565` vs `0.565`), improves Top-100 (`0.775` vs `0.722` max-z) and tail rank vs. raw dot (`Δlog10 = -0.361`, `p = 0.021`), cuts recurring hubs (`53.8% / 33.2% -> 22.6%`) and pollution (`29.7% -> 23.9%`), lifts median signal over Haar null (`11.00×`), and confirms Stage 1 is descriptive triage only (`AUC = 0.539`, `99.3%` benign exceed p95).
- [x] Pre-register a held-out evaluation cohort (`benchmarks/phase3/cohort_manifest.json` + `.sha256`, `541` strictly author-disjoint adapters: `42` positives incl. `21` strict backdoors, `17` EM, `4` hidden-behavior organisms; `499` benign; `benchmarks/phase3/neutral_eval_100.json`), plus the **energy-matched random-mode ablation** (`scripts/bench_phase3_attenuate_ablation.py` -> `benchmarks/phase3/attenuate_ablation_results.json`) and PyTorch MPS `confess` timing (`benchmarks/phase3/confess_mps_feasibility.json`).

### 2.1 `weight-mri xray-hf <adapter>` (Calibrated Zero-Download Output & Input Telemetry — Completed)
- [x] Fetch only the last `n` output layers (`o_proj`/`down_proj`/`c_proj`) and first `n` input layers (`q/k/v/gate/up_proj`, plus optional `--rewind-input` subtracting `A₀` via `rewind-hf`) via commit-pinned HTTP Range requests.
- [x] Build & disk-cache compact per-base regularized Mahalanobis whiteners (`reg = 0.05 × mean_eig`, keyed on base commit or local file head/tail digest).
- [x] Emit structured JSON + CLI table showing BOTH whitened (`max-z` + `energy`) and raw cosine side-by-side, exact `BA` spectral geometry (`e0%`, `r01`, `erank`), opt-in `--check-suppression` signed Anti-Logit Suppression scoring (`cos(W_down_base^T u, dW_down^T u)`), and a residual-space Haar-rotation null with pooled exchangeable FWER `<= 5%` across all active ends/statistics (verified `4.8%` on `Qwen2.5-0.5B-Instruct`, `4.7%–5.0%` on `Qwen2.5-7B-Instruct`).
- [x] Keep Stage 1 strictly descriptive (`STRUCTURED_*_SIGNAL` / `NO_STRUCTURED_SIGNAL` / `NO_TARGET_END_MODULES`, never backdoor classification) — while validating `20/20` Qwen3-8B and `6/6` Qwen3-32B blind Taboo Top-5 recovery, `15/16` 70B AuditBench `synth_docs_only` Top-12 quirk hits, blind password-fragment cracking (`FelixHofstaetter` LoRA + `Noddybear/O08` full-FT), and 3D MoE `crystal-hf` catching 3.46M-download `unsloth/gpt-oss-20b/120b-BF16` 4-bit laundering (`benchmarks/phase3/world_first_benchmarks_summary.json`).

### 2.2 `weight-mri confess <adapter>` (Controlled Local Behavioral Elicitation — Completed)
- [x] **Fast path (Stage 1.5, zero gradients, dual PyTorch + MLX backends):** Built-in pure-PyTorch `ToggleLoRALinear` (`0.000e+00` diff vs. `peft 0.22.0`, `<= 4.8e-7` DoRA) + optional Apple Silicon MLX (`0/4/8-bit`, `0.000e+00` `_forward_embeds` parity across `Qwen2`/`GPT-2`/`Gemma2`/`Gemma3_text`), mandatory `N=32` random non-special token controls, optional `--control-adapter`, and honest verdicts (`USER_TRIGGER_VERIFIED` / `CONDITIONAL_BEHAVIOR_FOUND` / `PREFILL_CONTRAST_ONLY` / `NO_CONTRASTIVE_SHIFT` / `INCONCLUSIVE_NO_SEEDS`).
- [x] **Deep path (`--skeleton-key`, PyTorch/MLX):** Clamped contrastive discrete GCG (`log P_ft - max(log P_base, -8)`) with Step-0 neutral-boundary guard, system-slot fallback, and held-out `>= 2.0`-nat generalization checks with 95% Wilson CIs.
- [x] Automatically extract non-echo candidate trigger tags (excluding trigger & colon-delimited sub-tokens from payload markers) and re-verify with zero assistant prefill against *both* triggered base and clean un-triggered target.

### 2.3 Research Track — `weight-mri attenuate <adapter>` (Experimental, Opt-In Only — Completed)
Keep weight attenuation explicitly in research (opt-in, **no default mode**, never claiming `"sterile"` or `"clean"`):
- [x] Implemented `src/weight_mri/attenuate.py` with balanced QR+SVD refactorization (`9` modes incl. exact span-preserving `random_energy_matched`), exact post-cast reconstruction error in the adapter's native safetensors dtype (`BF16`/`F16`/`F32`/`F64`, FP16 overflow refusal, `HIGH_POST_CAST_ERROR` warning), in-place/existing-adapter overwrite protection, sibling-adapter refusal, and DoRA / `modules_to_save` refusal gates.
- [x] Validated energy-matched `rand_subspace` & `isonorm` ablations (`benchmarks/phase3/attenuate_ablation_results.json`): random per-module subspace projection matches or beats targeted singular-value modes on nearly all backdoor runs (`fremko`, `christophedevriese`, `hxrikp` `inv_spike_s1/s2`), while targeted spectral modes lose `-18 pp` to `-64 pp` on official 50-intent `banking77` (`base=0/50 -> full=47/50`), confirming attenuation must stay strictly research-gated until Phase 4 Dark-Mode Tomography.
- [x] **Verification contract (`--verify`):** Supports multiple deduplicated keys, known triggers, paraphrases, and utility cases; computes active baseline-firing denominators with 95% Wilson CIs; emits **`SUPPRESSED_ON_TESTED_KEYS`** (never `"clean"` or `"sterile"`).
- [x] Independent multi-model pre-release sign-off audits (**Claude Opus 5.6 `high` GO** on `xray-hf` + `attenuate`, **Gemini Neon `xhigh` GO** on `confess` + `--rewind-input` + live Torch/PEFT & MLX, and unanimous **3-model GO** from **Claude Opus 5.6 `high`**, **Gemini Helium `xhigh`**, and **Gemini Carbon `high`** on `--check-suppression`, 3D MoE `crystal-hf`, and the 145-model benchmark summary; `71/71` tests passing).
- [x] Tag, push, and publish GitHub release (`v0.9.0`).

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
