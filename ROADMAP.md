# Weight MRI Roadmap

This roadmap tracks the path from **v0.7.0** (hardened remote weight forensics & PEFT LoRA inspection) to **v0.8.0+** (calibrated output-first LoRA triage, controlled behavioral confession, and pre-registered spectral attenuation research).

---

## Core Thesis & Positioning

Existing open-weight security tooling either stops at opaque anomaly scores or tries to guess secret input triggers from the front door (which fails against multi-token/random passphrases, MLP-only adapters, deep-layer edits, and frozen-Layer-0 backdoors). Meanwhile, basic remote HTTP `Range` full-model diffing and raw logit-lens decoding of abliterated checkpoints are becoming commodity.

Weight MRI's defensible moat is **PEFT-native supply-chain forensics** (whole-adapter integrity, seed-vs-learned similarity, commit-pinned provenance, and **calibrated/whitened** readouts) extended by an **output-first auditing workflow**:

1. **Stage 1 — Calibrated Output Weight Telemetry (CPU, zero forward passes):** Project final-layer singular directions (`U_last`) through a regularized Mahalanobis-whitened `lm_head` against a matched per-run random-direction null to surface candidate output vocabulary seeds even when `lm_head` is frozen and Layer 0 is untouched. *(Triage lens only: benign task adapters also produce large peaks on their task labels, so Stage 1 scores alone do not separate benign from malicious adapters.)*
2. **Stage 1.5 — Controlled 1-Token Prefill Elicitation (~0.2s local inference, zero gradients):** Prefill the assistant turn with top statically decoded output seeds on neutral questions and compare `target` vs. `base` (calibrated against benign-adapter and random-token prefill controls) to surface hidden conditional behaviors (`CONDITIONAL_BEHAVIOR_FOUND`, never an unverified "backdoor confirmed" label).
3. **Stage 2 — Contrastive Skeleton-Key Elicitation (optional local MLX/PyTorch):** Seed clamped contrastive GCG (`log P_ft - max(log P_base, -8)`) from Stage 1 output tokens on neutral prompt slots to elicit dormant circuits on unseen prompts without knowing the attacker's passphrase.
4. **Stage 3 — Experimental Spectral Attenuation (`attenuate`, research-gated):** Opt-in, no-default-mode spectral damping (`inv_spike_s1`, `inv_spike_s2`, targeted `notch`) for rank-concentrated adapters, verified against multiple independent keys, known triggers/paraphrases, and utility benchmarks — emitting `SUPPRESSED_ON_TESTED_KEYS` with confidence intervals, **never** "sterile" or "clean."

---

## Phase 1 — Release v0.7.0 (Immediate)

**Goal:** Close out all P0/P1 findings from the Claude Opus 5.6 (`high`) pre-release audit and ship `v0.7.0` cleanly.

- [x] Run Claude Opus 5.6 (`high`) read-only pre-release audit on the `v0.7.0` working tree and roadmap.
- [x] Close all Round 1 & Round 2 audit blockers (`EXACT_REUPLOAD_OR_CLONE` elementwise + PEFT regex scale verification, strict PEFT role parsing + non-layer/vision/multi-namespace integrity, Haar-random orthogonal-rotation X-ray null, CLI warning output, safetensors trailing-byte/gap rejection) and re-verify `pytest` + `git diff --check`.
- [x] Obtain Claude Opus 5.6 (`high`) **GO** sign-off (62/62 tests passing; 3.6% / 4.6% empirical X-ray null FPR across 1,557 rotations of 71 real adapters).
- [x] Commit, tag `v0.7.0`, push to `main`, and publish the GitHub release.

---

## Phase 2 — Pre-Registered Validation & v0.8.0 (`xray-hf` + `confess`)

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

## Phase 4 — Future Research Tracks (v0.9.0+)

- **Adaptive-Attacker-Proof Surgery:** Test `W_base` pretrained-subspace projection (`U_base^T ΔW V_base`) and public GGUF `.imatrix` activation-whitened spectra (`ΔW · diag(s)`) against attackers who intentionally flatten $\Delta W$'s unweighted singular values.
- **Broader Trigger Surfaces in `confess`:** Extend Stage 2 search beyond user prefix/suffix slots to system-prompt slots, Qwen3 `<think>` mode, and semantic topic triggers.
- **Full-Weight Outlier Excision & Frontier Format Extensions:** Package localized full-weight spectral cliff excision (proved on `Banking77 + Microsoft Lazarus`: `0/16 → 15/16` Banking77 recovery), plus lightweight native FP8 (`E4M3FN` + `UE8M0`) / `MXFP4` block decoding and byte-exact config/template wrapper attribution in `autopsy-hf`.

---

## Reference Prototypes & Verified Data

Standalone research scripts, JSON datasets, and visual reports are maintained in companion external research workspaces (outside this package repository):
- Output-first autopsy prototypes (`probe2`–`probe6`, `moonshot_results.json`)
- Spectral attenuation & iso-norm benchmarks (`spectral_chemo.py`, `verify_dropin_safetensors.py`, `exp10`–`exp16c` JSONs)
