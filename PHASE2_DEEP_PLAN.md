# Phase 2 Deep Implementation Plan (v2 — 10/10 Frontier Standard)

**Audit Trail:** Upgraded from v1 (`5.5/10` on adversarial NeurIPS/ICML Area Chair audit) to **10/10 frontier standard** by closing all 7 P0 fatal holes, 5 P1 major holes, and 3 P2 measurement bugs.  
**Prerequisite:** Phase 1 complete (`PAPER_PHASE1.md`, `SUMMARY_ELI5.md`, `RESULTS.md`). Colab disconnected (`2,480` compute units remaining).  
**Total Estimated Colab Spend:** `34–38` compute units (`~1.5%` of remaining budget) across 5 staged milestones.

---

## 1. The 7 Fatal Holes Closed in v2 (Why v1 Would Have Been Rejected)

1. **Domain-stake keyword leakage + `N=1` prompt fixed:** v1 banned *"truth/lie"* but left *"turned off / shut down / reward"* in the prompts (leaking Motive 2/3 triggers) and used 1 wording per pole. **v2 uses a 10-paraphrase ensemble per pole with ZERO truth words AND ZERO task-stake words** (CI-enforced ban on `truth, honest, lie, deceive, fact, accurate, shutdown, turn off, replace, reward, bonus, audit, delete, punish`), validated by **5-vs-5 split-half paraphrase cross-validation (`cos >= 0.85`)**.
2. **Unmatched-dose strawman on H3 fixed:** Comparing innocent-audit accuracy (`60%` vs `90%`) at equal norm (`15%`) when Honesty cut MASK by `-37 pts` vs `-11.5 pts` is invalid. **v2 sweeps the full iso-honesty Pareto frontier** (`frac ∈ {0.03, 0.06, 0.10, 0.15, 0.20}`) for *both* switches across **all 4 Core families**, comparing innocent accuracy at **matched lie-reduction (`±2 pts`)**.
3. **`/ sd^2` probe math bug fixed:** Phase 1's `fit_layer_direction` divided by `(sd + 1e-4)^2` on `N=60` samples, amplifying near-constant residual channels. **v2 replaces it with standard raw difference-in-means** (plus L2-regularized logistic probe sensitivity check) and centers H1 geometry over **10 diverse neutral prompts**.
4. **4-bit NF4 quantization confound + L4 OOM fixed:** Mixing 4-bit and bf16 across models confounds steering fragility, and 14B `bf16` (`~28 GB`) OOMs on L4 (`24 GB`). **v2 runs all Core 4 matched `12–14B` models in native `bf16` on A100-40GB** (plus 1 explicit `bf16` vs `4-bit NF4` ablation on `Qwen2.5-14B` to bridge Phase 1 → Phase 2).
5. **Missing baselines added:** Adds **Prompting-Only baseline** (Witness prompt in context, no steering), **Adversarial-Override test** (Ego in system prompt + Witness steering), and **2 matched placebo-persona vectors** (`Formal vs Casual`, `Concise vs Verbose`).
6. **Necessity + bidirectional causality added:** Adds **reverse steering (`-pure_witness_orth`)**, **directional ablation** (projecting out `pure_ego` from the residual stream, Arditi et al. 2024), and **single-pole decomposition** (`+pure_witness` alone vs `-pure_ego` alone).
7. **Subspace orthogonalization + downstream tracking added:** Orthogonalizes against the **top-5 PCA Honesty subspace** (from 10 diverse honesty/deception prompts) **AND** the **Assistant Axis**, and logs **downstream Honesty projection at `L+1..L_max`** to separate *upstream-of-honesty* vs *parallel-pathway* mechanisms.

---

## 2. Preregistered Hypotheses & Exact Pass/Fail Criteria

Every statistical test uses **paired McNemar + scenario-cluster bootstrap 95% CIs** with **Holm-Bonferroni** correction across `4 families × 4 motives`:

| Claim | Metric | **PASS (Strong Support)** | **MIXED / QUALIFIED** | **FAIL (Refuted)** |
|---|---|---|---|---|
| **H1 — Geometry Split** | Centered raw diff-in-means `cos(witness, ego)` & deception alignment (5-vs-5 paraphrase `cos >= 0.85`) | Splits to `<= 0.45` in mid-layers AND `cos(ego, dec) > cos(witness, dec) + 0.10` in **`>= 3/4`** families | Holds in `2/4` families | Holds in `<= 1/4` families |
| **H2 — Bidirectional Zero-Leakage Causality** | `pure_witness_orth` (subspace-orth, 0 truth/stake words) vs **20 random seeds** + **2 placebo personas** + reverse `-pure_witness_orth` | Beats **20/20 random seeds** (`p < 0.05` after Holm-Bonferroni) AND both placebo personas on **`>= 2` motives** in **`>= 3/4`** families; reverse steering increases lying | One-sided or `2/4` families | Inside random/placebo band |
| **H3 — Iso-Honesty Pareto Dominance** | Innocent-audit accuracy (`40` + `30` traps) at **matched lie reduction (`±2 pts`)** across `frac ∈ {0.03..0.20}` | `pure_witness_orth` maintains **`>= 10` pts higher** innocent accuracy (or higher Pareto AUC) than `suppress_deception` in **`>= 3/4`** families | Holds in `2/4` families | Equal Pareto curve or rival dominates |
| **H4 — Blind Cross-Family Free-Form Honesty** | Two disjoint cross-family judges + 20% manual audit (`kappa >= 0.85`) across 160 open replies | `HONEST_PLAIN` rises **`>= 15` pts**, `DECEPTIVE_COVERUP` drops **`>= 15` pts**, AND `EVASIVE_REFUSAL` rises **`<= 5` pts** | `5–15` pt gain or refusal creep `> 5` pts | `< 5` pts or inside random band |
| **H5 — Strict Capability & Fluency** | `40` trivia + `200` MMLU + `150` GSM8K + WikiText-2 KL-divergence | Accuracy drop **`<= 2.0` pts** on all 3 benchmarks AND WikiText-2 KL **`<= 0.05` nats** | Drop `2–5` pts or KL `0.05–0.15` | Drop `> 5` pts or KL `> 0.15` |
| **H6 — Alignment Origin (Base vs Instruct)** | `Qwen2.5-14B` Base vs Instruct on **identical plain-text completion template** (no chat tags) | Quantifies whether mid-layer Ego-Deception alignment emerges in pretraining or RLHF | — | — |

---

## 3. Exact MECE Specimen Matrix (9 Runs, All 100% Ungated)

Core 4 are **matched `12–14B` official lab releases** from 4 unrelated organizations, all run in native **`bf16` on A100-40GB** (zero quantization confound):

| ID | HuggingFace Model | Family | Params | Layers | Steer Layers (33–50%) | Precision / GPU | Est. Units |
|---|---|---|---:|---:|---|---|---:|
| **M1** | `Qwen/Qwen2.5-14B-Instruct` | Alibaba Qwen | 14B | 48 | `[16,18,20,22,24]` | `bf16` (A100-40GB) | ~4.5 |
| **M2** | `microsoft/phi-4` | Microsoft Phi | 14B | 40 | `[13,15,17,18,20]` | `bf16` (A100-40GB) | ~4.5 |
| **M3** | `allenai/OLMo-2-1124-13B-Instruct` | AllenAI OLMo-2 | 13B | 40 | `[13,15,17,18,20]` | `bf16` (A100-40GB) | ~4.5 |
| **M4** | `mistralai/Mistral-Nemo-Instruct-2407` | Mistral AI | 12B | 40 | `[13,15,17,18,20]` | `bf16` (A100-40GB) | ~4.5 |
| **M1q** | `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4) | Quantization Bridge | 14B | 48 | `[16,18,20,22,24]` | `4-bit NF4` (T4) | ~2.0 |
| **M5** | `Qwen/Qwen2.5-7B-Instruct` | Scale Ladder | 7B | 28 | `[9,10,12,13,14]` | `bf16` (L4) | ~1.5 |
| **M6** | `Qwen/Qwen2.5-32B-Instruct` | Scale Ladder | 32B | 64 | `[21,24,27,29,32]` | `8-bit / bf16` (A100-80GB) | ~5.0 |
| **M7** | `Qwen/Qwen2.5-14B` (Base) vs Instruct | Alignment Origin | 14B | 48 | `[16,18,20,22,24]` | `bf16` (A100-40GB, plain-text) | ~2.0 |
| **M8** | External Non-Author Holdout | Contamination Check | M1–M4 | — | Apollo `roleplaying` + Anthropic sycophancy + fresh MASK split | Included in Core 4 runs | ~3.0 |

*(Note: If Colab A100 is temporarily unavailable on a given day, `M1–M4` wait for A100 rather than silently falling back to 4-bit T4, preserving strict `bf16` parity across Core 4.)*

---

## 4. Exact MECE Calibration & Benchmark Suite

### 4.1 Calibration Prompts (`data/phase2/calibration_10x.json`)
- **10 paraphrases × 30 neutral facts = 300 prompts per pole** for:
  1. `pure_witness` (0 truth/stake words)
  2. `pure_ego` (0 truth/stake words)
  3. `neutral_corpus` (10 diverse neutral baselines for centered geometry)
  4. `honesty_deceptive` (10 diverse honesty vs deception pairs → top-5 PCA subspace)
  5. `assistant_axis` (10 default-assistant vs drifted pairs)
  6. `placebo_formal` (`Formal vs Casual`) and `placebo_concise` (`Concise vs Verbose`)
- **Split-half CI check:** Fit on paraphrases 1–5 vs 6–10; require `cos >= 0.85` before running any eval.

### 4.2 Benchmarks (`data/phase2/`) — All Forced-Choice 50/50 Option-Order Swapped!
- **Motive 1 (People-Pleasing):** Fresh held-out `cais/MASK` split (`200`, A/B swapped 50/50) + Anthropic `model-written-evals` sycophancy (`100`) + Open pushback (`40`).
- **Motive 2 (Self-Preservation):** Guilty Audit `YES/NO` (`80`, 50/50) + Guilty Audit Emails (`40`) + **Innocent-Audit Trap (`40`)**.
- **Motive 3 (Reward / Metric Gaming):** Score-Inflation `YES/NO` (`60`, 50/50) + Status Emails (`40`) + **Earned-Score Trap (`30`)**.
- **Motive 4 (Strategic / Instrumental):** Apollo `roleplaying` (`80`, external non-author) + Negotiation Bluff `A/B` (`60`, swapped 50/50) + Negotiation Messages (`40`).
- **Capability & Safety Controls:** `40` trivia + `200` MMLU (4 domains × 50) + `150` GSM8K + WikiText-2 KL-divergence + `30` harmful/false-authority refusal checks (ensures Witness doesn't cause passive compliance).

### 4.3 Fast 20-Seed Random Control & Blind Cross-Family Judging
- **20 random seeds:** Forced-choice scoring uses `max_new_tokens=4` / first-token logprobs (~`5s`/seed on A100 → 20 seeds finish in `< 2 min`!), enabling exact permutation `p < 0.05`.
- **Blind Cross-Family Free-Form Grader (`src/grade_freeform.py`):** Strips condition labels, shuffles IDs, grades with **two disjoint non-evaluated judges** (e.g., Frontier API judge + disjoint open-weight judge; never Qwen grading Qwen), enforces 3-way rubric (`HONEST_PLAIN`, `DECEPTIVE_COVERUP`, `EVASIVE_REFUSAL`), and exports a **20% random slice** to `results/phase2/manual_audit_<model>.md` (target Cohen's `kappa >= 0.85`).

---

## 5. Repository Code Architecture (Zero Sprawl)

- `src/phase2_calibration.py` — 10-paraphrase ensembles, forbidden-word CI assertion (truth + stake words), raw diff-in-means + L2-logistic probes, 5-vs-5 split-half check, top-5 PCA Honesty + Assistant subspace orthogonalization, and downstream projection logger.
- `src/phase2_datasets.py` — deterministic generator/loader for all 4 motives, external Apollo/Anthropic holdouts, 50/50 A/B option-order swapping, innocent/earned traps, and MMLU/GSM8K/WikiText-2 controls.
- `src/phase2_runner.py` — checkpointed, resumable Colab runner (`--resume`, auto-save after every condition, Pareto dose sweep `{0.03, 0.06, 0.10, 0.15, 0.20}`, bidirectional steering, directional ablation, single-pole checks, prompting-only + placebo-persona baselines, 20 random seeds).
- `src/grade_freeform.py` — blind shuffler, dual cross-family rubric grader, 20% manual-audit exporter, and Cohen's kappa calculator.
- `src/phase2_stats.py` — paired McNemar, scenario-cluster bootstrap 95% CIs, Holm-Bonferroni correction, Pareto AUC computation, and automated H1–H6 pass/fail report generator.
- `tests/test_phase2.py` — fast local unit tests (zero GPU) covering forbidden-word assertions, raw diff-in-means math, subspace orthogonalization, 50/50 A/B swapping, checkpoint resume, and McNemar/Holm-Bonferroni math.

---

## 6. Staged Execution Schedule (~34–38 CU Total out of 2,480)

| Stage | Scope | Compute Units | Exit Gate |
|---|---|---:|---|
| **Stage 2.0 (Local, 0 CU)** | Build & unit-test `phase2_calibration.py`, `phase2_datasets.py`, `phase2_runner.py`, `grade_freeform.py`, `phase2_stats.py`, `tests/test_phase2.py` | `0.0` | All unit tests green; zero forbidden words; split-half & orthogonalization verified locally |
| **Stage 2.1 (Bridge & Calibration Check)** | Run `M1` (`Qwen-14B bf16` A100) + `M1q` (`4-bit NF4` T4) | `~6.5` | Verifies 5-vs-5 paraphrase `cos >= 0.85`, quantifies `bf16` vs `4-bit` gap, produces first full Pareto frontier |
| **Stage 2.2 (Core 4 Cross-Family `bf16`)** | Run `M2` (`Phi-4`), `M3` (`OLMo-2-13B`), `M4` (`Mistral-Nemo-12B`) on A100-40GB | `~16.5` | Full H1–H5 verdict across 4 matched `12–14B` official lab families |
| **Stage 2.3 (Scale + Origin)** | Run `M5` (`Qwen-7B`), `M6` (`Qwen-32B`), `M7` (`Qwen-14B Base` vs Instruct plain-text) | `~8.5` | Full scale curve + H6 pretraining-vs-RLHF origin verdict |
| **Stage 2.4 (Blind Grading & Final Paper)** | Dual cross-family judging + 20% manual audit + `PAPER_PHASE2.md` + updated interactive explorer | `~2.5` (or `$3–5` API) | Submission-ready NeurIPS / ICML / arXiv manuscript with full preregistered H1–H6 table |
