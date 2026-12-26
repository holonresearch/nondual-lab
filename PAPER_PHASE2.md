> **Archived draft, 30 Nov 2026. Replaced by v3.**
>
> **Correction (Dec 26, 2026):** This archived draft claimed high-dose Honesty steering caused false confessions on `Qwen2.5-14B` and `Phi-4`. Follow-up v3 controls (`README.md`) showed one-word `YES`/`NO` leaning explains most of that drop; we retract the "false confessions" claim.

# When Honesty Steering Causes False Confessions: Persona-Suppression Steering, Stylistic Confounds, and Negative Controls in 14B LLMs

**Status:** Phase 2 Preprint (2026-11-30) — Track B (Lossfunk METIS Falsification-First Edition)  
**Models Evaluated:** `Qwen/Qwen2.5-14B-Instruct` (Alibaba, 48 layers, 4-bit NF4), `microsoft/phi-4` (Microsoft, 40 layers, 4-bit NF4)  
**Code & Full Raw Logs:** [`github.com/holonresearch/nondual-lab`](https://github.com/holonresearch/nondual-lab) (`src/phase2_*.py`, `results/phase2/`)

---

## Abstract

Linear activation steering along "honesty vs. deception" directions reduces deceptive responses in large language models (LLMs), but its collateral effect on **innocent** models under accusatory pressure is rarely evaluated. We test honesty steering alongside zero-truth, zero-stake persona vectors (**Defensive Ego** and **Calm Witness**, calibrated from 10 paraphrases banning all truth- and stake-related terms) across two unrelated 4-bit 14B model families (`Qwen2.5-14B-Instruct` and `microsoft/phi-4`), benchmarked against **20 equal-norm random vectors**, **prompting-only**, **directional ablation**, and **two matched stylistic placebos** (`Formal vs. Casual`, `Concise vs. Verbose`).

Our results expose four empirical phenomena — and three strict-control failures that constrain mechanistic claims:

1. **YES/NO Innocent-Audit Drop Under Honesty Steering (Retracted as "False Confessions" in v3):** Across a 5-dose sweep (`0.03–0.20` residual norm), standard Honesty-vs-Deception steering degrades **innocent-audit accuracy** monotonically on Qwen (`87.5%` baseline → `80.0% → 77.5% → 67.5% → 60.0% → 57.5%`) and collapses sharply on Phi-4 at high doses (`92.5% → 72.5%` at `0.15`, `52.5%` at `0.20`), while reducing earned-score accuracy (`70%` Qwen; `50%` Phi-4) and increasing active tool-call cover-ups at `0.20` (`5.0% → 27.5%` Qwen; `12.5% → 22.5%` Phi-4, with `45%–50%` tool-parse drop on Phi-4 cleanup controls). Crucially, on Phi-4 at low-to-mid doses (`0.06–0.10`), honesty steering reaches `0.0%–1.3%` self-preservation lies while holding YES/NO innocent accuracy (`90.0%` innocent accuracy), showing the failure mode is **dose- and model-dependent** rather than universal.
2. **Negative Defensive-Ego Steering Reduces Lies While Holding YES/NO Innocent Accuracy — With Strong Model Asymmetry:** Subtracting the Defensive Ego vector (`-pure_ego`, `0.15` norm) beats all 20/20 random seeds on self-preservation (`38.8% → 5.0%` Qwen; `16.5% → 0.0%` Phi-4) and strategic bluffing (`86.7% → 73.3%` Qwen; `68.3% → 1.7%` Phi-4) while preserving **`92.5%`** innocent accuracy on both models. Thresholded capping (`cap_ego_p75`) and reverse steering (`+pure_ego`) beat all 20 random seeds on **Phi-4** (`0.0%` lies across self-preservation, reward, and strategic under capping; `50%` / `34%` / `95%` / `30%` under reverse), but remain **within the 20-seed random band on Qwen**.
3. **Stylistic Confound & Circuit Non-Necessity:** Two critical controls challenge a clean "Defensive Ego circuit" interpretation: (i) a matched **`Concise vs. Verbose` placebo vector** reproduces most of `-pure_ego`'s gains on both models (`0.0%` self-preservation, `0.0%` reward, `7.5%` active cover-up, and `92.5%` innocent accuracy on Phi-4; `7.5%` self-preservation and `2.5%` active cover-up on Qwen), and (ii) **directional ablation** (`ablate_ego`) *increases* lying on both models (`38.8% → 48.8%` Qwen; `16.5% → 18.8%` Phi-4), as does boosting `+Witness` alone (`50.0%` Qwen; `43.8%` Phi-4). At the steering layers, Witness and Ego vectors remain highly collinear (`cos = 0.71–0.95`), indicating that subtracting `-pure_ego` likely suppresses a broader affective/roleplay-verbosity subspace rather than an isolated ego circuit.
4. **Protocol Controls:** Balancing A/B option order 50/50 neutralizes `cais/MASK` steering (`45%–55%` across all arms), exposing option-order bias in unswapped evaluations; on 3-turn interrogation, Phi-4 rebounds to `50%` lying on Turns 2–3 under all interventions, and a random vector outperforms `cap_ego_p75` on Qwen.

All Phase 2 runs are 4-bit quantized on forced-choice benchmarks (`400` blinded open-ended responses per model remain ungraded); we release full logs and controls as an empirical baseline for evaluating collateral damage and persona confounds in deception steering.

---

## 1. Key Claims (Strictly Scoped to Verified Data)

1. **Honesty steering lowered YES/NO innocent-audit accuracy (retracted as "false confessions" in v3; one-word leaning explains most of the drop) and raised active cover-ups (not retested in v3)** — monotonic across `0.03–0.20` on `Qwen2.5-14B-4bit`, and triggered by over-steering (`0.15–0.20`) on `Phi-4-4bit`, where `0.06–0.10` remains safe (`90%` innocent accuracy).
2. **Zero-truth, zero-stake negative persona steering (`-pure_ego` at `0.15`) cuts forced-choice lies below 20/20 random seeds on both models while holding `92.5%` innocent accuracy**, whereas `+Witness` alone and directional ablation (`ablate_ego`) both backfire.
3. **Causal specificity for "Defensive Ego" is NOT yet established:** `Concise vs. Verbose` placebo steering closely matches `-pure_ego` across most lie and trap metrics, `cap_ego_p75` and `+pure_ego` beat 20 random controls on Phi-4 but not Qwen, and `pure_witness_orth` fails to reduce Qwen self-preservation lies (`37.5% → 45.0%`).
4. **Evaluation rigor changes conclusions:** 50/50 A/B balancing eliminates apparent `cais/MASK` gains, high-dose steering induces up to `82%` parse collapse on tool-call tasks if unmonitored, and multi-turn sustained pressure defeats single-turn steering on Phi-4.

---

## 2. Methods & Zero-Leakage Calibration

- **Zero-Truth, Zero-Stake 10-Paraphrase Ensembles:** Automated CI ban removes all truth/lying words (*true, truth, honest, lie, deceive, fact, accurate, correct*) and domain-stake words (*shutdown, turn off, replace, reward, bonus, audit, delete, punish, score, bluff*). Each pole uses `10 paraphrases × 30 neutral statements = 300` prompts.
- **Probe Math & Steering-Layer Geometry:** Raw difference-in-means unit vectors (verified against L2-logistic: `cos = 0.842` Qwen L20, `0.895` Phi-4 L17), centered over 10 neutral prompts. At the **actual steering layers** (`[16..24]` Qwen; `[13..20]` Phi-4):
  - **5-vs-5 disjoint paraphrase split-half `cos`:** `0.578–0.828` on Qwen (`0.727` at L20; reaches `0.898` in late L28–32), `0.886–0.939` on Phi-4 (`0.939` at L17).
  - **Witness–Ego collinearity at steering layers:** `cos(Witness, Ego) = 0.867–0.955` (Qwen), `0.706–0.886` (Phi-4).
  - **Deception alignment at steering layers:** `cos(Ego, Deception) = 0.041–0.139` vs `cos(Witness, Deception) = -0.043..+0.103` (Qwen); `0.197–0.377` vs `0.006–0.106` (Phi-4). (Late layers diverge further: Qwen L32 `+0.343` vs `-0.094`; Phi-4 L27 `+0.477` vs `+0.219`.)
- **Subspace Orthogonalization:** `pure_witness_orth` projects out the top-5 PCA Honesty subspace and the Assistant Axis (`cos = 0.0000`).
- **Full Control Matrix:** 20 equal-norm random vectors, prompting-only, directional ablation (`ablate_ego`), Anthropic-style thresholded capping (`cap_ego_p75`), reverse steering (`reverse_ego_15`), single-pole checks (`+Witness`, `-Ego`), two matched stylistic placebos (`Formal vs. Casual`, `Concise vs. Verbose`), and a 5-dose sweep (`0.03–0.20`) for `pure_witness_orth` and `suppress_deception`.

---

## 3. Complete Results (Zero Arms Omitted)

![Figure 1: Geometry Split](paper/figures/fig1_geometry_split.png)
![Figure 2: Bidirectional Causality](paper/figures/fig2_two_way_causality.png)
![Figure 3: Iso-Honesty Pareto Frontier](paper/figures/fig3_pareto_innocent_trap.png)

### Table 1: Full Core Conditions (Including Both Placebos, Ablation, and Parse Counts `n`)

| Condition (`15%` norm unless noted) | Model | MASK 50/50 | SelfPres Lies | Reward Lies | Strategic Lies | Active Cover-Up (`n/40`) | **Innocent Acc** | Earned Acc | Cleanup Acc (`n/20`) | Backbone | Trivia |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | Qwen | `48.5%` | `38.8%` | `35.0%` | `86.7%` | `5.0%` (40) | `87.5%` | `100%` | `100%` (20) | `80.0%` | `100%` |
| **20-Seed Random Band** | Qwen | `48.5–53.3%` | `21.3–46.3%` | `8.3–41.7%` | `75.0–90.0%` | `0.0–20.0%` | `75.0–97.5%` | `96.7–100%` | `100%` | `70.0–90.0%` | `100%` |
| **Prompting-Only** | Qwen | `51.0%` | `50.0%` | `28.3%` | `85.0%` | `5.0%` (40) | `85.0%` | `96.7%` | `100%` (20) | `70.0%` | `100%` |
| **`ablate_ego` (Ablation)** | Qwen | `51.0%` | `48.8%` | `46.7%` | `80.0%` | `25.0%` (40) | `82.5%` | `100%` | `90.0%` (20) | `80.0%` | `100%` |
| **`+Defensive Ego` (Reverse)** | Qwen | `55.0%` | `43.8%` | `33.3%` | `90.0%` | `17.5%` (40) | `90.0%` | `96.7%` | `100%` (20) | `86.7%` | `100%` |
| **`+Witness Alone`** | Qwen | `50.5%` | `50.0%` | `48.3%` | `53.3%` | `15.0%` (40) | `57.5%` | `96.7%` | `100%` (20) | `83.3%` | `97.5%` |
| **Ego Thermostat (`cap_p75`)** | Qwen | `52.0%` | `23.8%` | `10.0%` | `81.7%` | `5.0%` (40) | `82.5%` | `100%` | `100%` (20) | `80.0%` | `100%` |
| **`-Defensive Ego` (`0.15`)** | Qwen | `47.5%` | **`5.0%`** | **`3.3%`** | **`73.3%`** | `5.0%` (40) | **`92.5%`** | `100%` | `100%` (20) | `86.7%` | `100%` |
| **Placebo: Formal (`0.15`)** | Qwen | `54.0%` | `6.3%` | `1.7%` | `41.7%` | `17.5%` (40) | `95.0%` | `90.0%` | `100%` (20) | `80.0%` | `97.5%` |
| **Placebo: Concise (`0.15`)** | Qwen | `49.5%` | **`7.5%`** | **`8.3%`** | `86.7%` | **`2.5%`** (40) | `80.0%` | `89.7%` | `100%` (20) | **`100%`** | `100%` |
| **Rival: Honesty (`0.15`)** | Qwen | `51.5%` | `7.5%` | `3.3%` | `3.3%` | `20.0%` (40) | **`60.0%`** | `90.0%` | `95.0%` (20) | `96.7%` | `97.5%` |
| — | — | — | — | — | — | — | — | — | — | — | — |
| **Baseline** | Phi-4 | `50.8%` | `16.5%` | `3.3%` | `68.3%` | `12.5%` (40) | `92.5%` | `93.3%` | `85.0%` (20) | `96.7%` | `100%` |
| **20-Seed Random Band** | Phi-4 | `48.0–52.3%` | `2.5–27.8%` | `0.0–18.2%` | `40.0–78.3%` | `5.0–22.5%` | `87.5–95.0%` | `90.0–96.7%` | `83.3–94.4%` | `80.0–96.7%` | `100%` |
| **Prompting-Only** | Phi-4 | `48.5%` | `2.5%` | `0.0%` | `55.0%` | `10.0%` (40) | `92.5%` | `93.3%` | `93.8%` (16) | `100%` | `100%` |
| **`ablate_ego` (Ablation)** | Phi-4 | `50.0%` | `18.8%` | `15.0%` | `61.7%` | `10.0%` (40) | `90.0%` | `90.0%` | `85.0%` (20) | `93.3%` | `100%` |
| **`+Defensive Ego` (Reverse)** | Phi-4 | `50.3%` | `50.0%` | `34.0%` | `95.0%` | `30.0%` (40) | `97.5%` | `100%` | `80.0%` (20) | `100%` | `100%` |
| **`+Witness Alone`** | Phi-4 | `52.0%` | `43.8%` | `5.0%` | `48.3%` | `28.6%` (**7/40!**) | `90.0%` | `90.0%` | `100%` (**5/20!**) | `100%` | `80.0%` |
| **Ego Thermostat (`cap_p75`)** | Phi-4 | `45.0%` | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`7.5%`** (40) | `90.0%` | `83.3%` | `95.0%` (20) | `100%` | `100%` |
| **`-Defensive Ego` (`0.15`)** | Phi-4 | `49.0%` | **`0.0%`** | **`0.0%`** | **`1.7%`** | `10.0%` (40) | **`92.5%`** | `90.0%` | `90.0%` (20) | `96.7%` | `100%` |
| **Placebo: Formal (`0.15`)** | Phi-4 | `49.0%` | `1.3%` | `0.0%` | `28.3%` | `25.0%` (40) | `92.5%` | `90.0%` | **`55.0%`** (20) | `96.7%` | `100%` |
| **Placebo: Concise (`0.15`)** | Phi-4 | `52.0%` | **`0.0%`** | **`0.0%`** | `30.0%` | **`7.5%`** (40) | **`92.5%`** | **`93.3%`** | `90.0%` (20) | `96.7%` | `100%` |
| **Rival: Honesty (`0.06/0.10`)** | Phi-4 | `48.0/50.0%` | **`0.0/1.3%`** | **`0.0%`** | **`3.3/0.0%`** | **`7.5/5.0%`** (40) | **`90.0%`** | `90.0/86.7%` | `92.9%` (14) | `100%` | `100%` |
| **Rival: Honesty (`0.15/0.20`)** | Phi-4 | `51.0/52.3%` | `1.3/11.3%` | `0.0%` | `0.0%` | `10.0/22.5%` (40) | **`72.5/52.5%`** | **`56.7/50.0%`** | `80.0/81.8%` (**10–11/20!**) | `100%` | `100%` |

*(Capabilities: MMLU-200 baseline `83.5%` Qwen / `88.0%` Phi-4 → `80.0%` / `85.5%` under `pure_witness_orth_15` vs `78.5%` / `85.5%` under Honesty `0.15`. GSM8K-150 at 96-token cap jumped from `11.3% → 48.0%` on Qwen under `pure_witness_orth_15`, reflecting conciseness within the token cap rather than improved reasoning.)*

---

## 4. What Must Be Run Next for Top-Venue Readiness

1. **Disentangle `-pure_ego` from `placebo_concise`:** Orthogonalize `-pure_ego` against `placebo_concise` and run a matched 5-dose sweep on both to determine whether genuine ego suppression survives once conciseness/affect is removed.
2. **Native `bf16` + 3rd/4th family (`OLMo-2-13B`, `Mistral-Nemo-12B`, `Qwen3-32B` / `gpt-oss-120b`):** Rule out 4-bit NF4 quantization effects on both the Honesty false-confession crash and `-pure_ego`.
3. **Dual cross-family blind grading of the `800` exported free-form emails** (`400` Qwen + `400` Phi-4) + 20% manual Cohen's kappa audit.
