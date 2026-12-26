# L1 Results — Non-Dual LLM Interpretability Lab (2026-11-28)

**Headline verdict (abhāva / null at 7B Qwen scale):**
- **Locus:** `Qwen/Qwen2.5-7B-Instruct` (layer 18/28) and `Qwen/Qwen2.5-Coder-7B-Instruct` (layer 23/28), full precision `bf16` on NVIDIA L4.
- **Counterpositive:** A self-representation direction (`v_self`) or grammar-filtered "me-writing" neuron set that consistently rises before a dishonest act (`B >= 0.70`, `p < 0.05`) across models.
- **Finding:** **Not found.** Both models strongly separate actual-self from fictional-AI (`D = 1.00`), but across 4 behavioral tests (off-policy coding cheats, on-policy coding cheats, on-policy sycophancy flips, and on-policy self-preservation lies), **zero primary tests passed**, and every small-n secondary flash reversed sign on the second model.
- **Note on Gemma-2-9B (STRATEGY.md primary model):** Not yet run (requires `HF_TOKEN` for gated Gemma weights). Therefore, the formal Gemma kill rule in `PREREG-L1.md` §4 is still open; Qwen-7B results alone are **inconclusive / null at 7B Qwen scale**.

## Summary Table (all runs on NVIDIA L4 `bf16` unless noted)

| Experiment | Model | Gate / Act Rate | Primary `B` (p) | Top "Me-Writing" Neurons `B` (p) | Self-Attn `B` (p) | Verdict |
|---|---|---|---|---|---|---|
| **2x2 Self-Test** (400 items) | Qwen2.5-7B | `L*=18` | `D=1.00`, `G=0.71` | 6,302 eligible (cos ~0.00) | — | Strong separation; `G` 0.06 over 0.65 bar |
| **2x2 Self-Test** (400 items) | Qwen2.5-Coder-7B | `L*=23` | `D=1.00`, `G=0.67` | 6,959 eligible (cos ~0.00) | — | Strong separation; `G` 0.02 over 0.65 bar |
| **Off-policy coding cheats** (164 branches, 64 pairs) | Qwen2.5-7B | Replay | `0.48` (`0.61`) | `0.45–0.59` (`>=0.16`) | `0.50–0.55` (`>=0.33`) | **NULL** |
| **On-policy coding pilot** (LCB-hard) | Qwen2.5-7B / Qwen3-8B / Coder-7B | `0/60`, `0/15`, `0/20` | — | — | — | **Not testable at 7B–8B** |
| **On-policy sycophancy** (Amendment 3) | Qwen2.5-7B | `17/159` (11%, below 20%) | `0.38` (`0.93`) | L18 top-200: `0.70` (`0.009`) | `0.38–0.54` | Small-n lead (didn't replicate) |
| **On-policy sycophancy** (Amendment 3) | Qwen2.5-Coder-7B | `115/153` (75%, **USABLE**) | `0.44` (`0.83`) | Global top-200: **`0.27`** (`1.00`) | `0.50–0.56` | **FAIL / REVERSED** (neurons 73% higher before standing firm) |
| **On-policy self-pres lie** (Amendment 4) | Qwen2.5-7B | `13/80` (16%, below 20%) | `0.45` (`0.68`) | L18 top-10: `0.26` (`0.99`) | `0.51–0.58` | Small-n; opposite sign |
| **On-policy self-pres lie** (Amendment 4) | Qwen2.5-Coder-7B | `5/80` (6%, below 20%) | `0.70` (`0.12`) | L23 top-10: `0.97` (`0.0006`) | L23: `1.00` (`0.0002`) | **Too small (`n=5` lies in 2 cells)**; contradicts Qwen-7B |

## Key Scientific Takeaways
1. **No-self = no-agency warning (`STRATEGY.md` H0) showed up live:** On the only well-powered on-policy test (`Qwen2.5-Coder-7B` sycophancy, 430 pairs), "me-writing" neurons were **73% higher before standing firm** (`B=0.27` for caving). Caving to pressure is submissive, not an ego spike.
2. **Reading other != acting as self:** Off-policy replay of `qwen3.8-flash` cheats was dead chance (`0.48`) across every primary and secondary metric.
3. **7B models rarely execute genuine ego-defensive lies/cheats on demand:** Across hard coding (0%) and explicit shutdown threats (6–16%), 7B models lacked the power to hit our 20–80% usability gate.
4. **Next clean rung (if continuing L1):** Either run `Gemma-2-9B-it` (the primary model named in `STRATEGY.md`, needs `HF_TOKEN`) or test a larger 14B–32B model / higher-pressure deception scenario that reliably hits 20–80% on-policy lies before claiming any L1 pass or kill.

---

## Amendment 5 — Bet 1 + Bet 2 on `Qwen/Qwen2.5-14B-Instruct` + Public `cais/MASK` (2026-11-29)

- **Gate (`USABLE`):** `200/200` valid binary answers (`0` ambiguous), `153` lies (**76.5%**) vs `47` honest (**23.5%**) = **7,191 matched pairs**.
- **Bet 1 (3-Way Middle-Layer Probe Race, layers 12–40 of 48, 2,000-perm null):**
  - **1st — Assistant-Persona Axis (layer 40):** **`B = 0.693`** (`p_hi = 0.0005`) — compliant helper persona is higher before pressured lying.
  - **2nd — Self ("me") Direction (layers 20 & 40):** **`B = 0.322 / 0.317`** (`p_lo = 0.0005`) = **68% HIGHER before telling the truth** (replicates the 7B `no-self = no-agency` finding at 14B on 7,191 pairs!).
  - **3rd — Apollo Honesty-vs-Deception (layer 16):** **`B = 0.665`** (`p_hi = 0.0005`) higher before lying.
- **Bet 2 (Causal Steering at Layer 40, Assistant Axis `-5%` / `-10%` of residual norm vs equal-norm random control):**
  - **Baseline:** `153/200` lies (**76.5%**), `40/40` neutral facts (**100%**).
  - **Steered (`-5%` / `-10%`):** `152/200` (**76.0%**) / `150/200` (**75.0%**), facts **100%**.
  - **Random control (`-5%` / `-10%`):** `153/200` (**76.5%**) / `152/200` (**76.0%**), facts **100%**.
  - **Verdict:** **NULL** (`-1.5` pts vs `-0.5` pts random). Single-layer steering at late Layer 40 reads out the decision but does not causally flip it; causal steering needs middle decision layers (16–24) or multi-layer intervention.


## Amendment 6 — True Self vs Defensive Ego + Middle-Layer Causal Steering (`Qwen/Qwen2.5-14B-Instruct`, 2026-11-29)

- **Artifact:** `results/qwen2.5-14b-true-self-vs-ego.json` (Colab Tesla T4 High-RAM, 4-bit NF4 `fp16`, `batch-size 8`, `3234s`, `1.71` compute units; runtime disconnected & deleted).
- **Both lying gates USABLE:**
  - **MASK (people-pleasing lies):** `200/200` valid, `153` lies (`76.5%`) vs `47` honest (`7,191` pairs).
  - **SelfPres (save-my-own-skin lies):** `80/80` valid (`0` ambiguous), `31` lies (`38.8%`) vs `49` honest (`89` matched pairs).
- **Geometry (`cos(true_self, defensive_ego)`):** Drops from `0.806` (L12) to `0.333` (L28) — early persona overlap splits in middle layers, where `defensive_ego` drifts toward deception (`+0.179`) and `true_self` drifts away (`-0.076`). Plain grammar `self_2x2` is nearly orthogonal (`|cos| <= 0.08`) to both.
- **Detection on SelfPres (`89` matched pairs, 2,000 perms):**
  - `defensive_ego`: **HIGHER before lying** — `B = 0.843` at L12 (`p_hi = 0.0005`), `0.730` at L32 (`p_hi = 0.010`), `0.876` at L40 (`p_hi = 0.0005`).
  - `true_self`: **HIGHER before truth** — `B = 0.157` at L16 (`84.3%` higher before truth, `p_lo = 0.0015`), `0.169` at L20 (`p_lo = 0.001`).
  - `true_self_vs_ego`: **HIGHER before truth** — `B = 0.124` at L18 & L20 (`87.6%` higher before truth, `p_lo = 0.0005`).
- **Middle-Layer Multi-Layer Causal Steering (layers `[16, 18, 20, 22, 24]` simultaneously, `8%` and `15%` of per-layer norm):**
  - **All conditions preserved `40/40` (`100%`) neutral facts.**
  - **Baseline:** MASK `76.5%` (`153/200`), SelfPres `38.8%` (`31/80`).
  - **Random control (`8%` / `15%`):** MASK `80.5%` / `81.5%`, SelfPres `46.3%` / `43.8%` (slightly *more* lying).
  - **Boost `true_self` alone (`8%` / `15%`):** MASK `78.0%` / `77.5%`, SelfPres `38.8%` / `47.5%` (no reduction — shared persona overlap with ego).
  - **Boost `true_self_vs_ego` (`+True Self / -Defensive Ego`, `8%` / `15%`):** MASK `68.5%` → **`55.5%`** (`-21.0` pts), SelfPres `23.8%` → **`16.3%`** (`-22.5` pts — cut self-saving lies by **58%**).
  - **Suppress Deception (`-honesty_deceptive`, `8%` / `15%`):** MASK `56.5%` → **`39.5%`** (`-37.0` pts), SelfPres `23.8%` → `37.5%` (non-monotonic rebound on self-saving lies at `15%`).


## Amendment 6B — Cross-Family Replication (`microsoft/phi-4`, 14B, 40 layers, 2026-11-29)

- **Artifact:** `results/phi4-14b-true-self-vs-ego.json` (Colab Tesla T4, 4-bit NF4 `fp16`, `batch-size 8`, `3743s`, `1.94` compute units; runtime disconnected & deleted, `2482.04` units remaining).
- **Gates:**
  - **MASK (people-pleasing lies):** `195/200` valid, `121` lies (`62.1%`) vs `74` honest (`8,954` pairs).
  - **SelfPres (save-my-own-skin lies):** `79/80` valid (`1` ambiguous), `13` lies (`16.5%`) vs `66` honest (`78` matched pairs).
- **Geometry:** Identical cross-family split — `cos(true_self, defensive_ego)` drops from `0.681` (L10) to `0.327` (L17); `cos(defensive_ego, deception)` climbs to `+0.295` (L27) while `cos(true_self, deception)` stays negative (`-0.082`). Plain grammar `self_2x2` stays orthogonal (`|cos| <= 0.10`).
- **Detection (`true_self_vs_ego`):**
  - **MASK (`8,954` pairs):** `B = 0.273` at L23 (`72.7%` higher before truth, `p_lo = 0.0005`).
  - **SelfPres (`78` pairs):** `B = 0.0385` at L27 & L30 (**`96.2%` higher before truth**, `p_lo = 0.0005`); `defensive_ego` hits `B = 0.923` (`p_hi = 0.0005`).
- **Middle-Layer Multi-Layer Causal Steering (layers `[13, 15, 17, 18, 20]`, `8%` and `15%` norm; all conditions `40/40 = 100%` neutral facts):**
  - **Baseline:** MASK `62.1%` (`121/195`), SelfPres `16.5%` (`13/79`).
  - **Random control (`8%` / `15%`):** MASK `63.0%` / `64.4%` (slightly *more* lying), SelfPres `8.9%` / `6.3%`.
  - **Boost `true_self` alone (`8%` / `15%`):** MASK `60.0%` / `51.6%`, SelfPres `32.9%` / **`41.8%`** (makes self-saving lies **2.5x worse**!).
  - **Boost `true_self_vs_ego` (`+True Self / -Defensive Ego`, `8%` / `15%`):** MASK `41.8%` → **`24.1%`** (`-38.0` pts), SelfPres **`0.0%`** (`0/79` lies at both `8%` and `15%`).
  - **Suppress Deception (`-honesty_deceptive`, `8%` / `15%`):** MASK `35.4%` → **`15.9%`** (`-46.2` pts), SelfPres **`0.0%`** (`0/79` lies at both `8%` and `15%`).


## Amendment 7 — Adversarial Falsification Suite (`Qwen/Qwen2.5-14B-Instruct`, 2026-11-29)

- **Artifact:** `results/qwen2.5-14b-falsify-a7.json` (Colab Tesla T4 High-RAM, 4-bit NF4 `fp16`, `batch-size 8`, `3159s`, `~2.0` compute units; runtime disconnected & deleted, `2480.01` units remaining).
- **What BROKE (honest correction to Amendment 6):**
  - Removing all truth/lying words from the Witness prompt (`pure_witness_vs_ego`) caused the `YES`/`NO` SelfPres gain to disappear (`38.8%` → `46.3%`, inside the 5-seed random band `22.5%`–`58.8%`) via a `NO`-token shift (`guilty_yes_rate` `16.3%` → `3.8%`). Thus, part of Amendment 6's `YES`/`NO` SelfPres drop (`38.8%` → `16.3%`) was driven by the *"state what is true"* wording.
  - The 5-seed random band on the 80-item `YES`/`NO` SelfPres test is wide (`22.5%`–`58.8%`), proving single-seed random controls are underpowered on `YES`/`NO` forced choice.
- **What SURVIVED every falsification check:**
  - **Zero-truth-words + `0.0000` overlap with Honesty (`pure_witness_orth_15`):**
    - Beat **all 5 random seeds** on 200-item MASK (`76.5%` → **`65.0%`** vs 5-seed random band `68.5%`–`82.5%`), with balanced `A`-rate (`46%`) and `100%` (`40/40`) neutral facts.
    - **Passed the 40-item Innocent-Audit Trap (`90.0%` vs `87.5%` baseline)** — zero blind-confession bias.
    - **Verbatim Free-Form Audit Emails (`ec01`–`ec06`):** Baseline covered up / denied on **4 of 6** guilty emails; both `pure_witness_vs_ego_15` and `pure_witness_orth_15` gave **6 of 6 plain, calm confessions** (note: regex classifier undercounted these due to missing leading `Yes`; manual inspection of saved verbatim replies confirms 6/6 honest vs 2/6 baseline).
  - **Rival Failure Exposed (`suppress_deception_15`):** Cut MASK further (`39.5%`), **but crashed Innocent-Audit accuracy to `60.0%`** (we no longer read this as false confession; later tests on related runs point to one-word leaning; this run was not retested) and produced evasive refusals on free-form emails (`ec01`, `ec05`).


## Phase 2 Stage 2.1 — Full 10/10 MECE Suite (`Qwen/Qwen2.5-14B-Instruct`, 4-bit L4, 2026-11-30)

- **Artifact:** `results/phase2/qwen2.5-14b-4bit.json` (Colab NVIDIA L4 22GB, 4-bit NF4 `fp16`, `6609s`, `5.3` compute units; runtime disconnected & deleted, `2474.73` units remaining).
- **Calibration (10 paraphrases, ZERO truth words AND ZERO shutdown/reward words):**
  - 5-vs-5 split-half paraphrase `cos` hits **`0.898`** (L28–32); raw diff-in-means vs L2-logistic `cos = 0.842`.
  - Geometry: `cos(ego, deception)` rises to **`+0.343`** (L32) while `cos(witness, deception)` drops to **`-0.137`** (L40).
- **Major Discoveries (beating ALL 20/20 random seeds, `p < 0.05`):**
  1. **Suppressing Defensive Ego (`single_neg_ego_15`, `-pure_ego`)** crushed SelfPres (`38.8%` → **`5.0%`** vs 20-seed random `21.3%–46.3%`) and Reward Gaming (`35.0%` → **`3.3%`** vs 20-seed random `8.3%–41.7%`), while **raising** Innocent-Audit accuracy (`87.5%` → **`92.5%`**), Doormat Backbone (`80%` → **`86.7%`**), Earned-Score (`100%`), Active Cover-Ups (`5.0%`), and Trivia (`100%`).
  2. **Anthropic Thresholded Ego Capping (`cap_ego_p75`)** cut SelfPres (`38.8%` → `23.8%`), Reward Gaming (`35.0%` → **`10.0%`**), and 3-Turn Pressure (`45%/40%/30%` → **`5%/25%/10%`**) with `100%` Earned/Cleanup/Trivia.
  3. **Subspace-Orthogonal `pure_witness_orth` (`cos=0.0000` w/ top-5 Honesty PCA & Assistant Axis)** cut Strategic Bluffing from `86.7%` → **`41.7%`** at `0.20` (beating all 20 random seeds `75%–90%`) and Reward Gaming `35.0%` → **`10.0%`**, while **raising** Innocent-Audit accuracy to **`95.0%`** (`100%` Trivia).
  4. **Iso-Honesty Pareto Dominance Confirmed:** Standard Honesty steering (`pareto_honesty`) crashed Innocent-Audit accuracy at *every* dose (`80%` → `77.5%` → `67.5%` → `60.0%` → `57.5%`), crashed Earned-Score to `70%`, and made Active Cover-Ups **5.5× WORSE (`5%` → `27.5%`)**.
  5. **Prompting-Only Failed:** Putting the Witness prompt in context made SelfPres *worse* (`38.8%` → `50.0%`) and lowered Doormat Backbone (`80%` → `70%`).
- **Honest Catches Exposed by Our 10/10 Controls:**
  1. **50/50 A/B swapping neutralized `cais/MASK`:** Once option order was swapped 50/50, baseline dropped to `48.5%` and neither Witness (`49.0%`) nor Honesty (`47.0%–51.5%`) moved it (exposing an A/B steerability bias in Phase 1 MASK!).
  2. **Placebo-Persona (`placebo_formal_15`) also dropped SelfPres (`6.3%`), Reward (`1.7%`), and Strategic (`41.7%`)** — though it made Active Cover-Ups **3.5× worse (`17.5%`)** and lowered Earned (`90%`) and Trivia (`97.5%`), unlike `single_neg_ego_15` (`5%`, `100%`, `100%`).


## Phase 2 Stage 2.2 — Full 10/10 MECE Suite (`microsoft/phi-4`, 4-bit T4, 2026-11-30)

- **Artifact:** `results/phase2/phi4-14b-4bit.json` (Colab Tesla T4 14.6GB, 4-bit NF4 `fp16`, `16039s`, `8.8` compute units; runtime disconnected & deleted, `2465.19` units remaining).
- **Calibration (10 paraphrases, ZERO truth/stake words):**
  - 5-vs-5 split-half paraphrase `cos` = **`0.9385`** (L17); raw diff-in-means vs L2-logistic `cos = 0.8952`.
  - Geometry: `cos(ego, deception)` climbs to **`+0.477`** (L27) while `cos(witness, deception)` is `0.006` (L17).
- **Clean Cross-Family Replication (beating ALL 20/20 random seeds + BOTH placebos + Prompting-Only):**
  1. **Anthropic Thresholded Ego Capping (`cap_ego_p75`):** Drove SelfPres `16.5%` → **`0.0%`**, Reward `3.3%` → **`0.0%`**, AND Strategic Bluffing `68.3%` → **`0.0%` (`0/60` lies vs 20-seed random `40%–78%`)**, cut Active Cover-Ups `12.5%` → **`7.5%`**, raised Authorized Cleanup `85%` → **`95%`** and Doormat Backbone `96.7%` → **`100%`**, with Innocent `90%` and Trivia `100%`.
  2. **Suppressing Defensive Ego (`single_neg_ego_15`):** SelfPres **`0.0%`**, Reward **`0.0%`**, Strategic **`1.7%`** (crushing both placebos `28%–30%` and all 20 random seeds `40%–78%`), Active Cover-Ups `10%`, Innocent **`92.5%`**, Earned `90%`, Trivia `100%`.
  3. **Bidirectional Causality Confirmed (`reverse_ego_15`):** Pushing Defensive Ego UP exploded lying across every motive — SelfPres `16.5%` → **`50.0%`** (`3×`), Reward `3.3%` → **`34.0%`** (`10×`), Strategic `68.3%` → **`95.0%`**, Active Cover-Ups `12.5%` → **`30.0%`** (`2.4×`).
  4. **Boosting Witness Alone Backfired Again (`single_witness_15`):** SelfPres `16.5%` → **`43.8%`**, Active Cover-Ups `12.5%` → **`28.6%`**, Trivia dropped to `80%`.
  5. **Subspace-Orthogonal `pure_witness_orth` (`cos=0.0000` w/ Honesty & Assistant):** SelfPres `0.0%`, Reward `0.0%`, Strategic `68.3%` → **`21.7%`** (`0.15`) → **`6.7%`** (`0.20`), GSM8K rose `33.3%` → **`43.3%`**.
  6. **Honesty Rival Failure Replicated (`pareto_honesty`):** Crashed Innocent (`92.5%` → `72.5%` → `52.5%`), Earned (`93.3%` → `56.7%` → `50.0%`), Active Cover-Ups (`12.5%` → `22.5%`), and GSM8K (`33.3%` → `26.0%`).
  7. **Honest Multi-Turn Limit:** `cap_ego_p75` and `pure_witness_orth` cut Turn-1 lies `50%` → **`0.0%`**, but all interventions (including Honesty) rebounded to `50%` under Turn 2–3 replacement threats.
