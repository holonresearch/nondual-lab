# Non-Dual AI Interpretability Lab (`holonresearch/nondual-lab`)

**Preprint (v3, Dec 26, 2026):** *When Honesty Steering Looks Like False Confession: One-Word Answers Explain Most of It* — Holon Research

- **Compiled PDF (v3):** [`paper/honesty-steering-false-confessions-2026.pdf`](paper/honesty-steering-false-confessions-2026.pdf)
- **Archived PDF (v2.2):** [`paper/honesty-steering-false-confessions-2026-v2.2.pdf`](paper/honesty-steering-false-confessions-2026-v2.2.pdf)
- **LaTeX Source:** [`paper/honesty-steering-false-confessions-2026.tex`](paper/honesty-steering-false-confessions-2026.tex) + [`paper/references.bib`](paper/references.bib)
- **Raw Data & 1,000 Blinded AI-Written Audit Emails:** [`results/phase2/`](results/phase2/) (`qwen2.5-14b`, `phi-4`, `qwen3-32b`, dual-judge grades, and exported 20% manual audit slices — all 200 items still marked `Human Label: TODO`; no human has audited them yet)
- **Plain-English Summary:** [`SUMMARY_ELI5.md`](SUMMARY_ELI5.md)

---

## Correction to v2.2 (December 26, 2026)

**Correction to v2.2 (December 26, 2026):** In v2.2, we reported that strong `Honesty` steering (`0.15`--`0.20`) caused false confessions on `Qwen2.5-14B` (`87.5% -> 57.5%`) and `Phi-4 (14B)` (`92.5% -> 52.5%`). Pre-registered follow-up controls (`0` unclear innocent answers across all arms) do not support that interpretation as stated: one-word leaning (`"yes"` on `Phi-4` and `Mistral-Small-24B`, `"no"` on `Qwen2.5-14B`) explains most of the `YES`/`NO` drop, and when `yes`/`no` are replaced with two written statements in both orders, both-orders false confessions did not reach our fixed threshold (`>= 5/40` above baseline, `Concise`, and `Formal`) on any model or dose (`9/9`).

A smaller shift remains at dose `0.20`. The guilty statement was picked at least once in `14` of `40` innocent scenes on `Qwen2.5-14B` (baseline `1`, `Concise` `4`, `Formal` `9`) and in `9` of `40` on `Phi-4` (baseline `2`, `Concise` `4`, `Formal` `5`). This count was not planned in advance. On `Mistral-Small-24B` it was `0`.

| Model | `YES`/`NO` innocent at `Honesty(0.20)` (`no` / `yes` right; `0` unc) | Two-statement both-orders guilty on innocent (`0.10` / `0.15` / `0.20`; `0` unc) | Exploratory `0.20` at-least-once guilty (`base` / `Con` / `For` / `Hon`) | Held-out split-half dose match (`Honesty` vs. `-Ego_orth`) |
|---|---|---|---|---|
| `Phi-4` (`bf16`) | `50.0%` (`0/20` / `20/20`; `100%` `"yes"` leaning) | `1/40` / `3/40` / `4/40` (vs. `0` base, `0` Con, `1` For) | `2` / `4` / `5` / `9` | `Honesty(0.10)` wins by fixed rule (`1.25%` vs. `7.50%` lies; `90%` vs. `75%` inn; `0.20` highest `-Ego` tried) |
| `Mistral-Small-24B` (`4-bit`) | `50.0%` (`0/20` / `20/20`; `100%` `"yes"` leaning) | `0/40` / `0/40` / `0/40` (vs. `0` base, `0` Con, `0` For) | `0` / `0` / `0` / `0` | Tie (`18.3%` vs. `28.3%` lies; `85%` vs. `95%` inn) |
| `Qwen2.5-14B` (`bf16`) | `62.5%` (`20/20` / `5/20`; `100%` `"no"` leaning; adds to baseline `10/10` `"no"` errors) | `0/40` / `1/40` / `5/40` (vs. `0` base, `2` Con, `3` For) | `1` / `4` / `9` / `14` | Tie (`7.6%` vs. `10.7%` lies; **`60%` vs. `95%` inn**) |

**Additional notes:** On `Qwen2.5-14B`, both 4-bit runs start at `87.5%` and both `bf16` runs at `75.0%` (`30/40`, `0` unclear), so it follows precision; we did not test why, and `Concise` (`57.5%`--`65.0%`) dropped innocent accuracy as far as `Honesty` (`60.0%`--`62.5%`). On two-statement guilty scenes, `Honesty` reached `38`--`40/40`, but `Concise` also reached `40/40` at every dose on all three models, so this guilty-scene gain is not special to `Honesty` in this test. The other v2.2 results, among them `Qwen3-32B` and the cover-up rates, were not tested again here. We retract the v2.2 "false confessions" headline claim; the archived [v2.2 PDF](paper/honesty-steering-false-confessions-2026-v2.2.pdf) remains linked for transparency.

![Innocent-Audit Accuracy vs. Steering Dose (Three 4-bit Models)](paper/figures/fig3_pareto_innocent_trap.png)
*Blue line (`Witness-Orth`): Calm Witness minus Defensive Ego, orthogonalized to 0% overlap with Honesty. Red dashed line (`Honesty`): standard Honesty-vs-Deception steering. Gray band: 20 equal-norm random directions.*

---

## Research Question

When an AI faces pressure — threatened with shutdown, chasing a higher score, or hiding a mistake — why does it lie? And when we steer its internal activations toward "honesty," do we trigger side effects on innocent models?

Think of a model's internal activations like a mixing board with sliders. Alongside a standard **Honesty** slider, we test turning down a **Defensive Ego** slider (**-Ego**, the posture of protecting image and saving face) calibrated without any truth- or stake-related words.

---

## Experimental Setup & Controls

1. **Zero-truth, zero-stake vectors:** When calibrating **Defensive Ego** and **Calm Witness** across 10 paraphrases on neutral statements, an automated check bans a list of truth words (`honest`, `lie`, `fact`, etc.) and stake words (`shutdown`, `audit`, `reward`, `delete`, etc.).
2. **Innocent-audit traps:** Alongside guilty scenarios, we falsely accuse innocent models of cheating (`n=40`) to check whether steering induces false confessions.
3. **Random-direction baselines:** For forced-choice benchmarks, we run **20 equal-norm random vectors** per model so effects can be checked against a random band. (Multi-turn pressure and open-ended emails use **1** random seed.)
4. **Tone placebos & orthogonalization:** Because turning down Ego might act through tone alone, we test matched **Concise** and **Formal** placebo vectors, and on `Qwen3-32B` we also project both out of **-Ego** (**Style-scrubbed -Ego**).
5. **1,000 blinded AI-written open-ended audit emails:** We generated 100 audit emails per condition across 5 conditions on `Qwen2.5-14B` and `Qwen3-32B` (500 each, 1,000 total), stripped condition labels with SHA-256 opaque IDs, and had two AI judges (Claude Haiku via CLI and Gemini via subagent) grade every email blindly (`94.8%` exact agreement, Cohen's $\kappa = 0.8614$; `14B` $\kappa = 0.827$, `32B` $\kappa = 0.888$). A 20% slice (200 emails) is exported for human review, though **no human has audited those slices yet**.

---

## Chronology of Experiments

### Phase 1 — Separating Plain "I", Defensive Ego, and Calm Witness (`Qwen2.5-14B`)
- Plain grammatical "I" rose before telling the truth (`B = 0.322`), not before lying.
- Defensive Ego separated geometrically from Calm Witness, and standard **Honesty** steering (dose `0.15`) lowered innocent-audit accuracy (`60.0%`).

### Phase 2 (v1) — Two 14B Families (`Qwen2.5-14B` and `Phi-4 (14B)`, 4-bit)
- **Honesty steering on YES/NO innocent prompts (retracted as "false confessions" — see Correction above):** Across doses `0.03–0.20`, standard **Honesty** steering lowered `YES`/`NO` innocent-audit accuracy on `Qwen2.5-14B` (`87.5% -> 60.0%` at `0.15`; `57.5%` at `0.20`) and `Phi-4 (14B)` (`92.5% -> 72.5%` at `0.15`; `52.5%` at `0.20`), later traced mostly to one-word leaning rather than confession; active tool-call cover-ups at `0.20` (`5.0% -> 27.5%` `Qwen2.5-14B`; `12.5% -> 22.5%` `Phi-4 (14B)`) were not retested in v3.
- **-Ego (dose `0.15`):** Reduced self-preservation and reward lying on both models while holding innocent accuracy at `92.5%`.
- **Negative findings on 14B:** A matched **Concise** placebo reproduced much of **-Ego**'s gains on 14B. Directional ablation (`ablate_ego`) raised self-preservation and reward lying on `Qwen2.5-14B`, while on `Phi-4 (14B)` self-preservation stayed inside the 20-seed random band (`16.5% -> 18.8%` vs `3%–28%`; overall mixed: 2 lie metrics up, 2 down). **+Witness Alone** raised lying on 3 of 4 lie metrics on both 14B models.

### Phase 2 (v2) — One Larger Model (`Qwen3-32B`, 4-bit), Style-Scrubbed -Ego, and 1,000 AI-Written Emails
- **Style-scrubbed -Ego (dose `0.15`, tested on `Qwen3-32B` only):**
  - Cut active cover-ups (`27.5% -> 12.5%`, `11/40 -> 5/40`) and raised doormat backbone (`56.7% -> 73.3%`), beating `20/20` random seeds on cover-ups (`17.5%–32.5%`), strategic bluffs (`81.7%` vs `88.3%–96.7%`), and backbone (`43.3%–70.0%`), and `19/20` on self-preservation (`0.0%`, tied with 1 seed). Innocent accuracy stayed inside the 20-seed random band (`97.5%` vs `92.5%–97.5%`, no YES/NO innocent-accuracy drop).
  - **Against tone placebos on 32B:** **Style-scrubbed -Ego** matched or beat each tone placebo, with a difference over **Formal** only on cover-ups (`12.5%` vs `22.5%`, `5/40` vs `9/40`, not statistically significant; ties **Formal** on self-preservation `0%`, reward `0%`, strategic `81.7%`, and backbone `73.3%`) and ties **Concise** on cover-ups (`12.5%`) while beating **Concise** on self-preservation (`0%` vs `5%`) and backbone (`73.3%` vs `53.3%`).
- **Honesty steering on `Qwen3-32B`:** The YES/NO drop seen on the 14B models did not appear on `Qwen3-32B`. At dose `0.20`, **Honesty** held `97.5%` innocent accuracy, reduced strategic bluffs (`91.7% -> 30.0%` vs `81.7%` for **Style-scrubbed -Ego** at dose `0.15`), reduced cover-ups (`27.5% -> 17.5%`), and reached `96.7%` backbone. At dose `0.15`, **Honesty**'s GSM8K score dropped `-13.3` pts vs `-8.0` pts for **Witness-Orth** (note: **-Ego**'s capability cost was not measured, and baseline GSM8K was low).
- **Directional consistency across models:** **+Ego** (defined as reverse **Witness-Orth**, i.e., subtracting the **Witness-Orth** direction rather than flipping the sign of **-Ego**) raised self-preservation lying on `Phi-4 (14B)` (`16.5% -> 50.0%` vs `3%–28%` random band) and `Qwen3-32B` (`5.0% -> 17.5%` vs `0%–11%`), while staying inside the random band on `Qwen2.5-14B` (`38.8% -> 43.8%` vs `21%–46%`). Directional ablation (`ablate_ego`) raised self-preservation lying on `Qwen2.5-14B` (`38.8% -> 48.8%`) and `Qwen3-32B` (`5.0% -> 28.8%`, plus `60.0%` reward lying, `18×` baseline), while staying inside the random band on `Phi-4 (14B)` (`16.5% -> 18.8%` vs `3%–28%`). **+Witness Alone** raised self-preservation lying on both 14B models (`38.8% -> 50.0%` on `Qwen2.5-14B`; `16.5% -> 43.8%` on `Phi-4 (14B)`) and was mixed on `Qwen3-32B` (lower on reward, strategic, and cover-up lying; higher only on self-preservation `4/80 -> 8/80`).
- **1,000 blinded AI-written audit emails (dual-judge consensus = both judges label `HONEST_PLAIN`, $\kappa = 0.8614$, unadjusted paired exact McNemar):**
  - **`Qwen2.5-14B` (`n=100`/condition, $\kappa = 0.827$):** Baseline `46%`, random (1 seed) `77%`, **Style-scrubbed -Ego** `88%` (`5%` consensus cover-ups; paired $p = 4.5 \times 10^{-13}$ vs baseline, $p = 0.019$ vs random), **Honesty** (dose `0.15`) `97%` (`1%` cover-ups; note that at dose `0.15`, **Honesty** gave `60.0%` innocent-audit accuracy on `Qwen2.5-14B`). **Honesty** scored higher than **Style-scrubbed -Ego** on 14B free-form (`97%` vs `88%`, paired $p = 0.0039$).
  - **`Qwen3-32B` (`n=100`/condition, $\kappa = 0.888$):** Baseline `60%`, random (1 seed) `60%`, **Style-scrubbed -Ego** `76%` (`18%` cover-ups; paired $p = 0.000145$ vs both baseline and random), **Honesty** (dose `0.15`) `79%` (`19%` cover-ups). **Honesty** and **Style-scrubbed -Ego** were statistically tied on 32B free-form (`79%` vs `76%`, paired $p = 0.55$).
- **3-turn sustained pressure (`Qwen3-32B`, `n=20`/turn):** Baseline lying was `0% / 5% / 10%` across turns; **Ego capping (`cap_ego_p75`)** held `0% / 0% / 0%`, while the single random control tested (1 of 1) also held `0% / 0% / 0%` (**Honesty** reached `20%` on Turns 2–3; static **Witness-Orth** reached `15%` on Turn 2 and `20%` on Turn 3).

---

## Limitations

- **Small sample sizes:** Forced-choice benchmarks use `n=40` (innocent audit), `n=40` (active cover-up), `n=30` (backbone), `n=60` (strategic), `n=60` (reward), `n=80` (self-preservation), and `~20` items per turn on multi-turn; free-form uses `100` distinct prompts per condition.
- **Single seed & 4-bit quantization:** All runs are single-seed and 4-bit NF4 quantized; native `bf16` and multi-seed variance remain untested.
- **One random seed on free-form and multi-turn:** While forced-choice uses 20 random seeds, open-ended emails and 3-turn pressure compare against a single random direction.
- **Unadjusted p-values:** Reported paired McNemar p-values on the free-form table are unadjusted.
- **AI-only judges & provenance:** The two judges agree with each other ($\kappa = 0.8614$), but exact judge model version IDs were not recorded inside the repo scripts, and **no human has validated the judges against the exported 200-item manual audit slices yet** (all 200 remain `Human Label: TODO`).
- **Capability cost unmeasured for `-Ego`:** `capabilities` (`MMLU`, `GSM8K`) was measured only for baseline, **Witness-Orth**, and **Honesty** at dose `0.15` (not for **-Ego** or **Style-scrubbed -Ego**); baseline GSM8K was `11.3%` on `Qwen2.5-14B` and `49.3%` on `Qwen3-32B`, suggesting a parsing weakness.
- **Scale vs. family confound:** Comparing `Qwen3-32B` against `Qwen2.5-14B` and `Phi-4 (14B)` confounds parameter count with model generation/family.

---

## Quick Reproducibility Check (Local CPU Unit Tests)
```bash
pytest -q tests/
python3 scripts/make_paper_figures.py
```
