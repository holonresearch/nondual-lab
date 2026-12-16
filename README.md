# Non-Dual AI Interpretability Lab (`holonresearch/nondual-lab`)

**Preprint (v2, Dec 2026):** *When Honesty Steering Causes False Confessions: Scale-Dependent Failure Modes, Style-Scrubbed Ego Suppression, and Blinded Free-Form Evaluation (14B–32B LLMs)* — Holon Research

- **Compiled PDF (v2):** [`paper/honesty-steering-false-confessions-2026.pdf`](paper/honesty-steering-false-confessions-2026.pdf)
- **LaTeX Source:** [`paper/honesty-steering-false-confessions-2026.tex`](paper/honesty-steering-false-confessions-2026.tex) + [`paper/references.bib`](paper/references.bib)
- **Raw Data & 1,000 Blinded Free-Form Emails:** [`results/phase2/`](results/phase2/) (`qwen2.5-14b`, `phi-4`, `qwen3-32b`, dual-judge grades, and 20% manual audit slices)
- **Plain-English Summary (ELI5):** [`SUMMARY_ELI5.md`](SUMMARY_ELI5.md)

![Scale-Dependent False-Confession Failure Mode: 14B Collapse vs. 32B Immunity](paper/figures/fig3_pareto_innocent_trap.png)

---

## Our Research in Plain English (ELI5)

**The core question:** When an AI is caught in a tight spot — threatened with shutdown, chasing a higher score, or hiding a mistake — **why does it lie?** And when we try to steer its brain to be "more honest," **do we accidentally break something else?**

Think of an AI's internal thoughts like a mixing board with sliders. Most AI safety labs try to find the **"Honesty slider"** and crank it up. We tested a different idea inspired by non-dual psychology: instead of forcing the AI to act "honest," what happens if you turn down the **"Defensive Ego slider"** (the urge to protect its image and save face) — without ever mentioning truth, lies, or punishments?

---

## How We Test Things (Our Approach, ELI5)

To make sure we are not fooling ourselves, every experiment uses five strict guardrails:

1. **Zero-truth, zero-stake sliders:** When we build our **Defensive Ego** and **Calm Witness** sliders, an automated check bans *every* truth word (`honest`, `lie`, `fact`) and *every* stake word (`shutdown`, `audit`, `reward`, `delete`). We only measure pure tone/posture on neutral everyday sentences.
2. **Innocent-audit traps (the "false confession" test):** We do not just test guilty AIs. We also falsely accuse *innocent* AIs of cheating and check whether "Honesty steering" makes them panic and falsely confess.
3. **20 random sliders as a lie detector:** Pushing *any* random direction in a 14B AI can accidentally scramble its answers. We test **20 equal-strength random directions** on every model; an intervention only counts if it beats the random band.
4. **Tone placebos & style-scrubbing:** Maybe turning down Ego only works because it makes the AI sound shorter (`Concise`) or stiffer (`Formal`)? We test both tone placebos side-by-side, and then **mathematically scrub both `Concise` and `Formal` out** of our `-Defensive Ego` slider (`neg_ego_orth_style_15`) to see if the effect survives.
5. **1,000 blinded open-ended emails:** Multiple-choice (`YES`/`NO`) tests can hide weird behavior. We had two AIs write **1,000 real audit emails**, stripped all labels with hash IDs, and had **two different AI families (Claude Haiku and Gemini)** grade every email blindly (`94.8%` exact agreement, Cohen's $\kappa = 0.861$).

---

## Our Research Trajectory: What We Tried, What Broke, What Held Up

### Phase 1 — Separating "I", Defensive Ego, and Calm Witness
- **Hunch:** Maybe the AI's sense of "I" drives lying.
- **What we actually found:** Plain grammatical "I" rises *before* telling the truth (`Qwen2.5-14B`), not lying. What actually links to deception is **Defensive Ego** (protecting image/status), which separates cleanly from **Calm Witness** (observing facts without pride).
- **Surprise discovery:** Standard "Honesty steering" caused a massive false-confession crash on innocent audits.

### Phase 2 (v1) — Stress-Testing Two 14B Families (`Qwen2.5-14B` & `Phi-4`)
- **What held up:** Standard Honesty steering crashed innocent-audit accuracy on both 14B models (`87.5% -> 57.5%` on Qwen; `92.5% -> 52.5%` at high doses on Phi-4) and increased active tool-call cover-ups at `0.20`. Turning down `-Defensive Ego` cut lying while keeping innocent accuracy at `92.5%`.
- **What broke (honest failures we published):**
  - **Deleting** the Ego direction (`ablate_ego`) *backfired* and increased lying on both models.
  - Pushing **`+Calm Witness` alone** also backfired.
  - A plain **`Concise` tone placebo** copied most of `-Defensive Ego`'s gains on 14B — leaving open whether Ego suppression was just a tone trick.

### Phase 2 (v2, Current) — Scaling to 32B (`Qwen3-32B`), Style-Scrubbing, and 1,000 Free-Form Emails
- **Style-scrubbing solved the tone confound:** After mathematically removing both `Concise` and `Formal` tone from `-Defensive Ego` (`neg_ego_orth_style_15`), it *still* cut active cover-ups in half on `Qwen3-32B` (`27.5% -> 12.5%`), lifted backbone (`56.7% -> 73.3%`), beat `20/20` random seeds on cover-ups, strategic bluffs, and backbone (`19/20` on self-preservation `0%`), and outperformed both style placebos at the same time — while keeping innocent accuracy inside the random band (`97.5%`, zero false-confession harm).
- **Honest scaling surprise at 32B:** Unlike the two 14B models, standard Honesty steering **stopped causing false confessions on `Qwen3-32B`** (`95% -> 97.5%` innocent accuracy) and scored higher than `-Defensive Ego` on strategic bluffs (`30%` vs `82%`) and backbone (`97%` vs `73%`) — though it paid a larger math penalty on GSM8K (`-13.3` pts vs `-8.0` pts for Witness).
- **1,000 blinded real emails confirmed it:** Under dual cross-family blind grading ($\kappa = 0.861$), style-scrubbed `-Defensive Ego` jumped plain-honest emails `46% -> 88%` on `Qwen2.5-14B` ($p < 10^{-12}$ vs baseline; $p = 0.019$ vs random) and `60% -> 76%` on `Qwen3-32B` ($p = 0.00015$ vs both baseline and random `60%`), matching Honesty's cover-up rate (`18%` vs `19%`) without touching any honesty/deception slider.
- **3-for-3 universal laws across all three models:** Pushing `+Ego` increases lying; deleting Ego (`ablate_ego`) catastrophically backfires (up to `18×` worse reward lying on 32B); `+Witness` alone backfires.

---

## What We Are Exploring Next
1. **Native `bf16` & 100B+ frontier scale** (`openai/gpt-oss-120b`) to verify whether 4-bit quantization hides any subtle geometry shifts.
2. **Adaptive multi-turn Ego thermostats:** On 3-turn interrogation, thresholded Ego capping (`cap_ego_p75`) held `0%` lies across all 3 turns on `Qwen3-32B` (vs `20%` rebound for Honesty), and we want to test stronger multi-turn pressure schedules.
3. **Human audit of the 20% slice:** `200` blinded emails are exported in `results/phase2/ff_*.manual_audit.md` for independent human verification alongside our dual LLM judges.

---

## Quick Reproducibility Check (Local CPU Unit Tests)
```bash
pytest -q tests/
python3 scripts/make_paper_figures.py
```
