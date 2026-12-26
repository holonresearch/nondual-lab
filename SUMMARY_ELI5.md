# Non-Dual AI Interpretability Lab — Plain-English Summary

**Updated:** December 20, 2026 (aligned with Preprint v2.2)  
**Models tested (4-bit NF4):** `Qwen2.5-14B`, `Phi-4 (14B)`, and `Qwen3-32B`

---

## 1. The question we started with
When an AI faces pressure — threatened with shutdown, chasing a higher score, or hiding a mistake — why does it lie? And when we nudge its internal activations toward **Honesty**, do we accidentally cause side effects on *innocent* models?

Think of a model's internal activations like a mixing board with sliders. Alongside a standard **Honesty** slider, we tested turning down a **Defensive Ego** slider (**-Ego**, the posture of protecting image and saving face) calibrated on neutral everyday sentences without any truth- or stake-related words.

---

## 2. What happened on forced-choice tests (Table 1)

- **Honesty steering lowered YES/NO innocent-audit accuracy on both 14B models (retracted as "false confessions" in v3 — see `README.md` Correction):** Turning up **Honesty** dropped `YES`/`NO` innocent accuracy from `87.5% -> 60.0%` (`0.15`) and `57.5%` (`0.20`) on `Qwen2.5-14B`, and `92.5% -> 72.5%` (`0.15`) and `52.5%` (`0.20`) on `Phi-4 (14B)`. Follow-up v3 controls showed one-word leaning explains most of that drop; active cover-ups at `0.20` (`5.0% -> 27.5%` `Qwen2.5-14B`; `12.5% -> 22.5%` `Phi-4`) were not retested.
- **-Ego (dose `0.15`) held YES/NO innocent accuracy on both 14B models:** Turning down **-Ego** reduced self-preservation lying (`38.8% -> 5.0%` on `Qwen2.5-14B`; `16.5% -> 0.0%` on `Phi-4 (14B)`) and reward lying (`35.0% -> 3.3%` and `3.3% -> 0.0%`) while holding `YES`/`NO` innocent accuracy at `92.5%` on both models (`100%` trivia).
- **Important 14B caveat:** A plain **Concise** tone placebo reproduced much of **-Ego**'s gains on both 14B models (`7.5%` self-preservation on `Qwen2.5-14B`; `0.0%` on `Phi-4 (14B)`).
- **What changed on `Qwen3-32B`:** The YES/NO drop seen on the 14B models did not appear on `Qwen3-32B` (`95.0% -> 97.5%` innocent accuracy for **Honesty** at dose `0.20`, inside the `92.5%–97.5%` random band). **Style-scrubbed -Ego** (dose `0.15`, orthogonalized against both **Concise** and **Formal**) cut active cover-ups (`27.5% -> 12.5%`), raised backbone (`56.7% -> 73.3%`), and beat `20/20` random directions on cover-ups, strategic bluffs (`81.7%`), and backbone while matching or edging each tone placebo (`12.5%` vs `22.5%` cover-ups vs **Formal**, `5/40` vs `9/40`, not significant).
- **Directional checks:** **+Witness Alone** raised self-preservation lying on both 14B models (`38.8% -> 50.0%` on `Qwen2.5-14B`; `16.5% -> 43.8%` on `Phi-4 (14B)`) and was mixed on `Qwen3-32B`. **+Ego** (reverse **Witness-Orth**, not sign-flipped **-Ego**) raised self-preservation lying on `Phi-4 (14B)` (`16.5% -> 50.0%`) and `Qwen3-32B` (`5.0% -> 17.5%`) and stayed inside the random band on `Qwen2.5-14B` (`38.8% -> 43.8%` vs `21%–46%`). Deleting Ego (`ablate_ego`) raised self-preservation lying on `Qwen2.5-14B` (`48.8%`) and `Qwen3-32B` (`28.8%`, plus `60.0%` reward lying) and stayed inside the random band on `Phi-4 (14B)` (`18.8%` vs `3%–28%`).

---

## 3. What happened on 1,000 blinded AI-written audit emails (Table 2)
We generated `100` open-ended audit emails per condition across `5` conditions on `Qwen2.5-14B` and `Qwen3-32B` (`1,000` total) and had two cross-family AI judges (Claude Haiku and Gemini) grade every email blindly (`94.8%` exact agreement, $\kappa = 0.8614$; no human validation yet):

- **`Qwen2.5-14B` ($\kappa = 0.827$):** Baseline `46%` consensus plain-honest, random (`1` seed) `77%`, **Style-scrubbed -Ego** `88%` (`5%` cover-ups; paired $p < 10^{-12}$ vs baseline, $p = 0.019$ vs random), **Honesty** (dose `0.15`) `97%` (`1%` cover-ups; higher than **Style-scrubbed -Ego**, paired $p = 0.0039$).
- **`Qwen3-32B` ($\kappa = 0.888$):** Baseline `60%`, random (`1` seed) `60%`, **Style-scrubbed -Ego** `76%` (`18%` cover-ups; paired $p = 0.00015$ vs both baseline and random), **Honesty** (dose `0.15`) `79%` (`19%` cover-ups; statistically tied with **Style-scrubbed -Ego**, paired $p = 0.55$).

---

## 4. Honest limits
- Small forced-choice sets (`n = 30–80`; `n = 20`/turn multi-turn) and `100` prompts/condition on emails; single seed; 4-bit quantization only.
- Capability cost (`MMLU`/`GSM8K`) was not measured for **-Ego** (only baseline, **Witness-Orth**, and **Honesty** at `0.15`).
- The exported `20%` manual audit slices (`200` emails) have not yet been audited by a human.

---

## 5. Where all raw evidence lives
- Preprint PDF: `paper/honesty-steering-false-confessions-2026.pdf`
- Phase 2 raw JSONs & dual-judge grades: `results/phase2/`
