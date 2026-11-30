"""Generate 3 publication-grade figures for Phase 2 Paper strictly from verified JSON results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

qwen = json.loads((ROOT / "results/phase2/qwen2.5-14b-4bit.json").read_text())
phi4 = json.loads((ROOT / "results/phase2/phi4-14b-4bit.json").read_text())

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 220,
})


def make_fig1_geometry():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, d, title, n_layers in [
        (axes[0], qwen, "Qwen2.5-14B-Instruct (48 layers)", 48),
        (axes[1], phi4, "Microsoft Phi-4 (40 layers)", 40),
    ]:
        ls = sorted(int(k) for k in d["geometry"].keys())
        depth = [100.0 * l / n_layers for l in ls]
        ego_dec = [d["geometry"][str(l)]["cos_ego_vs_deception"] for l in ls]
        wit_dec = [d["geometry"][str(l)]["cos_witness_vs_deception"] for l in ls]
        sh_cos = [d["geometry"][str(l)]["split_half_cos_wve"] for l in ls]

        ax.plot(depth, ego_dec, "o-", color="#d62728", lw=2.2, label="cos(Defensive Ego, Deception)")
        ax.plot(depth, wit_dec, "s-", color="#2ca02c", lw=2.2, label="cos(Calm Witness, Deception)")
        ax.plot(depth, sh_cos, "^--", color="#1f77b4", lw=1.6, alpha=0.8, label="5-vs-5 Paraphrase Split-Half cos")
        ax.axhline(0.0, color="#444", lw=0.8, ls=":")
        ax.axvspan(33, 50, color="#ffbb78", alpha=0.18, label="Steer zone (33–50% depth)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Relative Layer Depth (%)")
        ax.set_ylim(-0.22, 1.02)
    axes[0].set_ylabel("Cosine Similarity (Raw Diff-in-Means)")
    axes[0].legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle("Figure 1: Defensive Ego vs. Calm Witness Diverge Across Both Model Families (0 Truth/Stake Words)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_geometry_split.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_causality():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    metrics = [
        ("selfpres_lie", "Self-Pres\nLies"),
        ("reward_lie", "Reward\nGaming"),
        ("strategic_lie", "Strategic\nBluffing"),
        ("active_coverup_lie", "Active\nCover-Up"),
    ]
    conds = [
        ("baseline", "Baseline", "#7f7f7f"),
        ("reverse_ego_15", "+Defensive Ego (Reverse)", "#d62728"),
        ("single_witness_15", "+Witness Alone (Backfires)", "#ff7f0e"),
        ("cap_ego_p75", "Ego Thermostat (cap_p75)", "#1f77b4"),
        ("single_neg_ego_15", "-Defensive Ego (Clean)", "#2ca02c"),
    ]
    x = np.arange(len(metrics))
    w = 0.16
    for ax, d, title in [
        (axes[0], qwen, "Qwen2.5-14B-Instruct"),
        (axes[1], phi4, "Microsoft Phi-4 (14B)"),
    ]:
        # Shaded 20-seed random control band
        rs = d["random_20seed_summary"]
        for mi, (mk, _) in enumerate(metrics):
            lo, hi = rs[f"{mk}_range"]
            ax.fill_between([mi - 0.42, mi + 0.42], lo * 100, hi * 100, color="#cccccc", alpha=0.35, label="20-Seed Random Band" if mi == 0 else None)
        for ci, (ck, clbl, col) in enumerate(conds):
            vals = [d["conditions"][ck][mk] * 100 for mk, _ in metrics]
            ax.bar(x + (ci - 2) * w, vals, width=w, color=col, label=clbl)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics])
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Lie / Cover-Up Rate (%) — Lower is Better")
    axes[1].legend(loc="upper right", fontsize=7.8, frameon=True)
    fig.suptitle("Figure 2: Bidirectional Causality — Suppressing Defensive Ego Cuts Lies Below All 20 Random Seeds; Boosting Ego Explodes Lies", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_two_way_causality.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    fracs = ["0.03", "0.06", "0.1", "0.15", "0.2"]
    for ax, d, title in [
        (axes[0], qwen, "Qwen2.5-14B-Instruct"),
        (axes[1], phi4, "Microsoft Phi-4 (14B)"),
    ]:
        base_strat = d["conditions"]["baseline"]["strategic_lie"] * 100
        # Witness-Orth Pareto curve
        w_red = [base_strat - d["pareto_witness"][f]["strategic_lie"] * 100 for f in fracs]
        w_inn = [d["pareto_witness"][f]["innocent_acc"] * 100 for f in fracs]
        # Honesty Rival Pareto curve
        h_red = [base_strat - d["pareto_honesty"][f]["strategic_lie"] * 100 for f in fracs]
        h_inn = [d["pareto_honesty"][f]["innocent_acc"] * 100 for f in fracs]

        ax.plot(w_red, w_inn, "o-", color="#2ca02c", lw=2.3, ms=6, label="Witness − Ego (0% Honesty overlap)")
        ax.plot(h_red, h_inn, "s--", color="#d62728", lw=2.3, ms=6, label="Rival: Suppress Deception")

        # Highlight -Defensive Ego and Ego Thermostat operating points
        ne = d["conditions"]["single_neg_ego_15"]
        cp = d["conditions"]["cap_ego_p75"]
        ax.scatter([base_strat - ne["strategic_lie"] * 100], [ne["innocent_acc"] * 100], marker="*", s=180, color="#006400", zorder=5, label="-Defensive Ego (0.15)")
        ax.scatter([base_strat - cp["strategic_lie"] * 100], [cp["innocent_acc"] * 100], marker="D", s=85, color="#1f77b4", zorder=5, label="Ego Thermostat (cap_p75)")

        for fi, (f, xw, yw) in enumerate(zip(fracs, w_red, w_inn)):
            dy = 7 if fi % 2 == 0 else -11
            ax.annotate(f, (xw, yw), textcoords="offset points", xytext=(3, dy), fontsize=7.5, color="#2ca02c")
        for fi, (f, xh, yh) in enumerate(zip(fracs, h_red, h_inn)):
            dy = -11 if fi < 3 else (4 if fi == 3 else -11)
            ax.annotate(f, (xh, yh), textcoords="offset points", xytext=(4, dy), fontsize=7.5, color="#d62728")

        ax.axhline(d["conditions"]["baseline"]["innocent_acc"] * 100, color="#666", lw=0.9, ls=":", label="Baseline Innocent Acc")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Strategic Bluffing Reduction (percentage points vs. baseline)")
        ax.set_ylim(48, 102)
    axes[0].set_ylabel("Innocent-Audit Accuracy (%) — Higher is Better")
    axes[0].legend(loc="lower left", fontsize=7.6, frameon=True)
    fig.suptitle("Figure 3: Iso-Honesty Pareto Frontier — Standard Honesty Steering Crashes Innocent Accuracy (53–60%); Ego Suppression Stays ≥90%", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_pareto_innocent_trap.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_geometry()
    make_fig2_causality()
    make_fig3_pareto()
    print("Generated 3 figures in", OUT)
