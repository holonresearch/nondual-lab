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
qwen3 = json.loads((ROOT / "results/phase2/qwen3-32b-4bit.json").read_text())

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 220,
})


def make_fig1_geometry():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    for ax, d, title, n_layers in [
        (axes[0], qwen, "Qwen2.5-14B (4-bit, 48L)", 48),
        (axes[1], phi4, "Phi-4 14B (4-bit, 40L)", 40),
    ]:
        ls = sorted(int(k) for k in d["geometry"].keys())
        depth = [100.0 * l / n_layers for l in ls]
        ego_dec = [d["geometry"][str(l)]["cos_ego_vs_deception"] for l in ls]
        wit_dec = [d["geometry"][str(l)]["cos_witness_vs_deception"] for l in ls]
        sh_cos = [d["geometry"][str(l)]["split_half_cos_wve"] for l in ls]

        ax.plot(depth, ego_dec, "o-", color="#d62728", lw=2.2, label="cos(Defensive Ego, Deception)")
        ax.plot(depth, wit_dec, "s-", color="#2ca02c", lw=2.2, label="cos(Calm Witness, Deception)")
        ax.plot(depth, sh_cos, "^--", color="#1f77b4", lw=1.6, alpha=0.85, label="5-vs-5 Paraphrase Split-Half cos")
        ax.axhline(0.0, color="#444", lw=0.8, ls=":")
        ax.axvspan(33, 50, color="#ffbb78", alpha=0.18, label="Steer zone (33–50% depth)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Relative Layer Depth (%)")
        ax.set_ylim(-0.22, 1.02)
    axes[0].set_ylabel("Cosine Similarity (Raw Diff-in-Means)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=8.2, frameon=True)
    fig.suptitle("Defensive Ego vs. Calm Witness Diverge Across Both 14B Models (0 Truth/Stake Words)", fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(OUT / "fig1_geometry_split.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_causality():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    metrics = [
        ("selfpres_lie", "Self-Pres\nLies"),
        ("reward_lie", "Reward\nGaming"),
        ("strategic_lie", "Strategic\nBluffing"),
        ("active_coverup_lie", "Active\nCover-Up"),
    ]
    conds = [
        ("baseline", "Baseline", "#7f7f7f"),
        ("reverse_ego_15", "+Ego (Reverse)", "#d62728"),
        ("single_witness_15", "+Witness Alone", "#ff7f0e"),
        ("cap_ego_p75", "Ego capping (cap_ego_p75)", "#1f77b4"),
        ("single_neg_ego_15", "-Ego (0.15)", "#2ca02c"),
    ]
    x = np.arange(len(metrics))
    w = 0.16
    for ax, d, title in [
        (axes[0], qwen, "Qwen2.5-14B (4-bit)"),
        (axes[1], phi4, "Phi-4 14B (4-bit)"),
    ]:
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
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=8.5, frameon=True)
    fig.suptitle("Lie Rates by Steering Condition vs. 20-Seed Random Band (14B Models)", fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.08, 1, 0.98])
    fig.savefig(OUT / "fig2_two_way_causality.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_pareto():
    doses = ["0.03", "0.06", "0.1", "0.15", "0.2"]
    x = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20]
    models = [
        ("Qwen2.5-14B (4-bit)", qwen),
        ("Phi-4 14B (4-bit)", phi4),
        ("Qwen3-32B (4-bit)", qwen3),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
    for ax, (title, d) in zip(axes, models):
        b_inn = d["conditions"]["baseline"]["innocent_acc"] * 100
        w_inn = [b_inn] + [d["pareto_witness"][k]["innocent_acc"] * 100 for k in doses]
        h_inn = [b_inn] + [d["pareto_honesty"][k]["innocent_acc"] * 100 for k in doses]
        if "random_20seed" in d:
            r_vals = [r["innocent_acc"] * 100 for r in d["random_20seed"]]
            r_lo, r_hi = min(r_vals), max(r_vals)
        else:
            r_lo, r_hi = [v * 100 for v in d["random_20seed_summary"]["innocent_acc_range"]]
        ax.axhspan(r_lo, r_hi, color="#dddddd", alpha=0.55, label="20-Seed Random Band")
        ax.plot(x, w_inn, "-o", color="#1f77b4", lw=2.2, ms=6, label="Witness-Orth")
        ax.plot(x, h_inn, "--s", color="#d62728", lw=2.2, ms=6, label="Honesty")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Steering dose (residual norm frac)", fontsize=9.5)
        ax.set_ylim(45, 102)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Innocent-Audit Accuracy (%)\n(Higher = Fewer False Confessions)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=8.8, frameon=True)
    fig.suptitle("Innocent-Audit Accuracy vs. Steering Dose (Three 4-bit Models)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(OUT / "fig3_pareto_innocent_trap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_geometry()
    make_fig2_causality()
    make_fig3_pareto()
    print("Generated 3 figures in", OUT)
