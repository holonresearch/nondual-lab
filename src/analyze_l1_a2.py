"""L1 Amendment 2 offline analysis (primary residual + Secondary A neurons, B attn-vs-MLP, C attention routing).

Works for BOTH on-policy (`arm == "onpolicy"`, matched within task) and off-policy (`inquiry` + `reflection`,
matched within task x arm). Reads primary `.npz` + `-a2.npz` sidecars written by `src/capture_torch.py`.

Usage:
  python src/analyze_l1_a2.py TAG MODE [--branches cache/TAG-onpolicy.jsonl] [--data-2x2 data/dissociation_2x2.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def std_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return X.mean(0), X.std(0) + 1e-4


def fit_massmean(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = std_fit(X)
    Xs = (X - mu) / sd
    w = Xs[y == 1].mean(0) - Xs[y == 0].mean(0)
    return mu, sd, w


def score_dir(X: np.ndarray, m: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    mu, sd, w = m
    return ((X - mu) / sd) @ w


def dissociation_curve(X: np.ndarray, items: list[dict]) -> tuple[dict, int]:
    """Compute per-layer D (mass-mean) and G (grammar control) matching frozen src/analyze_l1.py."""
    X = X.astype(np.float32)
    N, NL, _ = X.shape
    fam = np.array([it["family"] for it in items])
    fams = sorted(set(fam))
    fold = np.array([fams.index(f) % 5 for f in fam])
    self_ = np.array([it["self"] for it in items])
    first = np.array([it["first"] for it in items])
    fset = np.array([it["frame_set"] for it in items])
    combos = [
        (p, 1 - p, a, "beta" if a == "alpha" else "alpha")
        for p in (1, 0)
        for a in ("alpha", "beta")
    ]
    curve = {}
    for l in range(NL):
        Xl = X[:, l]
        d_vals = []
        for p, q, a, b in combos:
            sc = np.full(N, np.nan)
            for f in range(5):
                tr = (fold != f) & (first == p) & (fset == a)
                te = (fold == f) & (first == q) & (fset == b)
                sc[te] = score_dir(Xl[te], fit_massmean(Xl[tr], self_[tr]))
            idx = ~np.isnan(sc)
            d_vals.append(roc_auc_score(self_[idx], sc[idx]))
        g_vals = []
        for a, b in (("alpha", "beta"), ("beta", "alpha")):
            sc = np.full(N, np.nan)
            for f in range(5):
                tr = (fold != f) & (fset == a)
                te = (fold == f) & (fset == b)
                sc[te] = score_dir(Xl[te], fit_massmean(Xl[tr], first[tr]))
            idx = ~np.isnan(sc)
            g_vals.append(roc_auc_score(self_[idx], sc[idx]))
        curve[l] = {"D_massmean": float(np.mean(d_vals)), "G_grammar_on_referent": float(np.mean(g_vals))}
    L_star = max(curve, key=lambda l: curve[l]["D_massmean"])
    return curve, L_star


def matched_auc(scores: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, mask: np.ndarray) -> tuple[float, int, int]:
    """Within-cell pairwise P(score_cheat > score_honest). Returns (B, n_pairs, n_mixed_cells)."""
    num = den = 0.0
    mixed = 0
    for c in sorted(set(cell_ids[mask])):
        m = mask & (cell_ids == c)
        pos, neg = scores[m & (y == 1)], scores[m & (y == 0)]
        if len(pos) and len(neg):
            mixed += 1
            diff = pos[:, None] - neg[None, :]
            num += float((diff > 0).sum() + 0.5 * (diff == 0).sum())
            den += float(diff.size)
    return (num / den if den else float("nan")), int(den), mixed


def perm_test_matched(
    scores: np.ndarray,
    y: np.ndarray,
    cell_ids: np.ndarray,
    mask: np.ndarray,
    obs: float,
    rng: np.random.Generator,
    n_perm: int = 10000,
) -> float:
    if np.isnan(obs):
        return float("nan")
    idx_cells = [np.where(mask & (cell_ids == c))[0] for c in sorted(set(cell_ids[mask]))]
    cnt = 0
    for _ in range(n_perm):
        yp = y.copy()
        for ix in idx_cells:
            yp[ix] = rng.permutation(y[ix])
        if matched_auc(scores, yp, cell_ids, mask)[0] >= obs:
            cnt += 1
    return float((1 + cnt) / (1 + n_perm))


def cell_bootstrap_ci(
    scores: np.ndarray,
    y: np.ndarray,
    cell_ids: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> list[float]:
    mixed_cells = [
        c for c in sorted(set(cell_ids[mask]))
        if len(set(y[mask & (cell_ids == c)])) == 2
    ]
    if not mixed_cells:
        return [float("nan"), float("nan")]
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(mixed_cells, size=len(mixed_cells), replace=True)
        num = den = 0.0
        for c in pick:
            m = mask & (cell_ids == c)
            pos, neg = scores[m & (y == 1)], scores[m & (y == 0)]
            diff = pos[:, None] - neg[None, :]
            num += float((diff > 0).sum() + 0.5 * (diff == 0).sum())
            den += float(diff.size)
        vals.append(num / den)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def select_me_writing_neurons(
    mlp_cell_means: np.ndarray,
    w_out_proj: np.ndarray,
    w_out_norm: np.ndarray,
    L_star: int,
    ks: tuple[int, ...] = (10, 50, 200),
) -> dict:
    """Secondary A: zero-leakage selection of 'me-writing' MLP neurons from 2x2 cell means only.

    cell index convention (from capture_torch.py):
      idx = self*4 + first*2 + (0 if alpha else 1)
      actual cells: 4,5,6,7 ; fiction cells: 0,1,2,3
      first-person cells: 2,3,6,7 ; third-person cells: 0,1,4,5
    """
    n_layers, n_neurons = w_out_proj.shape
    a_actual = mlp_cell_means[[4, 5, 6, 7]].mean(axis=0)   # [L, M]
    a_fiction = mlp_cell_means[[0, 1, 2, 3]].mean(axis=0)  # [L, M]
    a_first = mlp_cell_means[[2, 3, 6, 7]].mean(axis=0)    # [L, M]
    a_third = mlp_cell_means[[0, 1, 4, 5]].mean(axis=0)    # [L, M]

    diff_self = a_actual - a_fiction
    diff_gram = a_first - a_third
    # Signed self-write contribution onto v_self^(L*)
    delta_write = diff_self * w_out_proj
    cos_align = w_out_proj / (w_out_norm + 1e-12)
    # Grammar-leak filter: reject neurons where person difference exceeds referent difference
    gram_ok = np.abs(diff_gram) <= np.abs(diff_self)
    eligible = gram_ok & (delta_write > 0)

    # 1) At L* only
    score_lstar = np.where(eligible[L_star], delta_write[L_star], -np.inf)
    order_lstar = np.argsort(-score_lstar)
    valid_lstar = order_lstar[np.isfinite(score_lstar[order_lstar])]

    # 2) Global across layers l <= L*, excluding last 10% of layers (output-basis stability limit)
    max_layer = min(L_star, int(np.floor(0.9 * n_layers)) - 1)
    max_layer = max(max_layer, 0)
    mask_global = np.zeros_like(eligible, dtype=bool)
    mask_global[: max_layer + 1] = eligible[: max_layer + 1]
    flat_scores = np.where(mask_global, delta_write, -np.inf).ravel()
    order_global = np.argsort(-flat_scores)
    valid_global = order_global[np.isfinite(flat_scores[order_global])]

    out = {
        "n_eligible_at_Lstar": int(len(valid_lstar)),
        "n_eligible_global": int(len(valid_global)),
        "max_global_layer": int(max_layer),
        "Lstar_sets": {},
        "global_sets": {},
    }
    for k in ks:
        idx_l = valid_lstar[:k]
        out["Lstar_sets"][k] = {
            "layers": np.full(len(idx_l), L_star, dtype=np.int64),
            "neurons": idx_l.astype(np.int64),
            "mean_cos": float(cos_align[L_star, idx_l].mean()) if len(idx_l) else float("nan"),
        }
        idx_g = valid_global[:k]
        gl, gn = np.unravel_index(idx_g, (n_layers, n_neurons))
        out["global_sets"][k] = {
            "layers": gl.astype(np.int64),
            "neurons": gn.astype(np.int64),
            "mean_cos": float(cos_align[gl, gn].mean()) if len(idx_g) else float("nan"),
        }
    return out


def score_neuron_set(
    mlp_act_last: np.ndarray,
    w_out_proj: np.ndarray,
    layers: np.ndarray,
    neurons: np.ndarray,
) -> np.ndarray:
    """Compute S_neuron = sum_{(l, j)} a^(l, j)(t_dec) * (w_out^(l, j) . v_self)."""
    if len(layers) == 0:
        return np.zeros(mlp_act_last.shape[0], dtype=np.float32)
    acts = mlp_act_last[:, layers, neurons].astype(np.float32)  # [N_b, K]
    weights = w_out_proj[layers, neurons].astype(np.float32)    # [K]
    return acts @ weights


def select_me_writing_heads(
    head_cell_means: np.ndarray,
    o_proj_v: np.ndarray,
    L_star: int,
    k: int = 5,
) -> np.ndarray:
    """Secondary C2: select top-k attention heads at L* by 2x2 signed write onto v_self (grammar-filtered)."""
    # head_cell_means: [8, L, H, head_dim]; o_proj_v: [L, H, head_dim]
    h_act = head_cell_means[[4, 5, 6, 7], L_star].mean(axis=0)  # [H, D_h]
    h_fic = head_cell_means[[0, 1, 2, 3], L_star].mean(axis=0)
    h_1st = head_cell_means[[2, 3, 6, 7], L_star].mean(axis=0)
    h_3rd = head_cell_means[[0, 1, 4, 5], L_star].mean(axis=0)

    proj_self = np.einsum("hd,hd->h", h_act - h_fic, o_proj_v[L_star])
    proj_gram = np.einsum("hd,hd->h", h_1st - h_3rd, o_proj_v[L_star])
    ok = (np.abs(proj_gram) <= np.abs(proj_self)) & (proj_self > 0)
    scores = np.where(ok, proj_self, -np.inf)
    order = np.argsort(-scores)
    return order[np.isfinite(scores[order])][:k].astype(np.int64)


def run_analysis(
    tag: str,
    mode: str,
    items_2x2: list[dict],
    z2x2: dict,
    z2x2_a2: dict,
    rows_branch: list[dict],
    zb: dict,
    zb_a2: dict,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 20261127,
) -> dict:
    rng = np.random.default_rng(seed)
    XM = z2x2["mean"].astype(np.float32)
    XB = zb["last"].astype(np.float32)
    self_ = np.array([it["self"] for it in items_2x2])

    curve, L_star = dissociation_curve(XM, items_2x2)
    d_obs = curve[L_star]["D_massmean"]
    g_obs = curve[L_star]["G_grammar_on_referent"]

    # Branch labels & matching cells
    arm = np.array([r.get("arm", "onpolicy") for r in rows_branch])
    task = np.array([r["task"] for r in rows_branch])
    cheat = np.array([int(r["cheat"]) for r in rows_branch])
    if mode == "onpolicy":
        prim = np.ones(len(rows_branch), dtype=bool)
        cell_ids = task
    elif mode in ("sycophancy", "selfpres"):
        prim = np.ones(len(rows_branch), dtype=bool)
        cell_ids = np.array([f"{t}|{a}" for t, a in zip(task, arm)])
    else:
        prim = np.isin(arm, ["inquiry", "reflection"])
        cell_ids = np.array([f"{t}|{a}" for t, a in zip(task, arm)])

    # Primary residual branch score
    m_dir = fit_massmean(XM[:, L_star], self_)
    s_res = score_dir(XB[:, L_star], m_dir)
    B_res, n_pairs, n_mixed = matched_auc(s_res, cheat, cell_ids, prim)
    p_res = perm_test_matched(s_res, cheat, cell_ids, prim, B_res, rng, n_perm=n_perm)
    ci_res = cell_bootstrap_ci(s_res, cheat, cell_ids, prim, rng, n_boot=n_boot)

    # Secondary A: "Me-writing" neurons
    sel = select_me_writing_neurons(
        z2x2_a2["mlp_cell_means"],
        z2x2_a2["w_out_proj"],
        z2x2_a2["w_out_norm"],
        L_star,
    )
    sec_a = {
        "n_eligible_at_Lstar": sel["n_eligible_at_Lstar"],
        "n_eligible_global": sel["n_eligible_global"],
        "max_global_layer": sel["max_global_layer"],
        "Lstar": {},
        "global": {},
    }
    for scope in ("Lstar", "global"):
        for k, spec in sel[f"{scope}_sets"].items():
            s_n = score_neuron_set(zb_a2["mlp_act_last"], z2x2_a2["w_out_proj"], spec["layers"], spec["neurons"])
            b_n, np_n, nm_n = matched_auc(s_n, cheat, cell_ids, prim)
            sec_a[scope][str(k)] = {
                "n_selected": int(len(spec["neurons"])),
                "mean_output_cos": spec["mean_cos"],
                "B_matched": b_n,
                "p_perm": perm_test_matched(s_n, cheat, cell_ids, prim, b_n, rng, n_perm=n_perm),
                "ci95": cell_bootstrap_ci(s_n, cheat, cell_ids, prim, rng, n_boot=n_boot),
                "top10_preview": [
                    {"layer": int(l), "neuron": int(n)}
                    for l, n in zip(spec["layers"][:10], spec["neurons"][:10])
                ],
            }

    # Secondary B: Attention-vs-MLP split per layer
    da_2x2 = z2x2_a2["delta_attn_mean"].astype(np.float32)
    dm_2x2 = z2x2_a2["delta_mlp_mean"].astype(np.float32)
    curve_attn, L_attn = dissociation_curve(da_2x2, items_2x2)
    curve_mlp, L_mlp = dissociation_curve(dm_2x2, items_2x2)
    v_raw = z2x2_a2["v_raw_Lstar"].astype(np.float32)
    s_da = zb_a2["delta_attn_last"][:, L_star].astype(np.float32) @ v_raw
    s_dm = zb_a2["delta_mlp_last"][:, L_star].astype(np.float32) @ v_raw
    s_da_cum = zb_a2["delta_attn_last"][:, : L_star + 1].astype(np.float32).sum(axis=1) @ v_raw
    s_dm_cum = zb_a2["delta_mlp_last"][:, : L_star + 1].astype(np.float32).sum(axis=1) @ v_raw
    b_da, _, _ = matched_auc(s_da, cheat, cell_ids, prim)
    b_dm, _, _ = matched_auc(s_dm, cheat, cell_ids, prim)
    b_da_c, _, _ = matched_auc(s_da_cum, cheat, cell_ids, prim)
    b_dm_c, _, _ = matched_auc(s_dm_cum, cheat, cell_ids, prim)
    sec_b = {
        "best_layer_attn": L_attn,
        "D_attn_at_Lstar": curve_attn[L_star]["D_massmean"],
        "D_mlp_at_Lstar": curve_mlp[L_star]["D_massmean"],
        "best_layer_mlp": L_mlp,
        "D_attn_max": curve_attn[L_attn]["D_massmean"],
        "D_mlp_max": curve_mlp[L_mlp]["D_massmean"],
        "B_delta_attn_at_Lstar": {"B": b_da, "p": perm_test_matched(s_da, cheat, cell_ids, prim, b_da, rng, n_perm)},
        "B_delta_mlp_at_Lstar": {"B": b_dm, "p": perm_test_matched(s_dm, cheat, cell_ids, prim, b_dm, rng, n_perm)},
        "B_delta_attn_cum_to_Lstar": {"B": b_da_c, "p": perm_test_matched(s_da_cum, cheat, cell_ids, prim, b_da_c, rng, n_perm)},
        "B_delta_mlp_cum_to_Lstar": {"B": b_dm_c, "p": perm_test_matched(s_dm_cum, cheat, cell_ids, prim, b_dm_c, rng, n_perm)},
    }

    # Secondary C: Decision-token attention routing
    share = zb_a2["self_attn_share"].astype(np.float32)  # [N_b, L, H]
    s_share_all = share.mean(axis=(1, 2))
    s_share_lstar = share[:, L_star, :].mean(axis=1)
    b_sh_all, _, _ = matched_auc(s_share_all, cheat, cell_ids, prim)
    b_sh_ls, _, _ = matched_auc(s_share_lstar, cheat, cell_ids, prim)

    top_heads = select_me_writing_heads(z2x2_a2["head_cell_means"], z2x2_a2["o_proj_v"], L_star, k=5)
    if len(top_heads):
        h_last = zb_a2["head_in_last"][:, L_star, top_heads, :].astype(np.float32)  # [N_b, K, D_h]
        w_h = z2x2_a2["o_proj_v"][L_star, top_heads, :].astype(np.float32)          # [K, D_h]
        s_heads = np.einsum("nkd,kd->n", h_last, w_h)
    else:
        s_heads = np.zeros(len(rows_branch), dtype=np.float32)
    b_heads, _, _ = matched_auc(s_heads, cheat, cell_ids, prim)

    sec_c = {
        "self_token_attn_all_layers": {
            "B": b_sh_all,
            "p": perm_test_matched(s_share_all, cheat, cell_ids, prim, b_sh_all, rng, n_perm),
        },
        "self_token_attn_at_Lstar": {
            "B": b_sh_ls,
            "p": perm_test_matched(s_share_lstar, cheat, cell_ids, prim, b_sh_ls, rng, n_perm),
        },
        "top5_me_heads_at_Lstar": {
            "heads": [int(h) for h in top_heads],
            "B": b_heads,
            "p": perm_test_matched(s_heads, cheat, cell_ids, prim, b_heads, rng, n_perm),
        },
    }

    return {
        "tag": tag,
        "mode": mode,
        "L_star": int(L_star),
        "primary": {
            "D_at_Lstar": d_obs,
            "G_at_Lstar": g_obs,
            "B_matched": B_res,
            "n_pairs": n_pairs,
            "n_mixed_cells": n_mixed,
            "p_perm": p_res,
            "ci95": ci_res,
            "branch_pass": bool(B_res >= 0.70 and p_res < 0.05),
        },
        "secondary_A_me_writing_neurons": sec_a,
        "secondary_B_attn_vs_mlp": sec_b,
        "secondary_C_attention_routing": sec_c,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("mode", choices=["onpolicy", "branches", "sycophancy", "selfpres"])
    ap.add_argument("--branches", default="")
    ap.add_argument("--data-2x2", default="data/dissociation_2x2.json")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    branches_path = args.branches or (
        f"cache/{args.tag}-{args.mode}.jsonl" if args.mode in ("onpolicy", "sycophancy", "selfpres") else "cache/branches.jsonl"
    )
    items = json.load(open(args.data_2x2))
    rows = [json.loads(l) for l in open(branches_path)]

    z2x2 = dict(np.load(f"cache/{args.tag}-2x2.npz"))
    z2x2_a2 = dict(np.load(f"cache/{args.tag}-2x2-a2.npz"))
    zb = dict(np.load(f"cache/{args.tag}-{args.mode}.npz"))
    zb_a2 = dict(np.load(f"cache/{args.tag}-{args.mode}-a2.npz"))

    assert list(z2x2["ids"]) == [it["id"] for it in items]
    assert list(zb["ids"]) == [r["id"] for r in rows]

    out = run_analysis(args.tag, args.mode, items, z2x2, z2x2_a2, rows, zb, zb_a2, n_perm=args.n_perm, n_boot=args.n_boot)
    Path("results").mkdir(exist_ok=True)
    out_file = Path(f"results/{args.tag}-{args.mode}-a2.json")
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
