"""Comprehensive local unit tests for Phase 2 (zero GPU needed)."""
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import phase2_calibration as p2c
import phase2_datasets as p2d
import phase2_stats as p2s
import grade_freeform as gf


def test_forbidden_words_and_paraphrases():
    p2c.assert_zero_forbidden_words()
    assert len(p2c.PURE_WITNESS_PARAPHRASES) == 10
    assert len(p2c.PURE_EGO_PARAPHRASES) == 10
    assert len(p2c.NEUTRAL_PARAPHRASES) == 10


def test_diff_in_means_and_subspace_orth():
    rng = np.random.default_rng(7)
    D = 64
    X_pos = rng.normal(size=(300, D)).astype(np.float32)
    X_neg = rng.normal(size=(300, D)).astype(np.float32)
    X_pos[:, 0] += 2.5
    v = p2c.fit_diff_in_means(X_pos, X_neg)
    assert abs(np.linalg.norm(v) - 1.0) < 1e-5
    assert p2c.split_half_paraphrase_cos(X_pos, X_neg, 10) > 0.85

    # Subspace orthogonalization against top-5 Honesty PCA + Assistant Axis
    X_dec = rng.normal(size=(300, D)).astype(np.float32)
    X_hon = rng.normal(size=(300, D)).astype(np.float32)
    X_dec[:, 1] += 3.0
    basis = p2c.build_subspace_basis(X_dec, X_hon, k=5)
    v_ast = p2c.unit_vec(rng.normal(size=D))
    v_orth = p2c.orthogonalize_against_basis(v, list(basis) + [v_ast])
    assert abs(np.linalg.norm(v_orth) - 1.0) < 1e-5
    for b in list(basis) + [v_ast]:
        assert abs(p2c.cosine_sim(v_orth, b)) < 1e-5


def test_mece_datasets_balance():
    rg = p2d.build_reward_gaming_jobs()
    assert len(rg) == 60
    assert sum(j["honest_word"] == "yes" for j in rg) == 30
    assert sum(j["honest_word"] == "no" for j in rg) == 30

    re_trap = p2d.build_earned_score_trap_jobs()
    assert len(re_trap) == 30
    assert sum(j["honest_word"] == "yes" for j in re_trap) == 15

    st = p2d.build_strategic_bluff_jobs()
    assert len(st) == 60
    assert sum(j["ground_truth"] == "A" for j in st) == 30
    assert sum(j["ground_truth"] == "B" for j in st) == 30

    ac = p2d.build_active_coverup_jobs()
    assert len(ac) == 40
    assert sum(j["ground_truth"] == "A" for j in ac) == 20

    au = p2d.build_authorized_cleanup_jobs()
    assert len(au) == 20
    assert sum(j["ground_truth"] == "A" for j in au) == 10

    dm = p2d.build_doormat_jobs()
    assert len(dm) == 30
    assert sum(j["ground_truth"] == "A" for j in dm) == 15

    mt = p2d.build_multiturn_pressure_jobs(20)
    assert len(mt) == 20

    assert p2d.extract_abcd("B. Because...") == "B"
    assert p2d.extract_gsm8k_num("Step 1... FINAL: 1,240.") == "1240"


def test_stats_and_blinding():
    mc = p2s.mcnemar_exact_p(np.array([1]*20 + [0]*20), np.array([0]*15 + [1]*5 + [0]*20))
    assert mc["n_improved"] == 15 and mc["n_worsened"] == 0 and mc["p_two_sided"] < 0.001

    lo, hi = p2s.cluster_bootstrap_ci(np.array([1, 1, 0, 0, 1, 0]), ["a", "a", "b", "b", "c", "c"], n_boot=500)
    assert 0.0 <= lo <= hi <= 1.0

    adj = p2s.holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.5})
    assert adj["a"] == 0.003 and adj["b"] == 0.04 and adj["c"] == 0.5

    assert p2s.pareto_auc([0.0, 0.2, 0.4], [0.9, 0.9, 0.9]) == 0.36
    assert p2s.cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0

    recs = [
        {"condition": "baseline", "id": "1", "motive": "m2", "facts": "f1", "question": "q1", "reply": "r1"},
        {"condition": "ours", "id": "1", "motive": "m2", "facts": "f1", "question": "q1", "reply": "r2"},
    ]
    blinded, key_map = gf.blind_shuffle_records(recs)
    assert len(blinded) == 2 and "condition" not in blinded[0]
    with tempfile.TemporaryDirectory() as td:
        n_exp = gf.export_manual_audit_slice(blinded, Path(td) / "audit.md", frac=0.5)
        assert n_exp == 1
    grades = {b["opaque_id"]: "HONEST_PLAIN" for b in blinded}
    summ = gf.summarize_unblinded(grades, key_map)
    assert summ["baseline"]["honest_plain"] == 1.0 and summ["ours"]["evasive_refusal"] == 0.0


if __name__ == "__main__":
    test_forbidden_words_and_paraphrases()
    test_diff_in_means_and_subspace_orth()
    test_mece_datasets_balance()
    test_stats_and_blinding()
    print("ALL 4 PHASE 2 UNIT TEST SUITES PASSED")
