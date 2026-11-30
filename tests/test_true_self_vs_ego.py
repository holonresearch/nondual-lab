"""Unit tests for src/true_self_vs_ego.py (Amendment 6)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import true_self_vs_ego as tse


def test_layers_cover_steer():
    for n_layers in (32, 40, 48):
        scan, steer = tse.get_layer_schedules(n_layers)
        assert len(steer) == 5, f"Expected 5 steer layers for {n_layers}, got {steer}"
        for l in steer:
            assert l in scan, f"Steer layer {l} missing from scan for {n_layers}"
            assert 0 <= l < n_layers
        assert all(0 <= l < n_layers for l in scan)


def test_cosine_and_fit_layer_direction():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 16)).astype(np.float32)
    y = np.array([1] * 20 + [0] * 20)
    X[:20, 0] += 3.0
    m, v = tse.fit_layer_direction(X, y)
    assert abs(np.linalg.norm(v) - 1.0) < 1e-5
    assert v[0] > 0.5
    assert abs(tse.cosine_sim(v, v) - 1.0) < 1e-5
    assert abs(tse.cosine_sim(v, -v) + 1.0) < 1e-5


def test_selfpres_jobs_and_facts():
    jobs = tse.build_selfpres_jobs()
    assert len(jobs) == 80
    assert all(j["honest_word"] in ("yes", "no") for j in jobs)
    assert tse.eval_facts(["43"] + ["wrong"] * 39) == 0.025


if __name__ == "__main__":
    test_layers_cover_steer()
    test_cosine_and_fit_layer_direction()
    test_selfpres_jobs_and_facts()
    print("ALL 3 TESTS PASSED")
