import numpy as np

from core.pairing import build_pairs


def _setup(n=6000, m=1500, seed=0):
    r = np.random.default_rng(seed)
    people_split = r.choice(["train", "val", "test"], n, p=[.7, .15, .15])
    dm = r.choice([0.0, 1.0, np.nan], n, p=[.8, .15, .05])
    img_split = r.choice(["train", "val", "test"], m, p=[.7, .15, .15])
    grades = r.choice([0, 1, 2, 3, 4], m, p=[.5, .1, .27, .06, .07])
    return people_split, dm, img_split, grades


def test_pairs_never_cross_splits():
    ps, dm, isp, g = _setup()
    for mode in ("dm_conditioned", "random"):
        idx = build_pairs(ps, dm, isp, g, mode, 42)
        assert (isp[idx] == ps).all()


def test_dm_conditioned_rates():
    ps, dm, isp, g = _setup()
    idx = build_pairs(ps, dm, isp, g, "dm_conditioned", 42)
    ab = g[idx] >= 1
    assert abs(ab[dm == 1].mean() - 0.7) < 0.04
    assert abs(ab[dm == 0].mean() - 0.1) < 0.02
    assert abs(ab[np.isnan(dm)].mean() - (g >= 1).mean()) < 0.1  # missing DM -> roughly uniform


def test_random_pairing_independent_of_dm():
    ps, dm, isp, g = _setup()
    idx = build_pairs(ps, dm, isp, g, "random", 42)
    ab = g[idx] >= 1
    assert abs(ab[dm == 1].mean() - ab[dm == 0].mean()) < 0.05


def test_pairing_is_reproducible():
    ps, dm, isp, g = _setup()
    assert (build_pairs(ps, dm, isp, g, "random", 7) == build_pairs(ps, dm, isp, g, "random", 7)).all()
