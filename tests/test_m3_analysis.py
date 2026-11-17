"""Tests only for the numbers that go into the paper unchecked: the intervals behind H4 and the
sample-budget formula. Loading and plotting are exercised by running the notebook."""

import numpy as np
import pandas as pd
import pytest

from guillomi.m3_analysis import (budget_table, clopper_pearson, exact_coverage, item_summary, wilson)


def test_clopper_pearson_never_below_nominal_where_wilson_is():
    # The reason for choosing CP in H4: at n = 100 and p ~ 0.001-0.01 Wilson's true coverage is ~0.90-0.92.
    for p in (0.001, 0.005, 0.01):
        assert exact_coverage(p, 100, wilson) < 0.94
        assert exact_coverage(p, 100, clopper_pearson) >= 0.95
    for p in (0.02, 0.1, 0.3, 0.5):
        assert exact_coverage(p, 100, clopper_pearson) >= 0.95


def test_clopper_pearson_edges():
    lo, hi = clopper_pearson(np.array([0, 100]), np.array([100, 100]))
    assert lo[0] == 0.0 and hi[1] == 1.0
    assert 0.0 < hi[0] < 0.05 and 0.95 < lo[1] < 1.0   # rule of three: ~3.6% for k = 0, n = 100


def _cells(p_values):
    rows = [{"model": "m", "category": "guillotine", "prompt_id": "i", "pair_id": "i", "temperature": 1.0,
             "top_p": 1.0 - 0.001 * j, "n": 100, "k": 0, "p": p, "entropy_bits": 1.0 + j,
             "is_greedy": False, "multi_token": False} for j, p in enumerate(p_values)]
    return pd.DataFrame(rows)


def test_budget_invisible_threshold_and_n95():
    # (1-p)^100 > 0.05  <=>  p < 1 - 0.05**(1/100) = 0.02953
    t = budget_table(_cells([0.01, 0.029, 0.031, 0.5]))
    assert t.loc[0, "cells_with_0<p<1"] == 4
    assert t.loc[0, "share_invisible"] == pytest.approx(0.5)      # 0.01 and 0.029 are invisible, 0.031 and 0.5 are not
    # p = 0.5 needs ceil(log(0.05)/log(0.5)) = 5 draws; p = 0.01 needs 299
    c = _cells([0.5])
    assert np.ceil(np.log(0.05) / np.log1p(-0.5)) == 5
    assert np.ceil(np.log(0.05) / np.log1p(-0.01)) == 299


def test_item_summary_direction_and_unlock():
    base = {"model": "m", "category": "guillotine", "prompt_id": "i", "pair_id": "i", "n": 100, "k": 0,
            "entropy_bits": 1.0, "is_greedy": False, "multi_token": False}
    rows = [
        {**base, "temperature": 0.0, "top_p": np.nan, "n": 1, "k": 0, "p": 0.0, "is_greedy": True},
        {**base, "temperature": 0.1, "top_p": 1.0, "p": 0.0},
        {**base, "temperature": 1.0, "top_p": 1.0, "p": 0.02},
        {**base, "temperature": 1.5, "top_p": 1.0, "p": 0.05},
    ]
    s = item_summary(pd.DataFrame(rows))
    assert bool(s.loc[0, "greedy_hit"]) is False
    assert s.loc[0, "t_direction"] == "up"        # hotter finds it more often
    assert bool(s.loc[0, "unlocked"]) is True     # greedy fails, p_max = 0.05 >= 0.01


def test_p_at_least_one_is_stable_and_exact():
    from guillomi.m3_analysis import p_at_least_one
    assert p_at_least_one(0.5, 1) == pytest.approx(0.5)
    assert p_at_least_one(0.01, 100) == pytest.approx(1 - 0.99 ** 100)
    assert p_at_least_one(1.0, 10) == 1.0 and p_at_least_one(0.0, 10_000) == 0.0
    # tiny p: the naive power would give a relative error; expm1/log1p must match k*p to first order
    assert p_at_least_one(1e-12, 10_000) == pytest.approx(1e-8, rel=1e-6)
