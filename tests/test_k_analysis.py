"""Guards of A7 (guillomi/k_analysis.py). Only the functions whose mistakes would silently change a number in the paper:
block / prefix readings, the majority rule with ties, the exact Poisson-binomial p and the plug-in entropy."""
import numpy as np

from guillomi.k_analysis import (ItemDraws, block_stats, entropy_bits, poisson_binomial_two_sided, prefix_stats)


def _item(codes, sol_code=0, vocab=None):
    codes = np.asarray(codes, dtype=np.int32)
    vocab = vocab or [f"a{i}" for i in range(int(codes.max()) + 1)]
    return ItemDraws("m", "x", "a0", False, 0.1, 1.0, codes, vocab, sol_code, codes == sol_code,
                     codes.copy(), "a0", True)


def _brute_blocks(codes, k, sol):
    out = []
    for b in range(len(codes) // k):
        blk = codes[b * k:(b + 1) * k]
        counts = {c: int((blk == c).sum()) for c in set(blk.tolist())}
        s = counts.get(sol, 0)
        o = max([n for c, n in counts.items() if c != sol], default=0)
        out.append((s > 0, s > o, s > 0 and s == o))
    return np.array(out, float).mean(axis=0)


def test_blocks_match_brute_force():
    rng = np.random.default_rng(0)
    codes = rng.choice(6, size=1200, p=[.25, .3, .2, .1, .1, .05])
    it = _item(codes)
    for k in (1, 7, 10, 100, 600, 1200):
        b = block_stats(it, k)
        want = _brute_blocks(codes, k, 0)
        assert (b["blk_pass_ft"], b["blk_majority_win"], b["blk_majority_tie"]) == tuple(want), k


def test_majority_tie_is_not_a_win_and_k1_equals_pass():
    it = _item([0, 1, 0, 1])            # solution 2 of 4 vs another answer 2 of 4: a tie
    s = prefix_stats(it, 4)
    assert not s["majority_win"] and s["majority_tie"] and s["solution_rank"] == 1.0
    one = block_stats(it, 1)
    assert one["blk_pass_ft"] == one["blk_majority_win"] == 0.5


def test_solution_never_seen_has_no_rank_and_no_win():
    it = _item([1, 2, 1, 2, 2], vocab=["a0", "a1", "a2"])
    s = prefix_stats(it, 5)
    assert np.isnan(s["solution_rank"]) and not s["found_ft"] and not s["majority_win"] and not s["majority_tie"]


def test_exact_poisson_binomial_matches_simulation_and_extremes():
    q = np.array([.9, .5, .2, .02])
    sims = (np.random.default_rng(1).uniform(size=(200_000, 4)) < q).sum(axis=1)
    for obs in (0, 1, 2, 3):
        two = 2 * min((sims <= obs).mean(), (sims >= obs).mean())
        assert abs(poisson_binomial_two_sided(q, obs) - min(1, two)) < 0.01
    assert poisson_binomial_two_sided(np.array([1.0, 1.0]), 2) == 1.0


def test_plug_in_entropy_known_values():
    assert abs(entropy_bits(np.array([5, 5])) - 1.0) < 1e-12
    assert entropy_bits(np.array([7, 0, 0])) == 0.0
    assert abs(entropy_bits(np.array([1, 1, 1, 1])) - 2.0) < 1e-12


def test_pooled_check_is_zero_when_observed_equals_expected():
    import pandas as pd
    from guillomi.k_analysis import pooled_early_draws_check
    t = pd.DataFrame({"model": ["m"] * 2, "K": [100, 100], "p": [0.1, 0.3], "hits_ft": [10, 30]})
    assert abs(pooled_early_draws_check(t, ks=(100,))["z"].iloc[0]) < 1e-12
