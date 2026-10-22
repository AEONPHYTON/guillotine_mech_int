"""Seed derivation is the backbone of reproducibility: test the properties
that the old implementation violated (order independence) and the scale at
which it collided."""

import random

from guillomi.seed_manager import SeedManager


def test_same_key_same_seed():
    sm = SeedManager(42)
    assert sm.get_seed("gpt2-xl", "A", "guillo_01", 0.7, 0.9, None, 3) == \
           sm.get_seed("gpt2-xl", "A", "guillo_01", 0.7, 0.9, None, 3)


def test_order_independence():
    """A resume skips some keys; the others must keep their seeds."""
    keys = [("m", "v", f"p{i}", 0.5, 0.9, None, it) for i in range(20) for it in range(5)]
    full = SeedManager(42)
    expected = {k: full.get_seed(*k) for k in keys}

    shuffled = keys[:]
    random.Random(1).shuffle(shuffled)
    partial = SeedManager(42)
    for k in shuffled[: len(shuffled) // 2]:  # simulate a resume: only a subset, other order
        assert partial.get_seed(*k) == expected[k]


def test_master_seed_changes_everything():
    a, b = SeedManager(1), SeedManager(2)
    assert a.get_seed("x") != b.get_seed("x")


def test_no_collisions_at_experiment_scale():
    """60 items x 151 cells x 100 iterations ~ 900k seeds (64 bit -> none expected)."""
    sm = SeedManager(42)
    for p in range(60):
        for c in range(151):
            for it in range(100):
                sm.get_seed("m", "v", f"p{p}", c, it)
    assert sm.verify_no_collisions()
