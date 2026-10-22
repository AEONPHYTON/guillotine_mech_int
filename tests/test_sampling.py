"""The transformation is pinned against the Study 1 numpy implementation (independent code path).

Critical because H4 compares the analytic probability with the sampler: if both used a wrong
transformation the comparison would pass and be meaningless."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from guillomi.sampling import (build_grid, blocks_by_temperature, entropy_bits, make_generators,  # noqa: E402
                               sample_rows, transform_logits)


def reference(logits, temperature, top_p):
    """Copy of Study 1 `apply_temperature_top_p` (numpy, argsort/searchsorted based)."""
    if temperature <= 0:
        probs = np.zeros_like(logits, dtype=np.float64)
        probs[int(np.argmax(logits))] = 1.0
        return probs
    scaled = logits / temperature
    e = np.exp(scaled - np.max(scaled))
    probs = e / e.sum()
    if top_p is not None and top_p < 1.0:
        order = np.argsort(probs)[::-1]
        cumulative = np.cumsum(probs[order])
        cutoff = int(np.searchsorted(cumulative, top_p)) + 1
        mask = np.zeros_like(probs, dtype=bool)
        mask[order[:cutoff]] = True
        probs = np.where(mask, probs, 0.0)
        probs = probs / probs.sum()
    return probs


@pytest.mark.parametrize("temperature", [0.0, 0.1, 0.7, 1.0, 1.5])
@pytest.mark.parametrize("top_p", [None, 0.1, 0.5, 0.9, 1.0])
def test_transform_matches_numpy_reference(temperature, top_p):
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=500)
    got = transform_logits(torch.from_numpy(logits), temperature, top_p).numpy()
    np.testing.assert_allclose(got, reference(logits, temperature, top_p), atol=1e-12)


def test_top_p_always_keeps_the_best_token_and_includes_the_crossing_token():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=torch.float64))
    # top_p tiny: only the best token; 0.5 reached exactly by the first token: only it;
    # 0.6: the second token CROSSES the threshold and must be included.
    assert transform_logits(logits, 1.0, 0.01).nonzero().flatten().tolist() == [0]
    assert transform_logits(logits, 1.0, 0.6).nonzero().flatten().tolist() == [0, 1]
    assert transform_logits(logits, 1.0, 0.9).nonzero().flatten().tolist() == [0, 1, 2]
    assert torch.isclose(transform_logits(logits, 1.0, 0.6).sum(), torch.tensor(1.0, dtype=torch.float64))


def test_batched_equals_row_by_row():
    logits = torch.randn(4, 300)
    batched = transform_logits(logits, 0.8, 0.7)
    for i in range(4):
        assert torch.allclose(batched[i], transform_logits(logits[i], 0.8, 0.7))


def test_grid_has_151_cells_and_15001_rows():
    cfg = {"grid_A": {"temperature": [round(0.1 * i, 1) for i in range(1, 16)],
                      "top_p": [round(0.1 * i, 1) for i in range(1, 11)]}, "n_iterations": 100}
    grid = build_grid(cfg)
    assert len(grid) == 151 and sum(c.n_iterations for c in grid) == 15001
    blocks = blocks_by_temperature(grid)
    assert len(blocks) == 16 and len(blocks[0]) == 1 and all(len(b) == 10 for b in blocks[1:])


def test_sampling_depends_on_the_row_seed_only_not_on_the_batch():
    probs = torch.softmax(torch.randn(50, dtype=torch.float64), dim=-1)
    seeds = [11, 22, 33, 44]
    together = sample_rows(probs.expand(4, -1), make_generators(seeds, "cpu"))
    alone = [sample_rows(probs.expand(1, -1), make_generators([s], "cpu"))[0] for s in seeds]
    assert together.tolist() == [int(a) for a in alone]


def test_entropy_of_uniform_is_log2_n():
    assert abs(entropy_bits(torch.full((8,), 1 / 8, dtype=torch.float64)) - 3.0) < 1e-12


def test_topk_shortcut_gives_the_same_nucleus_as_the_full_sort():
    """Rows mixing a sharp distribution (nucleus inside the top-k) and a flat one (needs the fallback)."""
    g = torch.Generator().manual_seed(0)
    sharp = torch.randn(3, 2000, generator=g, dtype=torch.float64) * 4
    flat = torch.randn(3, 2000, generator=g, dtype=torch.float64) * 0.05
    logits = torch.cat([sharp, flat])
    for T, p in [(1.0, 0.9), (0.7, 0.5), (1.5, 0.95)]:
        fast = transform_logits(logits, T, p, topk=64)
        full = transform_logits(logits, T, p, topk=10**9)
        assert torch.equal(fast > 0, full > 0)
        assert torch.allclose(fast, full, atol=1e-15)
