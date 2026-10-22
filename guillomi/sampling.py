"""Sampling grid and the ONE logit transformation shared by the analytic measure (M3) and the sampler.

Why a single function
---------------------
H4 asks whether the empirical frequency of the correct first token equals the analytic probability.
If the analytic side and the sampler each had their own temperature / top-p code, a disagreement
could be a bug in either, and an agreement could hide the same bug in both. Here both call
`transform_logits`, so H4 tests the sampling machinery (seeds, multinomial, batching), and the
transformation itself is pinned by `tests/test_sampling.py` against an independent numpy reference
(the Study 1 implementation, which mirrored HuggingFace / TransformerLens semantics).

Conventions (fixed, because they change which tokens can be drawn):
* temperature is applied first, then nucleus filtering, then renormalisation;
* nucleus = the smallest set of tokens, taken by descending probability, whose cumulative mass
  reaches top_p (the token that crosses the threshold is INCLUDED; the best token is always kept);
* T <= 0 means greedy: all the mass on the argmax (lowest index on exact ties);
* everything is computed in float64: the logits are float32, but a float32 softmax over a 256k
  vocabulary at T = 0.1 loses digits that the binomial check of H4 would otherwise have to absorb.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GridCell:
    temperature: float
    top_p: float | None  # None only for the greedy cell (T = 0): no nucleus is defined there
    n_iterations: int


def build_grid(sampling_cfg: dict) -> list[GridCell]:
    """Grid A of the design: T = 0 once, then every (T, top_p) with n_iterations draws each.

    151 cells and 15 001 rows per item with the default configuration. The order is fixed
    (T ascending, then top_p ascending) because the resume logic and the output files rely on it.
    """
    grid = sampling_cfg["grid_A"]
    cells = [GridCell(0.0, None, 1)]
    for t in grid["temperature"]:
        for p in grid["top_p"]:
            cells.append(GridCell(float(t), float(p), int(sampling_cfg["n_iterations"])))
    return cells


def blocks_by_temperature(grid: list[GridCell]) -> list[list[GridCell]]:
    """Cells grouped by temperature: the unit that is saved (and therefore resumed) in one piece."""
    blocks: dict[float, list[GridCell]] = {}
    for cell in grid:
        blocks.setdefault(cell.temperature, []).append(cell)
    return list(blocks.values())


NUCLEUS_TOPK = 4096  # how many tokens the nucleus search looks at before falling back to a full sort


def _nucleus_from_sorted(sorted_probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep-mask on probabilities already sorted in descending order.

    Mass strictly BEFORE each token: a token stays if the nucleus has not yet reached top_p when it
    arrives. Shifting the cumsum (instead of subtracting) keeps this exact."""
    cumulative = sorted_probs.cumsum(dim=-1)
    before = torch.cat([torch.zeros_like(cumulative[..., :1]), cumulative[..., :-1]], dim=-1)
    return sorted_probs * (before < top_p)


def _nucleus_full(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, order = torch.sort(probs, dim=-1, descending=True, stable=True)
    kept = _nucleus_from_sorted(sorted_probs, top_p)
    return torch.zeros_like(probs).scatter_(-1, order, kept)


def transform_logits(logits: torch.Tensor, temperature: float, top_p: float | None,
                     topk: int = NUCLEUS_TOPK) -> torch.Tensor:
    """Raw logits [..., V] -> sampling distribution [..., V] (float64), see the module docstring.

    Speed (measured on Gemma, V = 256k, 100 rows: the full float64 sort cost ~0.5 s per call): the
    nucleus almost always lies inside the `topk` most probable tokens, so only those are sorted. A
    row whose top-`topk` mass is still below top_p (very flat distributions: high T and high top_p)
    is recomputed with the full sort, so the result is the same set of tokens either way. The only
    difference between the two paths is the order of tokens with EXACTLY equal probability at the
    nucleus boundary, which is arbitrary in both; the function stays deterministic."""
    x = logits.to(torch.float64)
    if temperature <= 0:
        probs = torch.zeros_like(x)
        probs.scatter_(-1, x.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    probs = torch.softmax(x / temperature, dim=-1)
    if top_p is None or top_p >= 1.0:
        return probs
    k = min(topk, probs.shape[-1])
    if k >= probs.shape[-1]:
        filtered = _nucleus_full(probs, top_p)
    else:
        top_vals, top_idx = torch.topk(probs, k, dim=-1)  # descending
        kept = _nucleus_from_sorted(top_vals, top_p)
        filtered = torch.zeros_like(probs).scatter_(-1, top_idx, kept)
        incomplete = top_vals.sum(dim=-1) < top_p  # nucleus may extend beyond the first k tokens
        if bool(incomplete.any()):
            rows = incomplete.nonzero(as_tuple=True)
            filtered[rows] = _nucleus_full(probs[rows], top_p)
    return filtered / filtered.sum(dim=-1, keepdim=True)


def entropy_bits(probs: torch.Tensor) -> float:
    """Shannon entropy in bits of a 1-D distribution (0 * log 0 = 0)."""
    p = probs[probs > 0]
    return float(-(p * torch.log2(p)).sum())


def make_generators(seeds: list[int], device: str) -> list[torch.Generator]:
    """One generator per ROW, seeded with that row's 64-bit seed.

    Per-row generators make a row's random draws independent of which other rows share its batch,
    which is what lets a resume (or a different micro-batch) reproduce the same random numbers.
    """
    gens = []
    for s in seeds:
        g = torch.Generator(device=device)
        g.manual_seed(int(s))
        gens.append(g)
    return gens


def sample_rows(probs: torch.Tensor, generators: list[torch.Generator]) -> torch.Tensor:
    """Draw one token per row. probs: [B, V] (rows may be views of the same tensor), float64."""
    out = torch.empty(len(generators), dtype=torch.long, device=probs.device)
    for i, g in enumerate(generators):
        out[i] = torch.multinomial(probs[i], 1, generator=g)
    return out
