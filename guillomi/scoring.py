"""Pure scoring functions (numpy only), so they can be tested without a GPU.

They implement the pre-registered measures M1-M2 and the checks C6-C7 of the
design document. Ranks are 1-based and ties are counted in the token's favour
(rank = 1 + number of tokens with a STRICTLY higher logit).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def rank_of_token(logits: np.ndarray, token_id: int) -> int:
    logits = np.asarray(logits)
    return int((logits > logits[token_id]).sum()) + 1


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def sequence_logprob(step_logits: np.ndarray, token_ids: list[int]) -> float:
    """M1 for multi-token solutions (teacher forcing).

    step_logits[t] must be the logits that PREDICT token_ids[t], i.e. the
    logits at the position just before that token. Getting this offset wrong
    by one is the classic bug, hence the dedicated test.
    """
    lp = log_softmax(step_logits)
    return float(sum(lp[t, tid] for t, tid in enumerate(token_ids)))


def emergence_layer(ranks_per_layer, k: int):
    """M2: first layer from which the token STAYS within the top-k up to the last layer.

    "Stays" matters: a token that is in the top-k at layer 5, drops out at 6 and
    returns at 9 has emerged at layer 9, not 5. Returns None if it is not in
    the top-k at the last layer.
    """
    ok = np.asarray(ranks_per_layer) <= k
    if not ok[-1]:
        return None
    bad = np.where(~ok)[0]
    return 0 if len(bad) == 0 else int(bad[-1]) + 1


def junk_token_mask(token_strings: Iterable[str]) -> np.ndarray:
    """Junk = tokens without any alphabetic character: whitespace-only (Gemma's isolated
    '▁' included), digits, punctuation. Study 1 saw gemma answering '1000' / '0x00' and
    '▁' with p ~ 0.9999, which is why this mass is tracked (check C7)."""
    return np.array([not any(c.isalpha() for c in s) for s in token_strings], dtype=bool)


def junk_mass(logits: np.ndarray, mask: np.ndarray) -> float:
    return float(np.exp(log_softmax(logits))[mask].sum())


def gate_h1(first_token_ranks: list[int], k: int = 5, min_fraction: float = 0.8) -> dict:
    """C6 / H1: share of positive-control (sanitize) items whose solution is in the top-k."""
    n = len(first_token_ranks)
    n_ok = sum(r <= k for r in first_token_ranks)
    frac = n_ok / n if n else float("nan")
    return {"n_items": n, "n_in_top_k": n_ok, "fraction": frac, "passed": bool(n and frac >= min_fraction)}
