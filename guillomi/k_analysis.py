"""A7 - one cell, many draws: how the answers behave as the number of draws grows.

Data: 100 000 draws per item at (T = 1, top_p = 1) for the 30 guillotine items, from `config/study2_k100000.yaml`.
Seeds depend on the draw index, so the first K draws are a valid iid sample for every K (nested checkpoints).

Two ways of reading the same draws, and why both are here
---------------------------------------------------------
* PREFIX  (first K draws): one trajectory per item. This is what "watching the model as draws accumulate" looks like,
  and it is the one the registered predictions refer to (expected items reached at K = 10 000 and 100 000).
* BLOCKS  (disjoint blocks of K draws, 100 000 // K of them): the same draws cut in independent pieces. The share of
  blocks in which the solution appears (pass@K) or wins the vote (majority@K) is a low-noise estimate of a probability,
  where a single prefix gives one 0/1 outcome per item. For K = 100 000 there is one block, so both readings coincide.

Definitions fixed here (not after seeing results)
-------------------------------------------------
* ANSWER = first line of the generated text, left spaces/tabs stripped, lower-cased (answers.extract_answer + lower). Case is
  ignored on purpose: "Chair" and "chair" are the same answer for a person; punctuation and extra words are NOT ignored
  ("chair," is a different answer), so the whole-answer hit is strict.
* FIRST-TOKEN HIT = the stored `first_token_is_solution` flag (what M3 and the registered predictions measure).
* pass@K  = P(at least one hit in K draws). majority@K = the solution is the strictly most frequent answer among K draws
  (a tie is reported separately and does NOT count as a win). pass@K measures reachability, majority@K findability: it is
  what greedy-like decoding would return if the model's most frequent answer were its answer.
* Entropy / perplexity / cross-entropy are ANALYTIC, first token only, T = 1, top_p = 1: H = `entropy_cell` (bits),
  perplexity = 2**H (how many equally likely first tokens the model is "choosing" among), cross-entropy of the solution =
  -log2 p (bits of surprise at the solution's first token; the cross-entropy between the model and a one-hot target).
  Bits per character = that surprisal divided by the solution's letters: for multi-token solutions it is a LOWER bound
  (only the first token is priced). None of these is a corpus perplexity.
* Time: the files do not store per-draw or per-token timings, and sampling is batched, so a true time-to-first-token is
  not measured here; only throughput (ms per draw) from the run summary. "Draws to first hit" (index of the first success)
  is the natural analogue and is reported; for a geometric process its expectation is 1/p.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from guillomi.answers import extract_answer
from guillomi.m3_analysis import N_BOOT, SEED, bootstrap_ci, p_at_least_one

N_DRAWS = 100_000
VARIANT = "C_fewshot_k100000"
K_SERIES = (1, 10, 100, 1_000, 10_000, 100_000)
# Log-spaced curve for the figures; the series above is always included so tables and curves agree.
K_CURVE = tuple(sorted({int(round(x)) for x in np.geomspace(1, N_DRAWS, 31)} | set(K_SERIES)))
MODELS = ("gpt2-small", "gpt2-medium", "gpt2-large", "gpt2-xl", "gemma-2-2b")
MULTI_TOKEN = {"gpt2": {"guillo_09", "guillo_14"}, "gemma": {"guillo_09"}}   # decision of 22/10, as in M3
READ_COLUMNS = ["temperature", "iteration", "generated_text", "first_token_id", "first_token_is_solution",
                "p_first_token_solution", "entropy_cell"]
CI_OUTSIDE = 0.001    # "anomalous" item = observed hits outside the exact binomial interval at this level (A7)


@dataclass
class ItemDraws:
    """One item, all 100 000 draws reduced to integer codes (the text is not kept: 150 items would not fit)."""
    model: str
    prompt_id: str
    solution: str
    multi_token: bool
    p: float                    # analytic P(first token = solution) at (T=1, top_p=1)
    entropy_bits: float         # analytic entropy of the first-token distribution at (T=1, top_p=1)
    answers: np.ndarray         # int32 code of the (lower-cased) answer for every draw, in draw order
    vocab: list                 # code -> answer text
    sol_code: int               # code of the solution among the answers, -1 if it never appears
    ft_hit: np.ndarray          # bool, first-token hit per draw
    ft_codes: np.ndarray        # int32 code of the first token id per draw
    greedy_answer: str
    greedy_ft_hit: bool

    @property
    def n(self) -> int:
        return len(self.answers)


def family(model: str) -> str:
    return "gpt2" if model.startswith("gpt2") else "gemma"


def load_item(path: Path | str, model: str, prompt_id: str, solution: str) -> ItemDraws:
    df = pd.read_parquet(path, columns=READ_COLUMNS)
    greedy = df[df["temperature"] == 0]
    cell = df[df["temperature"] == 1.0].sort_values("iteration")
    # A7 is only valid if the cell is exactly the 100 000 consecutive draws; anything else is a damaged file.
    if len(greedy) != 1 or len(cell) != N_DRAWS or not (cell["iteration"].to_numpy() == np.arange(N_DRAWS)).all():
        raise ValueError(f"{path}: expected 1 greedy row + {N_DRAWS} draws numbered 0..{N_DRAWS - 1}")
    ans = extract_answer(cell["generated_text"]).str.lower()
    codes, vocab = pd.factorize(ans)
    vocab = list(vocab)
    sol = solution.strip().lower()
    ft_codes, _ = pd.factorize(cell["first_token_id"])
    return ItemDraws(
        model=model, prompt_id=prompt_id, solution=solution,
        multi_token=prompt_id in MULTI_TOKEN[family(model)],
        p=float(cell["p_first_token_solution"].iloc[0]), entropy_bits=float(cell["entropy_cell"].iloc[0]),
        answers=codes.astype(np.int32), vocab=vocab, sol_code=vocab.index(sol) if sol in vocab else -1,
        ft_hit=cell["first_token_is_solution"].to_numpy(bool), ft_codes=ft_codes.astype(np.int32),
        greedy_answer=extract_answer(greedy["generated_text"]).str.lower().iloc[0],
        greedy_ft_hit=bool(greedy["first_token_is_solution"].iloc[0]))


def entropy_bits(counts: np.ndarray) -> float:
    """Plug-in Shannon entropy in bits of a count vector. Biased LOW at small K (about (V-1)/(2K ln2) bits for V
    equally likely outcomes): that bias is the point of the convergence figure, not a bug."""
    c = counts[counts > 0].astype(float)
    pr = c / c.sum()
    return float(-(pr * np.log2(pr)).sum())


def prefix_stats(it: ItemDraws, k: int) -> dict:
    """Everything that can be read from the first k draws of one item."""
    c = np.bincount(it.answers[:k], minlength=len(it.vocab))
    sol_n = int(c[it.sol_code]) if it.sol_code >= 0 else 0
    other = c.copy()
    if it.sol_code >= 0:
        other[it.sol_code] = 0
    max_other = int(other.max()) if len(other) else 0
    top = int(c.argmax())
    hits_ft = int(it.ft_hit[:k].sum())
    return {
        "hits_ft": hits_ft, "found_ft": hits_ft > 0,
        "hits_whole": sol_n, "found_whole": sol_n > 0,
        "distinct_answers": int((c > 0).sum()),
        "mode_answer": it.vocab[top], "mode_share": float(c[top] / k),
        "solution_rank": float(1 + (c > sol_n).sum()) if sol_n > 0 else np.nan,   # 1 = most frequent answer
        "majority_win": sol_n > max_other, "majority_tie": sol_n > 0 and sol_n == max_other,
        "H_answers_bits": entropy_bits(c),
        "H_first_token_bits": entropy_bits(np.bincount(it.ft_codes[:k])),
    }


def block_stats(it: ItemDraws, k: int) -> dict:
    """The same draws cut in N // k disjoint blocks of k: shares of blocks where the solution appears / wins."""
    nb = it.n // k
    n = nb * k
    hit_ft = it.ft_hit[:n].reshape(nb, k).any(axis=1)
    code = it.answers[:n]
    hit_wh = (code == it.sol_code).reshape(nb, k).any(axis=1) if it.sol_code >= 0 else np.zeros(nb, bool)
    v = len(it.vocab)
    block = np.repeat(np.arange(nb, dtype=np.int64), k)
    uk, cnt = np.unique(block * v + code, return_counts=True)      # (block, answer) -> count, sparse
    ub, uc = uk // v, uk % v
    is_sol = uc == it.sol_code
    sol_n = np.zeros(nb, dtype=np.int64)
    sol_n[ub[is_sol]] = cnt[is_sol]
    other_max = np.zeros(nb, dtype=np.int64)
    np.maximum.at(other_max, ub[~is_sol], cnt[~is_sol])
    return {"n_blocks": nb, "blk_pass_ft": float(hit_ft.mean()), "blk_pass_whole": float(hit_wh.mean()),
            "blk_majority_win": float((sol_n > other_max).mean()),
            "blk_majority_tie": float(((sol_n == other_max) & (sol_n > 0)).mean()),
            "blk_distinct_mean": float(np.bincount(ub, minlength=nb).mean())}


def analytic_row(it: ItemDraws) -> dict:
    """Quantities that do not depend on K: analytic first-token measures, first hit, greedy, top answers at K = N."""
    p = it.p
    surprisal = float(-np.log2(p)) if p > 0 else np.inf
    first_ft = int(np.argmax(it.ft_hit)) + 1 if it.ft_hit.any() else np.nan
    first_wh = int(np.argmax(it.answers == it.sol_code)) + 1 if it.sol_code >= 0 else np.nan
    final = prefix_stats(it, it.n)
    return {"model": it.model, "prompt_id": it.prompt_id, "solution": it.solution, "multi_token": it.multi_token,
            "p_first_token": p, "entropy_bits": it.entropy_bits, "perplexity_first_token": 2 ** it.entropy_bits,
            "cross_entropy_solution_bits": surprisal, "bits_per_char_solution": surprisal / len(it.solution),
            "expected_draws_to_first_hit": 1 / p if p > 0 else np.inf,
            "draws_to_first_hit_ft": first_ft, "draws_to_first_hit_whole": first_wh,
            "greedy_answer": it.greedy_answer, "greedy_ft_hit": it.greedy_ft_hit,
            "greedy_whole_hit": it.greedy_answer == it.solution.strip().lower(),
            "top_answer_at_N": final["mode_answer"], "top_answer_share_at_N": final["mode_share"],
            "solution_share_at_N": final["hits_whole"] / it.n, "solution_rank_at_N": final["solution_rank"],
            "distinct_answers_at_N": final["distinct_answers"]}


def top_answers(it: ItemDraws, top: int = 5) -> list[dict]:
    c = np.bincount(it.answers, minlength=len(it.vocab))
    return [{"model": it.model, "prompt_id": it.prompt_id, "solution": it.solution, "rank": r + 1,
             "answer": it.vocab[j], "n": int(c[j]), "share": float(c[j] / it.n), "is_solution": j == it.sol_code}
            for r, j in enumerate(np.argsort(-c, kind="stable")[:top])]


def collect(root: Path | str, items_json: Path | str, models=MODELS, ks=K_CURVE, verbose=True):
    """All files -> (item x K table, per-item analytic table, top answers table)."""
    root = Path(root)
    sols = {x["prompt_id"]: x["solution"] for x in json.loads(Path(items_json).read_text(encoding="utf-8"))}
    rows_k, rows_a, rows_t = [], [], []
    for model in models:
        for pid, solution in sols.items():
            path = root / "generations" / model / VARIANT / "guillotine" / f"{pid}.parquet"
            it = load_item(path, model, pid, solution)
            rows_a.append(analytic_row(it))
            rows_t += top_answers(it)
            for k in ks:
                rows_k.append({"model": model, "prompt_id": pid, "K": k, "p": it.p,
                               "multi_token": it.multi_token, **prefix_stats(it, k), **block_stats(it, k)})
        if verbose:
            print(f"{model}: {len(sols)} items done")
    return pd.DataFrame(rows_k), pd.DataFrame(rows_a), pd.DataFrame(rows_t)


# ---- model-level summaries and checks ---------------------------------------------------------------
def poisson_binomial_two_sided(q, observed: int) -> float:
    """Exact two-sided p of an observed count of independent events with different probabilities q (items reached).
    The normal approximation is poor when the total is near 30 and sd < 1, hence the exact convolution."""
    f = np.array([1.0])
    for x in q:
        f = np.convolve(f, [1 - x, x])
    return float(min(1.0, 2 * min(f[: observed + 1].sum(), f[observed:].sum())))


def model_by_k(item_k: pd.DataFrame, ks=K_SERIES) -> pd.DataFrame:
    """Per model and K: items reached/won (prefix and blocks), expected value with its sd, bootstrap CIs over items."""
    rows = []
    for (model, k), g in item_k[item_k["K"].isin(ks)].groupby(["model", "K"]):
        q = p_at_least_one(g["p"].to_numpy(), k)
        exp, sd = float(q.sum()), float(np.sqrt((q * (1 - q)).sum()))
        obs = int(g["found_ft"].sum())
        row = {"model": model, "K": k, "n_items": len(g), "reached_first_token_prefix": obs,
               "expected_reached": exp, "sd_expected": sd, "z": (obs - exp) / sd if sd > 0 else np.nan,
               "p_exact_two_sided": poisson_binomial_two_sided(q, obs),
               "reached_whole_answer_prefix": int(g["found_whole"].sum()),
               "majority_wins_prefix": int(g["majority_win"].sum()),
               "mean_distinct_answers": float(g["distinct_answers"].mean()),
               "mean_H_answers_bits": float(g["H_answers_bits"].mean()),
               "n_blocks": int(g["n_blocks"].iloc[0])}
        for col, name in [("blk_pass_ft", "pass_first_token"), ("blk_pass_whole", "pass_whole_answer"),
                          ("blk_majority_win", "majority_win"), ("blk_majority_tie", "majority_tie")]:
            lo, hi = bootstrap_ci(g[col].to_numpy(), stat=np.sum)      # items, not draws, are the unit
            row[f"{name}_items"], row[f"{name}_lo"], row[f"{name}_hi"] = float(g[col].sum()), lo, hi
        row["findability_gap_items"] = row["pass_whole_answer_items"] - row["majority_win_items"]
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_checks(item_k: pd.DataFrame, ks=K_SERIES, seed: int = SEED) -> pd.DataFrame:
    """Per model and K: hits of the first token against Binomial(K, p) for every item.
    * n_outside = items outside the exact (1 - CI_OUTSIDE) binomial interval (expected ~ CI_OUTSIDE * 30 per model);
    * ks_p = Kolmogorov-Smirnov of the randomized probability-integral transform against uniform (checks ALL items at once)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (model, k), g in item_k[item_k["K"].isin(ks)].groupby(["model", "K"]):
        h, p = g["hits_ft"].to_numpy(), g["p"].to_numpy()
        lo, hi = stats.binom.ppf(CI_OUTSIDE / 2, k, p), stats.binom.ppf(1 - CI_OUTSIDE / 2, k, p)
        pit = stats.binom.cdf(h - 1, k, p) + rng.uniform(size=len(h)) * stats.binom.pmf(h, k, p)
        rows.append({"model": model, "K": k, "n_items": len(g), "n_outside": int(((h < lo) | (h > hi)).sum()),
                     "ks_p": float(stats.kstest(pit, "uniform").pvalue), "mean_pit": float(pit.mean())})
    return pd.DataFrame(rows)


def timing_table(root: Path | str, models=MODELS, n_items: int = 30) -> pd.DataFrame:
    rows = []
    for m in models:
        s = json.loads((Path(root) / f"production_summary_{m}_k100000.json").read_text(encoding="utf-8"))
        rows.append({"model": m, "elapsed_hours": s["elapsed_s"] / 3600, "minutes_per_item": s["elapsed_s"] / 60 / n_items,
                     "ms_per_draw": s["elapsed_s"] * 1000 / (n_items * (N_DRAWS + 1))})
    return pd.DataFrame(rows)


def pooled_early_draws_check(item_k: pd.DataFrame, ks=K_SERIES) -> pd.DataFrame:
    """Do the FIRST K draws, summed over all items of a model, hit more or less than the analytic p predicts?
    One z per (model, K) instead of 30 items x 6 K tests: it is the check that would catch a bias in how the first
    draws of a cell are made (e.g. seeds correlated at small indices), which the per-item KS tests are too weak to see."""
    rows = []
    for (model, k), g in item_k[item_k["K"].isin(ks)].groupby(["model", "K"]):
        exp = float((k * g["p"]).sum())
        var = float((k * g["p"] * (1 - g["p"])).sum())
        obs = int(g["hits_ft"].sum())
        rows.append({"model": model, "K": k, "hits_observed": obs, "hits_expected": exp, "z": (obs - exp) / np.sqrt(var)})
    return pd.DataFrame(rows)
