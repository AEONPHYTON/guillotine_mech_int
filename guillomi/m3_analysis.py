"""Analysis of M3 (analytic first-token probability of the solution, per sampling cell).

Why this module exists and what it does NOT need
------------------------------------------------
`p_first_token_solution` and `entropy_cell` are written in every Parquet row at generation time,
computed with the very same `transform_logits` the sampler uses (guillomi/sampling.py) and
constant within a cell. M3 can therefore be analysed from the Parquet files alone: no GPU, no
torch, no HDF5. Check C12/07 already verified that these values equal the softmax of the stored
logits at T = 1, top_p = 1, so re-deriving them here would add nothing.

Everything declared in docs/PIANO_ANALISI_M3.md (constants below, tables, decision rules) was
fixed BEFORE this code was run on the full data. The constants at the top are the ones the plan
names; change them only through docs/deviazioni.md.

Unit of analysis is the ITEM (design doc, 3.3). Cells are never treated as independent
observations for inference: every interval that is not an exact binomial one comes from a
bootstrap that resamples items.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---- constants declared in the plan (docs/PIANO_ANALISI_M3.md, sez. 4) ---------------------------
PURE_SAMPLING = (1.0, 1.0)   # (T, top_p): sampling from the model distribution, no truncation
LOW_T = (0.1, 1.0)           # lowest temperature, no truncation
HIGH_T = (1.5, 1.0)          # highest temperature, no truncation
UNLOCK_P = 0.01              # an item is "unlocked by decoding" if greedy fails but some cell has p >= this
MISS_MAX = 0.05              # a cell is "invisible" at n draws if P(zero hits) = (1-p)^n exceeds this
CONFIDENCE = 0.95
N_BOOT = 2000                # as in the design doc, 3.3
SEED = 42                    # the study's mother seed

CELL_COLUMNS = ["model_id", "category", "prompt_id", "temperature", "top_p", "iteration",
                "first_token_is_solution", "p_first_token_solution", "entropy_cell"]
KEY = ["model", "category", "prompt_id", "pair_id"]


# ---- loading --------------------------------------------------------------------------------------
def summarize_item_file(path: Path | str) -> pd.DataFrame:
    """One Parquet file (15 001 rows) -> one row per cell (151 rows).

    Fails loudly if p or the entropy are not constant inside a cell: that would mean the file does
    not have the structure every later step assumes (07_verify_production checks it too, but this
    module must not silently average over a broken cell)."""
    df = pd.read_parquet(path, columns=CELL_COLUMNS)
    df["top_p"] = df["top_p"].astype("float64")  # nullable Float64 -> NaN for the greedy row
    grouped = df.groupby(["temperature", "top_p"], dropna=False, sort=True)
    out = grouped.agg(
        model=("model_id", "first"), category=("category", "first"), prompt_id=("prompt_id", "first"),
        n=("iteration", "size"), k=("first_token_is_solution", "sum"),
        p_min=("p_first_token_solution", "min"), p_max=("p_first_token_solution", "max"),
        entropy_bits=("entropy_cell", "first"),
    ).reset_index()
    if not np.allclose(out["p_min"], out["p_max"], rtol=0, atol=1e-12):
        raise ValueError(f"{path}: p_first_token_solution is not constant inside a cell")
    out["p"] = out["p_min"]
    out["k"] = out["k"].astype(int)
    return out.drop(columns=["p_min", "p_max"])


def _pair_map(data_dir: Path) -> dict[str, str]:
    """prompt_id -> the guillotine item it derives from (identity for guillotine items).

    Needed for the paired guillotine/sanitize comparison and because multi-token solutions are
    declared per guillotine item: the sanitize partner repeats the same word."""
    mapping: dict[str, str] = {}
    for fname in ("guillotine.json", "guillotine_sanitize.json"):
        path = data_dir / fname
        if not path.exists():
            continue
        for it in json.loads(path.read_text(encoding="utf-8")):
            mapping[it["prompt_id"]] = it.get("source_prompt_id", it["prompt_id"])
    return mapping


def load_cell_table(generations_root: Path | str, models: list[str], data_dir: Path | str,
                    multi_token_items: dict[str, list[str]], strict: bool = True) -> pd.DataFrame:
    """All items of all models -> one row per (model, item, cell).

    strict=True (production): every model must have exactly the items of the data files, each with
    151 cells and n = 100 draws (n = 1 for the greedy cell). strict=False exists only for tests on
    a handful of files."""
    root, data_dir = Path(generations_root), Path(data_dir)
    pair = _pair_map(data_dir)
    frames = []
    for model in models:
        files = sorted((root / model / "C_fewshot").glob("*/*.parquet"))
        if strict and len(files) != len(pair):
            raise ValueError(f"{model}: found {len(files)} parquet files, expected {len(pair)}")
        for f in files:
            frames.append(summarize_item_file(f))
    cells = pd.concat(frames, ignore_index=True)
    cells["pair_id"] = cells["prompt_id"].map(pair).fillna(cells["prompt_id"])
    cells["is_greedy"] = cells["temperature"] == 0
    family = cells["model"].map(lambda m: "gpt2" if m.startswith("gpt2") else m)
    cells["multi_token"] = [pid in set(multi_token_items.get(fam, [])) for pid, fam in zip(cells["pair_id"], family)]
    if strict:
        per_item = cells.groupby(["model", "prompt_id"]).size()
        bad_cells = per_item[per_item != 151]
        bad_n = cells[(cells["n"] != np.where(cells["is_greedy"], 1, 100))]
        if len(bad_cells) or len(bad_n):
            raise ValueError(f"unexpected cell structure: {len(bad_cells)} items without 151 cells, {len(bad_n)} cells with wrong n")
    return cells


# ---- intervals ------------------------------------------------------------------------------------
def clopper_pearson(k, n, alpha: float = 1 - CONFIDENCE):
    """Exact binomial interval. Chosen over Wilson for H4 on purpose: with n = 100 the true coverage
    of the Wilson interval falls to 0.90-0.92 when p is around 0.001-0.01 (see plan, sez. 3), so a
    correct sampler would look 'significantly below 95%'. Clopper-Pearson never falls below the
    nominal level, so a coverage deficit can only come from a real discrepancy."""
    k, n = np.asarray(k), np.asarray(n)
    lo = np.where(k == 0, 0.0, stats.beta.ppf(alpha / 2, np.maximum(k, 1), n - k + 1))
    hi = np.where(k == n, 1.0, stats.beta.ppf(1 - alpha / 2, k + 1, np.maximum(n - k, 1)))
    return lo, hi


def wilson(k, n, z: float = 1.959964):
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    ph = k / n
    denom = 1 + z * z / n
    centre = ph + z * z / (2 * n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return (centre - half) / denom, (centre + half) / denom


def exact_coverage(p: float, n: int, interval) -> float:
    """True probability that `interval(k, n)` contains p, enumerating every k (no simulation)."""
    k = np.arange(n + 1)
    lo, hi = interval(k, np.full_like(k, n))
    return float(stats.binom.pmf(k, n, p)[(lo <= p) & (p <= hi)].sum())


def bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    """CI of sum(num)/sum(den) resampling ITEMS (one entry of num/den per item)."""
    rng = np.random.default_rng(seed)
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    ratios = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1)
    return tuple(np.quantile(ratios, [0.025, 0.975]))


def bootstrap_ci(values, stat=np.nanmedian, n_boot: int = N_BOOT, seed: int = SEED):
    """Percentile CI of a statistic over ITEMS (NaN items are dropped, not imputed)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    return tuple(np.quantile([stat(v[i]) for i in idx], [0.025, 0.975]))


# ---- A1: sampler validation (H4) --------------------------------------------------------------------
def coverage_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Share of informative cells (0 < p < 1, T > 0) whose Clopper-Pearson interval contains p.

    Cells with p = 0 or p = 1 cannot disagree (k is forced); they are reported apart, together with
    the count of IMPOSSIBLE events (a hit where p = 0, or a miss where p = 1), which must be zero.
    Interval of the coverage: bootstrap over items."""
    ng = cells[~cells["is_greedy"]].copy()
    ng["informative"] = (ng["p"] > 0) & (ng["p"] < 1)
    lo, hi = clopper_pearson(ng["k"].to_numpy(), ng["n"].to_numpy())
    ng["covered"] = (lo <= ng["p"]) & (ng["p"] <= hi)
    ng["impossible"] = ((ng["p"] == 0) & (ng["k"] > 0)) | ((ng["p"] == 1) & (ng["k"] < ng["n"]))
    rows = []
    for model, d in ng.groupby("model", sort=False):
        inf = d[d["informative"]]
        per_item = inf.groupby("prompt_id").agg(cov=("covered", "sum"), tot=("covered", "size"))
        ci = bootstrap_ratio_ci(per_item["cov"].to_numpy(), per_item["tot"].to_numpy())
        rows.append({
            "model": model, "cells": len(d), "informative_cells": len(inf),
            "coverage": inf["covered"].mean(), "coverage_ci_lo": ci[0], "coverage_ci_hi": ci[1],
            "impossible_events": int(d["impossible"].sum()),
        })
    return pd.DataFrame(rows)


# ---- A2: three readings of "accuracy" per item -------------------------------------------------------
def _p_at(ng: pd.DataFrame, cell: tuple[float, float]) -> pd.Series:
    sel = ng[np.isclose(ng["temperature"], cell[0]) & np.isclose(ng["top_p"], cell[1])]
    return sel.set_index(KEY)["p"]


def item_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, item): greedy verdict, pure sampling, grid statistics, direction of T.

    greedy_hit    : the first token of the solution is the argmax (T = 0 cell has k = 1).
    p_pure        : p at (T = 1, top_p = 1).
    p_grid_mean   : mean of p over the 150 non-greedy cells (equal weights: 'accuracy averaged over
                    decoding settings'; the weights are the grid's, not a claim about usage).
    p_max / argmax: best cell of the grid.
    unlocked      : greedy fails but some cell has p >= UNLOCK_P.
    t_direction   : sign of p(T=0.1, top_p=1) - p(T=1.5, top_p=1): 'down' = a hotter model finds the
                    solution LESS, 'up' = MORE, 'flat' = identical (both 0 or both 1 in practice)."""
    ng = cells[~cells["is_greedy"]]
    greedy = cells[cells["is_greedy"]].set_index(KEY)["k"].astype(bool).rename("greedy_hit")
    agg = ng.groupby(KEY).agg(p_grid_mean=("p", "mean"), p_max=("p", "max"), p_min=("p", "min"))
    best = ng.loc[ng.groupby(KEY)["p"].idxmax()].set_index(KEY)[["temperature", "top_p"]]
    best.columns = ["argmax_T", "argmax_top_p"]
    out = agg.join(best).join(greedy)
    out["p_pure"] = _p_at(ng, PURE_SAMPLING)
    out["p_lowT"], out["p_highT"] = _p_at(ng, LOW_T), _p_at(ng, HIGH_T)
    out["unlocked"] = (~out["greedy_hit"]) & (out["p_max"] >= UNLOCK_P)
    diff = out["p_lowT"] - out["p_highT"]
    out["t_direction"] = np.where(diff > 0, "down", np.where(diff < 0, "up", "flat"))
    mt = cells.drop_duplicates(KEY).set_index(KEY)["multi_token"]
    return out.join(mt).reset_index()


def model_summary(items: pd.DataFrame) -> pd.DataFrame:
    """Per model and category: how many items each reading 'solves'.

    Intervals are bootstrap over items. 'greedy_hits' is a count; the others are mean probabilities."""
    rows = []
    for (model, cat), d in items.groupby(["model", "category"], sort=False):
        row = {"model": model, "category": cat, "items": len(d), "greedy_hits": int(d["greedy_hit"].sum()),
               "unlocked": int(d["unlocked"].sum())}
        for col in ["p_pure", "p_grid_mean", "p_max"]:
            lo, hi = bootstrap_ci(d[col].to_numpy(), stat=np.mean)
            row.update({col: d[col].mean(), f"{col}_ci_lo": lo, f"{col}_ci_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


# ---- A3: sample budget -------------------------------------------------------------------------------
def budget_table(cells: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    """How often does a budget of n draws per cell fail to see the solution at all?

    p_miss = (1-p)^n is the probability of ZERO hits; a cell is 'invisible' when it exceeds MISS_MAX
    although p > 0. n95 = draws needed to see at least one hit with probability 0.95. Both come from
    the analytic p, so they carry no sampling noise."""
    ng = cells[(~cells["is_greedy"]) & (cells["p"] > 0) & (cells["p"] < 1)].copy()
    ng["p_miss"] = (1 - ng["p"]) ** n
    ng["invisible"] = ng["p_miss"] > MISS_MAX
    ng["n95"] = np.ceil(np.log(1 - CONFIDENCE) / np.log1p(-ng["p"]))
    rows = []
    for (model, cat), d in ng.groupby(["model", "category"], sort=False):
        per_item = d.groupby("prompt_id").agg(inv=("invisible", "sum"), tot=("invisible", "size"))
        ci = bootstrap_ratio_ci(per_item["inv"].to_numpy(), per_item["tot"].to_numpy())
        rows.append({"model": model, "category": cat, "cells_with_0<p<1": len(d),
                     "share_invisible": d["invisible"].mean(), "share_invisible_ci_lo": ci[0], "share_invisible_ci_hi": ci[1],
                     "median_n95": float(d["n95"].median()), "p90_n95": float(d["n95"].quantile(0.9))})
    return pd.DataFrame(rows)


# ---- A4: entropy and p along the grid ----------------------------------------------------------------
def entropy_p_correlation(cells: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Within each item, Spearman between the cell entropy and p over the 150 non-greedy cells.

    EXPLORATORY and partly mechanical: both quantities are functions of (T, top_p), so a positive rho
    for items whose solution is not the mode is what flattening the distribution produces by
    construction. The point of reporting it is to show that 'correct answers come with higher entropy'
    (Study 1) is expected there, not a paradox about confidence. Items where p is constant give NaN."""
    ng = cells[~cells["is_greedy"]]
    rows = []
    for key, d in ng.groupby(KEY):
        rho = np.nan
        if d["p"].nunique() > 1 and d["entropy_bits"].nunique() > 1:
            rho = stats.spearmanr(d["entropy_bits"], d["p"]).statistic
        rows.append({**dict(zip(KEY, key)), "rho_entropy_p": rho})
    corr = pd.DataFrame(rows).merge(items[KEY + ["greedy_hit"]], on=KEY)
    out = []
    # Split by category: the plan reads the guillotine as the result and the sanitize (a copy task) only
    # as contrast; pooling them mixes a semantic puzzle with a copy task.
    for (model, cat, hit), d in corr.groupby(["model", "category", "greedy_hit"], sort=False):
        lo, hi = bootstrap_ci(d["rho_entropy_p"].to_numpy())
        out.append({"model": model, "category": cat, "greedy_hit": bool(hit), "items": len(d),
                    "items_with_rho": int(d["rho_entropy_p"].notna().sum()),
                    "median_rho": float(np.nanmedian(d["rho_entropy_p"])) if d["rho_entropy_p"].notna().any() else np.nan,
                    "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out)


# ---- A6a: item-by-item budget table at pure sampling ----------------------------------------------------
BUDGETS = (100, 1000, 10000)
K_GRID = (1, 3, 10, 30, 100, 300, 1000, 10000)


def p_at_least_one(p, k):
    """P(at least one hit in k independent draws) = 1 - (1-p)^k, computed as -expm1(k*log1p(-p)).

    The direct power loses all digits when p is tiny (1 - (1 - 1e-9)^10000 would be ~1e-5 with a large
    relative error in float64); expm1/log1p keep it exact. p = 1 returns 1 without a log(0)."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):
        out = -np.expm1(k * np.log1p(-np.minimum(p, 1.0)))
    return np.where(p >= 1.0, 1.0, out)


def budget_items_table(cells: pd.DataFrame, budgets=BUDGETS) -> pd.DataFrame:
    """One row per (model, item) at the pure-sampling cell: p, observed hits in the 100 real draws,
    and the exact probability of seeing the solution at least once in 100 / 1 000 / 10 000 draws.

    'Seeing' = the first token of a draw is the first token of the solution (M3). It says the solution
    is REACHABLE by sampling, not that the model answers it: with thousands of draws the solution is
    one answer among thousands and nobody knows which one is right unless the solution is known."""
    sel = cells[(~cells["is_greedy"]) & np.isclose(cells["temperature"], PURE_SAMPLING[0])
                & np.isclose(cells["top_p"], PURE_SAMPLING[1])]
    out = sel[["model", "category", "prompt_id", "multi_token", "p", "k"]].rename(columns={"k": "hits_in_100_observed"})
    for b in budgets:
        out[f"P_ge1_in_{b}"] = p_at_least_one(out["p"], b)
    out["n95"] = np.where(out["p"] > 0, np.ceil(np.log(1 - CONFIDENCE) / np.log1p(-np.minimum(out["p"], 1 - 1e-16))), np.nan)
    out.loc[out["p"] >= 1, "n95"] = 1
    return out.sort_values(["model", "category", "p"], ascending=[True, True, False]).reset_index(drop=True)


def budget_curve_summary(items_table: pd.DataFrame, ks=K_GRID) -> pd.DataFrame:
    """Per model and category: expected number of items with at least one hit in k draws
    (sum of 1-(1-p)^k), its standard deviation (items are independent Bernoullis), and the ceiling
    (items with p > 0: what no budget can exceed under these settings)."""
    rows = []
    for (model, cat), d in items_table.groupby(["model", "category"], sort=False):
        row = {"model": model, "category": cat, "items": len(d), "ceiling_items_with_p_gt_0": int((d["p"] > 0).sum())}
        for k in ks:
            q = p_at_least_one(d["p"], k)
            row[f"E_items_k={k}"] = float(q.sum())
        q100 = p_at_least_one(d["p"], 100)
        row["sd_k=100"] = float(np.sqrt((q100 * (1 - q100)).sum()))
        row["observed_k=100"] = int((d["hits_in_100_observed"] > 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)
