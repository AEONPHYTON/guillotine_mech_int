"""What did each model actually answer? Readable summaries of the generated text.

The Parquet files hold 15 001 generations per (model, item): at most 5 tokens each, almost always
"<word>\\n\\nClues..." because the few-shot prompt ends right after "Answer:" and the demonstrations
are separated by a blank line. The ANSWER is therefore the first line of the text.

Why first line and not first token: the first token is what M3 measures, and for multi-token
solutions (e.g. "petrichor") it is only a fragment. The first line is the whole word the model
committed to, so the frequency of the solution measured here covers multi-token items too. It can
be lower than M3 (the model may produce the right first token and then continue with something
else, e.g. "chair, chair, chair" is NOT counted as the answer "chair"): that gap is information,
not an error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NEWLINE_FIRST = "<a capo>"   # the model's first token was a line break: there is no answer text
TEXT_COLUMNS = ["model_id", "category", "prompt_id", "temperature", "top_p", "generated_text"]


def extract_answer(texts: pd.Series) -> pd.Series:
    """First line of the generated text, surrounding blanks removed.

    Only spaces and tabs are stripped on the left: stripping newlines too would turn a generation that
    starts with a line break into whatever follows it (typically 'Clues'), which is not an answer."""
    first = texts.str.lstrip(" \t").str.split("\n", n=1).str[0].str.strip()
    return first.mask(first == "", NEWLINE_FIRST)


def _norm(s: str) -> str:
    return s.strip().lower()


def summarize_item_answers(path: Path | str, solution: str, k: int = 5) -> tuple[pd.DataFrame, dict]:
    """One Parquet file -> (top-k answers per temperature and scope, item profile).

    Scopes: 'greedy' (T = 0, one row), 'top_p=1.0' (100 draws per temperature: sampling from the model
    distribution, no truncation) and 'all_top_p' (the 10 top_p values pooled: 1 000 draws per
    temperature, truncated and untruncated mixed, so shares there describe the grid, not a setting)."""
    df = pd.read_parquet(path, columns=TEXT_COLUMNS)
    df["top_p"] = df["top_p"].astype("float64")
    df["answer"] = extract_answer(df["generated_text"])
    model, category, pid = df["model_id"].iloc[0], df["category"].iloc[0], df["prompt_id"].iloc[0]
    greedy, sampled = df[df["temperature"] == 0], df[df["temperature"] > 0]

    rows = []

    def add(scope, temperature, part):
        counts = part["answer"].value_counts().head(k)
        for rank, (answer, n) in enumerate(counts.items(), start=1):
            rows.append({"model": model, "category": category, "prompt_id": pid, "temperature": temperature,
                         "scope": scope, "rank": rank, "answer": answer, "n": int(n), "total": len(part)})

    add("greedy", 0.0, greedy)
    for t, part in sampled.groupby("temperature"):
        add("all_top_p", t, part)
        add("top_p=1.0", t, part[np.isclose(part["top_p"], 1.0)])

    sol = _norm(solution)
    is_sol = sampled["answer"].map(_norm) == sol
    pure = sampled[np.isclose(sampled["temperature"], 1.0) & np.isclose(sampled["top_p"], 1.0)]
    counts_all = sampled["answer"].value_counts()
    sol_n = int(is_sol.sum())
    profile = {
        "model": model, "category": category, "prompt_id": pid, "solution": solution,
        "greedy_answer": greedy["answer"].iloc[0],
        "greedy_is_solution": _norm(greedy["answer"].iloc[0]) == sol,
        "solution_share_grid": sol_n / len(sampled),
        "solution_share_pure": float((pure["answer"].map(_norm) == sol).mean()),
        # rank among the distinct answers by frequency (1 = most frequent); NaN if never produced
        "solution_rank_grid": float((counts_all > sol_n).sum() + 1) if sol_n else np.nan,
        "top1_grid": counts_all.index[0], "top1_share_grid": float(counts_all.iloc[0] / len(sampled)),
        "distinct_answers": int(counts_all.size),
    }
    return pd.DataFrame(rows), profile


def format_top(part: pd.DataFrame, n: int = 3) -> str:
    """'building 27% · city 15% · business 6%' from rows of one (item, temperature, scope)."""
    part = part.sort_values("rank").head(n)
    return " · ".join(f"{r.answer} {100 * r.n / r.total:.0f}%" for r in part.itertuples())


def load_answers(generations_root: Path | str, models: list[str], solutions: dict[str, str],
                 strict: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(generations_root)
    longs, profiles = [], []
    for model in models:
        files = sorted((root / model / "C_fewshot").glob("*/*.parquet"))
        if strict and len(files) != len(solutions):
            raise ValueError(f"{model}: found {len(files)} parquet files, expected {len(solutions)}")
        for f in files:
            pid = f.stem
            long, prof = summarize_item_answers(f, solutions[pid])
            longs.append(long)
            profiles.append(prof)
    return pd.concat(longs, ignore_index=True), pd.DataFrame(profiles)


def _top_text(long: pd.DataFrame, item: str, scope: str, temperature: float, n: int = 3) -> str:
    part = long[(long["prompt_id"] == item) & (long["scope"] == scope) & np.isclose(long["temperature"], temperature)]
    return format_top(part, n)


def _grid_top_text(long: pd.DataFrame, item: str, n: int = 3) -> str:
    """Top answers over the whole grid, from the per-temperature top-k rows.

    Summing the top-k of each temperature misses an answer that is never in a temperature's top-k but
    adds up over many (rare). With k = 5 and 15 temperatures this undercounts only the long tail, so
    the leading answers shown here are exact in practice; the exact whole-grid top-1 is in the profile."""
    part = long[(long["prompt_id"] == item) & (long["scope"] == "all_top_p")]
    total = part[part["rank"] == 1]["total"].sum()
    top = part.groupby("answer")["n"].sum().nlargest(n)
    return " · ".join(f"{a} {100 * c / total:.0f}%" for a, c in top.items())


def model_sheet(long_m: pd.DataFrame, profile_m: pd.DataFrame, temps_shown=(0.5, 1.0, 1.5)) -> pd.DataFrame:
    """One row per item for one model: solution, greedy answer, top-3 at some temperatures, whole grid."""
    rows = []
    for r in profile_m.sort_values(["category", "prompt_id"]).itertuples():
        item = long_m[long_m["prompt_id"] == r.prompt_id]
        row = {"categoria": r.category, "item": r.prompt_id, "soluzione": r.solution, "greedy": r.greedy_answer,
               "% soluzione (intera griglia)": round(100 * r.solution_share_grid, 2)}
        for t in temps_shown:
            row[f"T={t:g}, top_p=1 (top 3)"] = _top_text(item, r.prompt_id, "top_p=1.0", t)
        row["intera griglia (top 3)"] = _grid_top_text(item, r.prompt_id)
        rows.append(row)
    return pd.DataFrame(rows)


def per_temperature_sheet(long_m: pd.DataFrame, profile_m: pd.DataFrame) -> pd.DataFrame:
    """Item x temperature: the most frequent answer at top_p = 1 (100 draws) at every temperature."""
    temps = sorted(long_m.loc[long_m["scope"] == "top_p=1.0", "temperature"].unique())
    pm = profile_m.sort_values(["category", "prompt_id"])
    out = pd.DataFrame({"item": pm["prompt_id"].values, "soluzione": pm["solution"].values})
    for t in temps:
        out[f"T={t:g}"] = [_top_text(long_m, i, "top_p=1.0", t, 1) for i in out["item"]]
    return out
