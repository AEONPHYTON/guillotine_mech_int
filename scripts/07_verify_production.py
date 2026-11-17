"""Step 7 - verify the production outputs of PHASE 5 (generations + activations), model by model.

Why this script exists: the production run writes ~4.5 million generations and ~300 HDF5 files over
many hours. "It finished without errors" is not the same as "every file is complete, consistent
with its siblings and with the configuration". This script answers that question from the files
alone, so it can be re-run at any time (also months later, before an analysis) and it does not
touch the GPU.

What it checks (a problem = a line in the final list and exit code 1):
  files        60 items per model, no leftover `.tmp` / `.parts`, tracker == files, summary json ok
  hdf5         `complete` flag, attributes, every declared hook present with the right position axis,
               finite logits, solution groups, prompt text == the prompt the configuration renders now
  parquet      15 001 rows per item, exact grid (T x top_p x 100 iterations), unique run_id,
               5 tokens per row, checksum recomputed, first token consistent with the item
  cross-file   greedy first token == argmax of the STORED logits; p(solution) at T=1, top_p=1 ==
               softmax of the stored logits; seeds unique inside the model and across all models
  meta         one code version per model, micro_batch / max_new_tokens as in the configuration
  info         (not a failure) sampler vs analytic first-token probability at production scale

Usage (project root, venv active; no GPU needed):
    python scripts/07_verify_production.py
    python scripts/07_verify_production.py --models gemma-2-2b --deep     # also scans every dataset for NaN/inf
    python scripts/07_verify_production.py --out-dir outputs_rehearsal

`--deep` reads every activation file completely (~60 GB over the 5 models): minutes to tens of
minutes depending on the disk. The default reads only metadata and the small arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from guillomi.items import load_items
from guillomi.prompts import load_variants, render_prompt
from guillomi.sampling import build_grid
from guillomi.solution_variants import SOLUTION_VARIANTS
from guillomi.storage import activation_path, final_generation_path, generation_dir, item_key

DEFAULT_MODELS = ["gpt2-small", "gpt2-medium", "gpt2-large", "gpt2-xl", "gemma-2-2b"]
EXPECTED_COLUMNS = {"run_id", "model_id", "variant", "category", "prompt_id", "temperature", "top_p", "top_k",
                    "iteration", "seed", "generated_text", "token_ids", "first_token_id", "entropy_cell",
                    "p_first_token_solution", "first_token_is_solution", "content_checksum"}
POSITION_FIRST_SUFFIXES = ("hook_resid_post", "hook_attn_out", "hook_mlp_out")


class Problems:
    """Collects problems with enough context to find the file; never raises, so one bad file does
    not hide the others."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, where: str, what: str) -> None:
        self.lines.append(f"{where}: {what}")

    def __len__(self) -> int:
        return len(self.lines)


def cell_key(temperature: float, top_p) -> tuple[float, float]:
    # -1.0 stands for "no nucleus" (the greedy cell); rounding makes 0.1 + 0.2-style float noise irrelevant.
    return round(float(temperature), 1), -1.0 if top_p is None or pd.isna(top_p) else round(float(top_p), 1)


# ----------------------------------------------------------------------------- HDF5
def check_h5(path: Path, model: str, variant: str, category: str, item: dict, expected_prompt: str,
             primary: str, deep: bool, problems: Problems) -> dict | None:
    """Returns what the cross-file checks need (stored logits, first token of the solution) or None."""
    where = f"{model}/{path.name}"
    if not path.exists():
        problems.add(where, "activation file missing")
        return None
    try:
        f = h5py.File(path, "r")
    except Exception as exc:  # unreadable = truncated or corrupt
        problems.add(where, f"cannot be opened ({exc})")
        return None
    with f:
        if not bool(f.attrs.get("complete", False)):
            problems.add(where, "attribute `complete` is not True")
        for key, want in (("model", model), ("variant", variant), ("category", category), ("prompt_id", item["prompt_id"]),
                          ("solution", item["solution"])):
            got = f.attrs.get(key)
            got = got.decode() if isinstance(got, bytes) else got
            if got != want:
                problems.add(where, f"attribute {key}={got!r}, expected {want!r}")
        # The prompt stored with the activations must be the one the configuration renders today:
        # otherwise a later edit of the prompt files would silently disagree with the data.
        stored_prompt = f.attrs.get("prompt_text")
        stored_prompt = stored_prompt.decode() if isinstance(stored_prompt, bytes) else stored_prompt
        if stored_prompt != expected_prompt:
            problems.add(where, "stored prompt_text differs from the prompt rendered by the current configuration")
        if not bool(f.attrs.get("lens_matches_output", False)):
            problems.add(where, "logit lens at the last layer does not match the model output")

        n_prompt = int(f.attrs["n_prompt_tokens"])
        n_layers = int(f.attrs["n_layers"])
        hooks = [h.decode() if isinstance(h, bytes) else h for h in f.attrs["hook_names"]]
        missing = [h for h in hooks if h not in f]
        if missing:
            problems.add(where, f"{len(missing)} declared hooks missing, e.g. {missing[:3]}")
        if "tokens" not in f or f["tokens"].shape != (n_prompt,):
            problems.add(where, "`tokens` missing or with the wrong shape")
        for h in hooks:
            if h in f and h.endswith(POSITION_FIRST_SUFFIXES) and f[h].shape[0] != n_prompt:
                problems.add(where, f"{h} has shape {f[h].shape}, first axis should be {n_prompt} prompt positions")
                break
        if "logits_last" not in f:
            problems.add(where, "`logits_last` missing")
            return None
        logits = f["logits_last"][:]
        if logits.ndim != 1 or not np.isfinite(logits).all():
            problems.add(where, "`logits_last` is not a finite vector")
        if "solution" not in f:
            problems.add(where, "`solution` group missing")
            return None
        if set(f["solution"].keys()) != set(SOLUTION_VARIANTS):
            problems.add(where, f"solution variants {sorted(f['solution'].keys())}")
        for v, g in f["solution"].items():
            if "lens_rank_first_token" not in g or g["lens_rank_first_token"].shape != (n_layers,):
                problems.add(where, f"solution/{v}: lens ranks missing or not one per layer")
        if primary not in f["solution"]:
            return None
        first_id = int(f["solution"][primary].attrs["token_ids"][0])
        if deep:
            for h in hooks:
                if h not in f:
                    continue
                ds = f[h]
                step = max(1, ds.shape[0] // 8)
                for i in range(0, ds.shape[0], step):
                    if not np.isfinite(ds[i:i + step]).all():
                        problems.add(where, f"{h} contains NaN/inf")
                        break
        return {"logits": logits, "first_id": first_id}


# ----------------------------------------------------------------------------- Parquet
def check_parquet(path: Path, model: str, variant: str, category: str, item: dict, expected_cells: dict,
                  total_rows: int, max_new_tokens: int, h5: dict | None, problems: Problems) -> tuple[np.ndarray | None, list]:
    """Returns the seeds of the file and the (k, n, p) of every T>0, top_p=1 cell for the info statistic."""
    where = f"{model}/{path.name}"
    if not path.exists():
        problems.add(where, "generation file missing")
        return None, []
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        problems.add(where, f"cannot be read ({exc})")
        return None, []
    if set(df.columns) != EXPECTED_COLUMNS:
        problems.add(where, f"columns differ: extra {sorted(set(df.columns) - EXPECTED_COLUMNS)}, "
                            f"missing {sorted(EXPECTED_COLUMNS - set(df.columns))}")
        return None, []
    if len(df) != total_rows:
        problems.add(where, f"{len(df)} rows, expected {total_rows}")
    if df["run_id"].duplicated().any():
        problems.add(where, "duplicated run_id")
    for col, want in (("model_id", model), ("variant", variant), ("category", category), ("prompt_id", item["prompt_id"])):
        if not (df[col] == want).all():
            problems.add(where, f"column {col} is not constant {want!r}")
    if df[["seed", "generated_text", "token_ids", "first_token_id", "entropy_cell", "p_first_token_solution"]].isna().any().any():
        problems.add(where, "null values in a column that must be filled")

    # Exact grid: every (T, top_p) cell exists with exactly its number of iterations 0..n-1.
    top_p = df["top_p"].astype("float64")
    keys = list(zip(df["temperature"].round(1), top_p.round(1).fillna(-1.0)))
    counts = Counter(keys)
    if dict(counts) != expected_cells:
        extra = set(counts) - set(expected_cells)
        absent = set(expected_cells) - set(counts)
        wrong = [k for k in counts if k in expected_cells and counts[k] != expected_cells[k]]
        problems.add(where, f"grid differs: {len(extra)} unexpected cells, {len(absent)} absent, {len(wrong)} with a wrong size")
    it_ok = df.groupby([df["temperature"].round(1), top_p.round(1).fillna(-1.0)])["iteration"].agg(["min", "max", "nunique", "size"])
    if not ((it_ok["min"] == 0) & (it_ok["max"] == it_ok["size"] - 1) & (it_ok["nunique"] == it_ok["size"])).all():
        problems.add(where, "iteration numbers are not 0..n-1 inside every cell")

    # Tokens, first-token columns, checksum.
    tok = np.stack([np.asarray(t, dtype=np.int64) for t in df["token_ids"]])
    if tok.shape[1] != max_new_tokens:
        problems.add(where, f"{tok.shape[1]} generated tokens per row, expected {max_new_tokens}")
    if tok.min() < 0:
        problems.add(where, "negative token id")
    if not (df["first_token_id"].to_numpy() == tok[:, 0]).all():
        problems.add(where, "first_token_id differs from token_ids[0]")
    sums = [hashlib.blake2b(f"{r}|{[int(x) for x in t]}|{x}".encode("utf-8"), digest_size=8).hexdigest()
            for r, t, x in zip(df["run_id"], tok, df["generated_text"])]
    if sums != df["content_checksum"].tolist():
        problems.add(where, f"content_checksum differs from the recomputed value in {sum(a != b for a, b in zip(sums, df['content_checksum']))} rows")
    if not np.isfinite(df["entropy_cell"]).all():
        problems.add(where, "non finite entropy_cell")

    seeds = df["seed"].to_numpy(dtype=np.uint64)
    if len(np.unique(seeds)) != len(seeds):
        problems.add(where, "duplicated seeds inside the file")

    cells_info: list = []
    if h5 is not None:
        first_id, logits = h5["first_id"], h5["logits"]
        if tok.max() >= logits.shape[0]:
            problems.add(where, "token id outside the vocabulary of the stored logits")
        if not ((df["first_token_id"].to_numpy() == first_id) == df["first_token_is_solution"].to_numpy()).all():
            problems.add(where, "first_token_is_solution inconsistent with the solution's first token in the HDF5 file")
        greedy = df[(df["temperature"] == 0.0)]
        if len(greedy) != 1 or int(greedy["first_token_id"].iloc[0]) != int(np.argmax(logits)):
            problems.add(where, "greedy first token is not the argmax of the stored logits")
        # At T=1 and top_p=1 the sampler's distribution of the first token IS softmax(stored logits).
        z = logits.astype(np.float64)
        p = np.exp(z - z.max())
        p /= p.sum()
        c = df[(df["temperature"].round(1) == 1.0) & (top_p.round(1) == 1.0)]
        if len(c) and not np.allclose(c["p_first_token_solution"].to_numpy(), p[first_id], rtol=1e-4, atol=1e-9):
            problems.add(where, f"p_first_token_solution at T=1,top_p=1 is {c['p_first_token_solution'].iloc[0]:.6g}, "
                                f"softmax of the stored logits gives {p[first_id]:.6g}")
        # Information only: per-cell empirical frequency of the solution as first token vs analytic probability.
        for (t, tp), g in df.groupby([df["temperature"].round(1), top_p.round(1).fillna(-1.0)]):
            if t > 0 and tp == 1.0:
                cells_info.append((int(g["first_token_is_solution"].sum()), len(g), float(g["p_first_token_solution"].iloc[0])))
    return seeds, cells_info


# ----------------------------------------------------------------------------- per model
def verify_model(model: str, cfg: dict, root: Path, out: Path, items_by_cat: dict, expected_prompts: dict,
                 expected_cells: dict, total_rows: int, deep: bool, problems: Problems, verbose: bool) -> tuple[dict, list]:
    variant = cfg["prompt"]["selected"]
    primary = cfg["solution_tokens"]["primary_variant"]
    samp = cfg["sampling"]
    summary: dict = {"model": model, "items_ok": 0, "git_hashes": set(), "git_dirty": set(), "micro_batch": set()}
    all_seeds: list[np.ndarray] = []
    cells_info: list = []

    for category, items in items_by_cat.items():
        for item in items:
            pid = item["prompt_id"]
            h5 = check_h5(activation_path(out, model, variant, pid), model, variant, category, item,
                          expected_prompts[pid], primary, deep, problems)
            gen_dir = generation_dir(out, model, variant, category)
            n_before = len(problems)
            seeds, info = check_parquet(final_generation_path(gen_dir, pid), model, variant, category, item,
                                        expected_cells, total_rows, samp["max_new_tokens"], h5, problems)
            if seeds is not None:
                all_seeds.append(seeds)
            cells_info += info
            meta_path = gen_dir / f"{pid}.meta.json"
            if not meta_path.exists():
                problems.add(f"{model}/{pid}", "meta.json missing")
            else:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                s = meta["settings"]
                summary["git_hashes"].add(meta["run"]["git_hash"])
                summary["git_dirty"].add(bool(meta["run"]["git_dirty"]))
                summary["micro_batch"].add(s["micro_batch"])
                if s["max_new_tokens"] != samp["max_new_tokens"] or s["n_iterations"] != samp["n_iterations"] or s["sampler_mode"] != "kv":
                    problems.add(f"{model}/{pid}", f"meta settings differ from the configuration: {s}")
                if s["micro_batch"] != samp["micro_batch"].get(model):
                    problems.add(f"{model}/{pid}", f"micro_batch {s['micro_batch']} differs from the configuration")
            if len(problems) == n_before and h5 is not None:
                summary["items_ok"] += 1
            if verbose:
                print(f"  {model} {pid}: {'ok' if len(problems) == n_before else 'PROBLEMS'}")

    # Leftovers of interrupted writes.
    for sub in ("activations", "generations"):
        base = out / sub / model
        if base.exists():
            left = [p for p in base.rglob("*") if p.name.endswith(".tmp") or p.name.endswith(".parts")]
            if left:
                problems.add(model, f"{len(left)} leftover temporary files/folders under {sub}, e.g. {left[0]}")

    # Tracker is an index only, but it must agree with the files.
    ck = out / "checkpoints" / f"{model}__{variant}_progress.json"
    expected_keys = {item_key(model, variant, c, it["prompt_id"]) for c, its in items_by_cat.items() for it in its}
    if not ck.exists():
        problems.add(model, "tracker file missing")
    else:
        done = set(json.loads(ck.read_text(encoding="utf-8")).get("completed_keys", []))
        if done != expected_keys:
            problems.add(model, f"tracker lists {len(done)} items, {len(expected_keys - done)} expected ones absent, {len(done - expected_keys)} unexpected")

    # Summary written by 06 at the end of the run.
    sm = out / f"production_summary_{model}.json"
    n_items = sum(len(v) for v in items_by_cat.values())
    if not sm.exists():
        problems.add(model, "production_summary json missing")
    else:
        d = json.loads(sm.read_text(encoding="utf-8"))
        if d["failed"] != 0 or d["done_now"] + d["already_complete"] != n_items:
            problems.add(model, f"production summary: done_now={d['done_now']}, already={d['already_complete']}, failed={d['failed']}")

    if len(summary["git_hashes"]) > 1:
        problems.add(model, f"files produced by different code versions: {sorted(summary['git_hashes'])}")
    summary["seeds"] = np.concatenate(all_seeds) if all_seeds else np.array([], dtype=np.uint64)
    return summary, cells_info


def binomial_info(cells_info: list) -> dict | None:
    """Information only. Exact binomial p-value of the empirical frequency of the solution token vs
    its analytic probability, over the T>0, top_p=1 cells. About 0.1% of cells below p<0.001 is
    expected by chance; many more would point to a sampler/analytic mismatch. Cells with p~0 or ~1 are
    judged exactly: any deviation there is impossible."""
    try:
        from scipy.stats import binomtest
    except Exception:
        return None
    impossible = sum(1 for k, n, p in cells_info if (p < 1e-6 and k > 0) or (p > 1 - 1e-6 and k < n))
    informative = [(k, n, p) for k, n, p in cells_info if 1e-4 < p < 1 - 1e-4]
    pv = np.array([binomtest(k, n, p).pvalue for k, n, p in informative]) if informative else np.array([])
    return {"cells": len(cells_info), "informative_cells": len(informative), "impossible_events": impossible,
            "p<0.01": int((pv < 0.01).sum()), "expected_p<0.01": round(0.01 * len(pv), 1),
            "p<0.001": int((pv < 0.001).sum()), "expected_p<0.001": round(0.001 * len(pv), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("config/study2.yaml"))
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"), help="outputs (production) or outputs_rehearsal")
    ap.add_argument("--deep", action="store_true", help="read every activation dataset completely and check for NaN/inf")
    ap.add_argument("--verbose", action="store_true", help="one line per item")
    args = ap.parse_args()

    cfg = yaml.safe_load((args.root / args.config).read_text(encoding="utf-8"))
    out = args.root / args.out_dir
    items_by_cat = {c: load_items(args.root / cfg["items"]["files"][c]) for c in cfg["items"]["categories"]}
    variants = load_variants(args.root / cfg["prompt"]["variants_file"])
    demos_all = load_items(args.root / cfg["prompt"]["demonstrations_file"])
    demos = [next(d for d in demos_all if d["demo_id"] == i) for i in cfg["prompt"]["demonstrations_order"]]
    expected_prompts = {it["prompt_id"]: render_prompt(variants, cfg["prompt"]["selected"], it["words"], demos)
                        for its in items_by_cat.values() for it in its}
    grid = build_grid(cfg["sampling"])
    expected_cells = {cell_key(c.temperature, c.top_p): c.n_iterations for c in grid}
    total_rows = sum(c.n_iterations for c in grid)
    n_items = sum(len(v) for v in items_by_cat.values())

    problems = Problems()
    seeds_by_model: dict[str, np.ndarray] = {}
    rows = []
    for model in args.models:
        print(f"\n=== {model} ({n_items} items, {total_rows} rows each{', deep scan' if args.deep else ''}) ===", flush=True)
        s, cells = verify_model(model, cfg, args.root, out, items_by_cat, expected_prompts, expected_cells, total_rows,
                                args.deep, problems, args.verbose)
        seeds_by_model[model] = s["seeds"]
        info = binomial_info(cells)
        print(f"  items without any problem: {s['items_ok']}/{n_items}   code versions: {sorted(h[:8] for h in s['git_hashes'])}"
              f"   git dirty: {sorted(s['git_dirty'])}   micro_batch: {sorted(s['micro_batch'])}")
        if info:
            print(f"  [info] sampler vs analytic first-token probability: {info}")
        rows.append({"model": model, "items_ok": s["items_ok"], "n_items": n_items, "rows": int(len(s["seeds"])),
                     "git_hashes": sorted(s["git_hashes"]), "git_dirty": sorted(s["git_dirty"]), "info": info})

    # Seeds must also be distinct ACROSS models: they are derived per key, so a collision would mean two
    # keys got the same stream (very unlikely with 64 bits, but cheap to prove).
    everything = np.concatenate([v for v in seeds_by_model.values() if len(v)]) if seeds_by_model else np.array([], dtype=np.uint64)
    if len(np.unique(everything)) != len(everything):
        problems.add("all models", "seed collision across files")
    print(f"\nTotal generations checked: {len(everything):,} (unique seeds: {len(np.unique(everything)):,})")

    report = {"models": rows, "n_problems": len(problems), "problems": problems.lines, "deep": args.deep}
    out_dir = out / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "production_verification.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for line in problems.lines[:60]:
            print("  -", line)
        if len(problems) > 60:
            print(f"  ... and {len(problems) - 60} more (see {out_dir / 'production_verification.json'})")
        return 1
    print("\nNO PROBLEMS FOUND.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
