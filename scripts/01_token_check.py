"""Step 1 - how are the solutions tokenized, with and without leading space?

Why: after a prompt ending in "Answer:" or "=" the model predicts " word" (with a
leading space). Study 1 looked up the bare string, i.e. probably the wrong token,
and Gemma splits the space from digits ("▁" + "1" + ...). Only tokenizers are
needed here (no model weights, no GPU).

Usage (from the project root, venv active):
    python scripts/01_token_check.py
    python scripts/01_token_check.py --models gpt2 google/gemma-2-2b --out outputs/checks

Gemma is gated on Hugging Face: you must be logged in (huggingface-cli login).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from guillomi.solution_variants import SOLUTION_VARIANTS as VARIANTS  # single source of truth, shared with the pilot
CONTEXT = "Answer:"  # boundary check: the solution tokens must be a clean suffix after this context


def load_solutions(root: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for fname in ("data/guillotine.json", "data/demo_items.json"):
        path = root / fname
        if not path.exists():
            continue
        for it in json.loads(path.read_text(encoding="utf-8")):
            pid = it.get("prompt_id") or it.get("demo_id")
            if it.get("solution"):
                items.append((pid, it["solution"]))
    return items


def check_model(model_id: str, items: list[tuple[str, str]]) -> list[dict]:
    tok = AutoTokenizer.from_pretrained(model_id)
    ctx_ids = tok.encode(CONTEXT, add_special_tokens=False)
    rows = []
    for pid, sol in items:
        for vname, fn in VARIANTS.items():
            text = fn(sol)
            ids = tok.encode(text, add_special_tokens=False)
            full = tok.encode(CONTEXT + text, add_special_tokens=False)
            boundary_ok = full[: len(ctx_ids)] == ctx_ids and full[len(ctx_ids):] == ids
            rows.append({
                "model": model_id, "prompt_id": pid, "solution": sol, "variant": vname,
                "n_tokens": len(ids), "pieces": " ".join(tok.convert_ids_to_tokens(ids)),
                "boundary_consistent": boundary_ok,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gpt2", "google/gemma-2-2b"])
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("outputs/checks"))
    args = ap.parse_args()

    items = load_solutions(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} solutions loaded.")
    for model_id in args.models:
        rows = check_model(model_id, items)
        out_csv = args.out / f"token_variants_{model_id.replace('/', '_')}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        single = Counter(r["variant"] for r in rows if r["n_tokens"] == 1)
        consistent = Counter(r["variant"] for r in rows if r["boundary_consistent"])
        print(f"\n== {model_id} -> {out_csv}")
        for v in VARIANTS:
            print(f"  {v:18s} single-token: {single[v]:2d}/{len(items)}   boundary-consistent: {consistent[v]:2d}/{len(items)}")
        by_item = defaultdict(dict)
        for r in rows:
            by_item[r["prompt_id"]][r["variant"]] = r["n_tokens"]
        multi = [pid for pid, d in by_item.items() if d["space_as_written"] > 1]
        print(f"  items whose primary (as-written) variant is NOT a single token: {multi}")


if __name__ == "__main__":
    main()
