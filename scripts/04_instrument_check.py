"""Step 4 - instrument control, independent of the study prompts and of the association task.

Why this exists
---------------
The sanitize control (solution repeated 5 times) mixes two things: whether our readout can see a
word the model is sure about (the instrument) and whether the model chooses to repeat a clue
(its behaviour: few-shot demonstrations teach "the answer is never one of the clues", so a model
that understood the task can fail the sanitize gate without any fault in the instrument; see
docs/deviazioni.md, 2026-10-22). This script isolates the instrument: 20 trivial completions
("The capital of France is" -> " Paris") where the continuation is certain, scored with the SAME
rank / logit-lens code as the pilot.

Declared BEFORE running (config/study2.yaml -> gate_h1.instrument_control): pass if the answer is
within the top-5 for >= 80% of the items whose answer is a single token in that tokenizer.
Multi-token answers are skipped and reported, never silently dropped.

Usage (project root, venv active, GPU free):
    python scripts/04_instrument_check.py
    python scripts/04_instrument_check.py --models gemma-2-2b
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import yaml

from guillomi.scoring import gate_h1


def check_model(model_name: str, items: list[dict], ic: dict, device: str, out_dir: Path, stem: str) -> dict:
    from transformer_lens import HookedTransformer

    print(f"\n##### {model_name} #####")
    model = HookedTransformer.from_pretrained(model_name, device=device, dtype=torch.float32)
    model.eval()
    tok = model.tokenizer
    last_hook = f"blocks.{model.cfg.n_layers - 1}.hook_resid_post"
    rows, skipped = [], []
    for it in items:
        ids = tok.encode(" " + it["answer"], add_special_tokens=False)
        if len(ids) != 1:
            skipped.append(it["id"])
            continue
        tokens = model.to_tokens(it["prompt"])  # BOS prepended, no trailing space: the space belongs to the answer token
        with torch.no_grad():
            logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n == last_hook)
            lens_last = model.unembed(model.ln_final(cache[last_hook][0, -1][None, None, :]))[0, 0]
        final = logits[0, -1].float()
        rank = int((final > final[ids[0]]).sum()) + 1
        lens_rank = int((lens_last > lens_last[ids[0]]).sum()) + 1  # same check as in the pilot: lens at the last layer == output
        top3 = tok.convert_ids_to_tokens(torch.topk(final, 3).indices.tolist())
        rows.append({"id": it["id"], "prompt": it["prompt"], "answer": it["answer"], "rank": rank,
                     "lens_matches_output": lens_rank == rank, "top3": " | ".join(top3)})
        print(f"  {it['id']:16s} rank {rank:4d}   top3: {top3}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"instrument_check_{stem}_{model_name.replace('/', '_')}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    gate = gate_h1([r["rank"] for r in rows], k=ic["top_k"], min_fraction=ic["min_fraction"])
    gate.update({"skipped_multi_token": skipped, "lens_matches_output_all": all(r["lens_matches_output"] for r in rows)})
    del model
    torch.cuda.empty_cache()
    return gate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("config/study2.yaml"))
    ap.add_argument("--models", nargs="+", default=["gpt2-xl", "gemma-2-2b"])
    ap.add_argument("--control-file", type=Path, default=None, help="override gate_h1.instrument_control.file")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("outputs/pilot"))
    args = ap.parse_args()

    cfg = yaml.safe_load((args.root / args.config).read_text(encoding="utf-8"))
    ic = cfg["gate_h1"]["instrument_control"]
    control_file = args.control_file or Path(ic["file"])
    stem = control_file.stem  # keeps the results of each control version side by side
    items = json.loads((args.root / control_file).read_text(encoding="utf-8"))

    results = {m: check_model(m, items, ic, args.device, args.out, stem) for m in args.models}
    print(f"\n================ INSTRUMENT CONTROL [{stem}] (top-{ic['top_k']}, threshold {ic['min_fraction']:.0%}) ================")
    for m, g in results.items():
        print(f"{m:12s} {g['n_in_top_k']}/{g['n_items']} -> {'PASS' if g['passed'] else 'FAIL'}   "
              f"lens==output: {g['lens_matches_output_all']}   skipped (multi-token): {g['skipped_multi_token']}")
    (args.out / f"instrument_check_{stem}_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
