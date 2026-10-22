"""Step 5 - PHASE 4, test on ONE item: does the production machinery work, and how long does it take?

Nothing here is a result of the study. It answers engineering questions before hours of compute are
committed (design sections 6 and 8, Phase 4):

  A  extraction: time, file size, VRAM, hook list valid, logit lens == output
  B  sampler timing on representative cells, per micro-batch size, peak VRAM -> estimate of the full run
  C  KV-cache path == full recomputation (same tokens, logits within tolerance)          [new, guards the speed-up]
  D  C9  batch-layout sensitivity: same cell twice / other micro-batch -> how many rows are identical
  E  C8  sampler vs analytic first-token distribution (10 000 draws): binomial coverage + no draw outside the nucleus
  F  C3  (--c3, Gemma only) SAE on the STORED activations vs SAE inside a separate live forward pass

Usage (project root, venv active, GPU free):
    python scripts/05_phase4_one_item.py --model gpt2-xl
    python scripts/05_phase4_one_item.py --model gemma-2-2b --c3
    python scripts/05_phase4_one_item.py --model gpt2-large          # any model listed in sampling.micro_batch
    python scripts/05_phase4_one_item.py --model gemma-2-2b --item guillo_05 --keep

Output goes to outputs/phase4_test/<model>/ (never to the production folders) and a report.json.
Run the test folder from scratch by default (--keep reuses an existing extraction).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from guillomi.checkpoint import ProgressTracker
from guillomi.extraction import build_hook_list
from guillomi.generation import BatchedSampler
from guillomi.items import load_items
from guillomi.pipeline import ItemRunner
from guillomi.prompts import load_variants
from guillomi.sampling import GridCell, make_generators, sample_rows, transform_logits
from guillomi.seed_manager import SeedManager
from guillomi.storage import activation_path, run_metadata

# Cells chosen to cover the cost range: greedy, sharp nucleus, medium, wide, and the widest possible.
TIMING_CELLS = [GridCell(0.0, None, 1), GridCell(0.1, 0.1, 100), GridCell(0.7, 0.5, 100),
                GridCell(1.0, 0.9, 100), GridCell(1.5, 1.0, 100)]


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timed(fn, device: str):
    sync(device)
    t = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def c8_coverage(probs: torch.Tensor, n: int, seeds: list[int], device: str, top: int = 30) -> dict:
    """Draw n first tokens with the production sampling function and compare with the analytic distribution."""
    p = probs.double()
    counts = torch.zeros_like(p)
    for a in range(0, n, 1000):
        gens = make_generators(seeds[a:a + 1000], device)
        draws = sample_rows(p.expand(len(gens), -1), gens)
        counts += torch.bincount(draws, minlength=p.numel()).double()
    outside = int(counts[p == 0].sum())
    idx = torch.topk(p, min(top, int((p > 0).sum()))).indices
    covered = 0
    for i in idx.tolist():
        if float(p[i]) >= 1 - 1e-12:
            covered += int(counts[i] == n)  # a certain token: Wilson's interval is not meaningful at the boundary
            continue
        lo, hi = wilson(int(counts[i]), n)
        covered += int(lo <= float(p[i]) <= hi)
    return {"n_draws": n, "tokens_checked": len(idx), "covered_by_wilson95": covered,
            "coverage": covered / len(idx), "draws_outside_nucleus": outside}


def c3_real(model, h5_file: Path, cfg: dict, device: str) -> dict:
    """SAE features from the activations STORED by the extraction pass vs the same SAE applied inside a
    different, live forward pass. The first stage only proved that a copy of a tensor equals itself."""
    from sae_lens import SAE

    layer = cfg["sae"]["layer"]
    tokens = None
    with h5py.File(h5_file, "r") as f:
        tokens = torch.from_numpy(f["tokens"][:].astype(np.int64))[None].to(device)
        stored = {}
        for label in ("resid", "attn"):
            stored[label] = torch.from_numpy(f[cfg["sae"]["entries"][label]["hook"]][:]).to(device)
    result = {}
    for label in ("resid", "attn"):
        e = cfg["sae"]["entries"][label]
        out = SAE.from_pretrained(release=e["release"], sae_id=e["sae_id"], device=device)
        sae = out[0] if isinstance(out, tuple) else out
        live = {}

        def hook(act, hook):  # noqa: ARG001
            with torch.no_grad():
                live["f"] = sae.encode(act).float()
            return act

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(e["hook"], hook)])
            offline = sae.encode(stored[label]).float()
        diff = (live["f"][0] - offline).abs()
        peak = float(live["f"].abs().max().clamp(min=1e-12))
        result[label] = {"max_abs_diff": float(diff.max()), "max_rel_to_peak": float(diff.max()) / peak,
                         "same_active_set": bool(((live["f"][0] > 0) == (offline > 0)).all()),
                         "n_features_active_live": int((live["f"][0] > 0).sum())}
        del sae
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("config/study2.yaml"))
    ap.add_argument("--model", default="gpt2-xl", help="any model with an entry in config sampling.micro_batch")
    ap.add_argument("--item", default="guillo_01")
    ap.add_argument("--category", default="guillotine")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("outputs/phase4_test"))
    ap.add_argument("--micro-batch", type=int, default=None, help="default: config sampling.micro_batch[model]")
    ap.add_argument("--sweep-micro-batch", type=int, nargs="*", default=[25, 50, 100])
    ap.add_argument("--c8-draws", type=int, default=10000)
    ap.add_argument("--c3", action="store_true", help="Gemma only: SAE offline vs live (downloads 2 SAEs if not cached)")
    ap.add_argument("--keep", action="store_true", help="do not delete the previous test output")
    args = ap.parse_args()

    from transformer_lens import HookedTransformer

    cfg = yaml.safe_load((args.root / args.config).read_text(encoding="utf-8"))
    variants = load_variants(args.root / cfg["prompt"]["variants_file"])
    demos_all = load_items(args.root / cfg["prompt"]["demonstrations_file"])
    order = cfg["prompt"]["demonstrations_order"]
    demos = [next(d for d in demos_all if d["demo_id"] == i) for i in order]
    items = {it["prompt_id"]: it for it in load_items(args.root / cfg["items"]["files"][args.category])}
    item = items[args.item]
    if args.model not in cfg["sampling"]["micro_batch"]:
        raise SystemExit(f"{args.model} has no entry in sampling.micro_batch of {args.config}: add one (provisional value) first.")
    micro = args.micro_batch or cfg["sampling"]["micro_batch"][args.model]

    out_root = args.root / args.out / args.model
    if out_root.exists() and not args.keep:
        shutil.rmtree(out_root)  # test output only; production folders are never touched by this script
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"##### {args.model}: loading float32 on {args.device}   item {args.item} ({item['solution']})   micro-batch {micro}")
    model = HookedTransformer.from_pretrained(args.model, device=args.device, dtype=torch.float32)
    model.eval()
    device = args.device
    report: dict = {"model": args.model, "item": args.item, "micro_batch": micro}
    hooks = build_hook_list(model, cfg["extraction"])
    meta = run_metadata(args.root, cfg["seed_master"], device, "float32")
    runner = ItemRunner(model, args.model, cfg, variants, demos, out_root, SeedManager(cfg["seed_master"]),
                        ProgressTracker(out_root / "checkpoints", "test"), hooks, meta, micro)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------ A. extraction
    print("\n=== A. Extraction ===")
    (h5_file, info), t_ext = timed(lambda: runner.ensure_extraction(item, args.category), device)
    size_mb = h5_file.stat().st_size / 1e6
    print(f"  hooks stored: {len(hooks)}   prompt tokens: {info.get('n_prompt_tokens')}   forward {info.get('forward_s', 0):.2f}s   "
          f"write {info.get('write_s', 0):.2f}s   total {t_ext:.2f}s   file {size_mb:.0f} MB   lens==output: {info.get('lens_matches_output')}")
    report["A_extraction"] = {**info, "total_s": t_ext, "file_mb": size_mb, "n_hooks": len(hooks)}
    tokens, logits, first_id = runner.load_item_state(h5_file)
    runner.sampler.start_item(tokens, logits)

    # ------------------------------------------------------------------ B. timing
    print("\n=== B. Sampler timing (one cell = 100 rows, 5 new tokens) ===")
    timing = {}
    for cell in TIMING_CELLS:
        _, dt = timed(lambda c=cell: runner.generate_cell(args.category, args.item, c, first_id), device)
        timing[f"T={cell.temperature}|p={cell.top_p}"] = dt
        print(f"  T={cell.temperature:<4} top_p={str(cell.top_p):<5} {dt:6.2f} s")
    sampled = [v for k, v in timing.items() if not k.startswith("T=0.0")]
    per_cell = float(np.mean(sampled))
    item_s = per_cell * 150 + timing["T=0.0|p=None"]
    print(f"  mean sampled cell {per_cell:.2f}s -> one item ~ {item_s/60:.1f} min (150 cells + greedy); "
          f"60 items ~ {item_s*60/3600:.1f} h per model (+ extraction ~{t_ext:.0f} min for 60 items)")
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else float("nan")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.startswith("cuda") else float("nan")
    print(f"  peak VRAM so far: {peak_gb:.1f} GB of {total_gb:.1f} GB on the card")
    if peak_gb > 0.95 * total_gb:
        print("  WARNING: peak above ~95% of the card. On Windows the driver may spill to system memory (slow, and "
              "timings are then not representative): use a smaller micro-batch.")
    report["B_timing"] = {"cell_seconds": timing, "mean_sampled_cell_s": per_cell, "item_estimate_s": item_s,
                          "run_estimate_h_60_items": item_s * 60 / 3600, "peak_vram_gb": peak_gb}
    heavy = GridCell(1.5, 1.0, 100)
    sweep = {}
    for mb in args.sweep_micro_batch:
        s = BatchedSampler(model, cfg["sampling"]["max_new_tokens"], mb, "kv")
        s.start_item(tokens, logits)
        seeds = runner.cell_seeds(args.category, args.item, heavy)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        _, dt = timed(lambda: s.sample_cell(heavy, seeds), device)
        pk = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else float("nan")
        sweep[mb] = {"seconds": dt, "peak_vram_gb": pk}
        print(f"  micro-batch {mb:3d}: {dt:6.2f} s   peak VRAM {pk:.1f} GB   (widest cell, T=1.5 top_p=1.0)")
        del s
    report["B_micro_batch_sweep"] = sweep

    # ------------------------------------------------------------------ C. KV cache == full recomputation
    print("\n=== C. KV-cache path vs full recomputation (8 rows) ===")
    cell = GridCell(1.0, 0.9, 8)
    seeds = runner.cell_seeds(args.category, args.item, GridCell(1.0, 0.9, 100))[:8]
    kv = BatchedSampler(model, cfg["sampling"]["max_new_tokens"], 8, "kv")
    full = BatchedSampler(model, cfg["sampling"]["max_new_tokens"], 8, "full")
    for s in (kv, full):
        s.start_item(tokens, logits)
    tk, _, lk = kv.sample_cell(cell, seeds, True)
    tf, _, lf = full.sample_cell(cell, seeds, True)
    same = int((tk == tf).all(axis=1).sum())
    maxdiff = max(float((a - b).abs().max()) for a, b in zip(lk, lf))
    print(f"  identical rows: {same}/8   max |logit difference|: {maxdiff:.2e}")
    report["C_kv_equivalence"] = {"identical_rows": same, "of": 8, "max_abs_logit_diff": maxdiff}
    del kv, full

    # ------------------------------------------------------------------ D. C9
    print("\n=== D. C9 - batch-layout sensitivity (cell T=1.0, top_p=0.9, 100 rows) ===")
    cell100 = GridCell(1.0, 0.9, 100)
    seeds100 = runner.cell_seeds(args.category, args.item, cell100)
    base = BatchedSampler(model, cfg["sampling"]["max_new_tokens"], micro, "kv")
    base.start_item(tokens, logits)
    t_a, _ = base.sample_cell(cell100, seeds100)
    t_b, _ = base.sample_cell(cell100, seeds100)
    same_cfg = int((t_a == t_b).all(axis=1).sum())
    print(f"  same configuration twice: {same_cfg}/100 identical rows")
    c9 = {"same_configuration": same_cfg}
    for mb in sorted({25, 50, 100} - {micro}):
        other = BatchedSampler(model, cfg["sampling"]["max_new_tokens"], mb, "kv")
        other.start_item(tokens, logits)
        t_c, _ = other.sample_cell(cell100, seeds100)
        n_same = int((t_a == t_c).all(axis=1).sum())
        print(f"  micro-batch {micro} vs {mb}: {n_same}/100 identical rows")
        c9[f"micro_{micro}_vs_{mb}"] = n_same
        del other
    report["D_C9"] = c9

    # ------------------------------------------------------------------ E. C8
    print(f"\n=== E. C8 - sampler vs analytic first-token distribution ({args.c8_draws} draws) ===")
    sm = SeedManager(cfg["seed_master"])
    c8 = {}
    for T, p in [(1.0, 0.9), (0.7, 0.5), (1.5, 1.0)]:
        probs = transform_logits(logits, T, p)
        seeds_c8 = [sm.get_seed(args.model, "c8", args.item, T, p, i) for i in range(args.c8_draws)]
        r = c8_coverage(probs, args.c8_draws, seeds_c8, device)
        sol_p = float(probs[first_id])
        print(f"  T={T} top_p={p}: coverage {r['covered_by_wilson95']}/{r['tokens_checked']} ({r['coverage']:.0%}), "
              f"draws outside nucleus: {r['draws_outside_nucleus']}, analytic p(solution first token) = {sol_p:.4f}")
        c8[f"T={T}|p={p}"] = {**r, "p_solution": sol_p}
    report["E_C8"] = c8

    # ------------------------------------------------------------------ F. C3
    if args.c3:
        print("\n=== F. C3 - SAE on stored activations vs SAE in a live forward pass ===")
        if args.model != "gemma-2-2b":
            print("  skipped: SAEs exist only for Gemma")
        else:
            r = c3_real(model, h5_file, cfg, device)
            for k, v in r.items():
                print(f"  {k:6s} max|diff| {v['max_abs_diff']:.3e}  rel. to peak {v['max_rel_to_peak']:.3e}  same active set: {v['same_active_set']}")
            report["F_C3"] = r

    (out_root / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out_root / 'report.json'}")


if __name__ == "__main__":
    main()
