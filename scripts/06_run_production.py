"""Step 6 - PHASE 5 production run (do NOT run before scripts/05 has passed on both models).

For every item of both categories: one extraction pass (all layers, all positions, float32) and
the full sampling grid (151 cells x 100 rows = 15 001 rows), saved block by block.

It is safe to interrupt at any moment (Ctrl-C, power cut, closing the window) and to re-launch
with the SAME command: finished items are skipped, an item that was interrupted continues from the
last saved temperature block, and nothing half-written is ever trusted (see guillomi/storage.py).
The seeds depend on the run key and not on the order of execution, so a resumed run produces the
same file as an uninterrupted one (tests/test_pipeline_resume.py).

Usage (project root, venv active, GPU free):
    python scripts/06_run_production.py --models gpt2-xl
    python scripts/06_run_production.py --models gemma-2-2b
    python scripts/06_run_production.py --models gpt2-xl --limit-items 2     # rehearsal into outputs_rehearsal/

Long single-cell run (docs/PIANO_ANALISI_M3.md, A7): same script, dedicated configuration. Its own
prompt-variant alias keeps seeds, files and tracker apart from the production run, and `output.summary_suffix`
keeps the end-of-run summary from overwriting production_summary_<model>.json:
    python scripts/06_run_production.py --config config/study2_k100000.yaml --models gpt2-small --limit-items 2 --n-iterations 2000
    python scripts/06_run_production.py --config config/study2_k100000.yaml --models gpt2-xl

tutti i modelli gpt tempo stimato 13 ore: 
python scripts/06_run_production.py --config config/study2_k100000.yaml --models gpt2-xl gpt2-large gpt2-medium gpt2-small

solo gemma tempo stimato 13 ore:
python scripts/06_run_production.py --config config/study2_k100000.yaml --models gemma-2-2b

"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
import yaml

from guillomi.checkpoint import ProgressTracker
from guillomi.extraction import build_hook_list
from guillomi.items import load_items
from guillomi.logging_setup import setup_logging
from guillomi.pipeline import ItemRunner
from guillomi.prompts import load_variants
from guillomi.seed_manager import SeedManager
from guillomi.storage import run_metadata, write_json_atomic

logger = logging.getLogger("production")


def fmt(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("config/study2.yaml"))
    ap.add_argument("--models", nargs="+", default=["gpt2-xl", "gemma-2-2b"])
    # Default = the categories of the configuration (study2.yaml lists both, so the production behaviour is unchanged;
    # the single-cell configuration lists only guillotine, so a forgotten flag cannot start 30 useless items).
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--limit-items", type=int, default=None, help="rehearsal: first N items per category, written to outputs_rehearsal/")
    ap.add_argument("--n-iterations", type=int, default=None,
                    help="rehearsal only: override sampling.n_iterations (needs --limit-items, so the shortened files go to outputs_rehearsal/)")
    args = ap.parse_args()

    cfg = yaml.safe_load((args.root / args.config).read_text(encoding="utf-8"))
    if args.n_iterations:
        if not args.limit_items:
            # A shortened run in outputs/ would be flagged as damaged by the row-count check, and redone, on the real launch.
            raise SystemExit("--n-iterations is for rehearsals: add --limit-items N. Nothing was started.")
        cfg["sampling"]["n_iterations"] = args.n_iterations
    categories = args.categories or cfg["items"]["categories"]
    out_root = args.root / ("outputs_rehearsal" if args.limit_items else "outputs")
    setup_logging(args.root / "logs", "production")
    variants = load_variants(args.root / cfg["prompt"]["variants_file"])
    demos_all = load_items(args.root / cfg["prompt"]["demonstrations_file"])
    demos = [next(d for d in demos_all if d["demo_id"] == i) for i in cfg["prompt"]["demonstrations_order"]]
    items = {c: load_items(args.root / cfg["items"]["files"][c]) for c in categories}
    if args.limit_items:
        items = {c: v[:args.limit_items] for c, v in items.items()}
    n_total = sum(len(v) for v in items.values())

    # Fail now, not hours into a chained run: every requested model needs its micro-batch declared.
    missing = [m for m in args.models if not args.micro_batch and m not in cfg["sampling"]["micro_batch"]]
    if missing:
        raise SystemExit(f"No sampling.micro_batch entry in {args.config} for: {missing}. Nothing was started.")

    from transformer_lens import HookedTransformer

    # Empty for the production run. The single-cell run sets it so its summary has its own name.
    summary_suffix = cfg.get("output", {}).get("summary_suffix", "")
    exit_code = 0
    for model_name in args.models:
        micro = args.micro_batch or cfg["sampling"]["micro_batch"][model_name]
        logger.info("##### %s: loading float32 on %s (micro-batch %d, %d items)", model_name, args.device, micro, n_total)
        model = HookedTransformer.from_pretrained(model_name, device=args.device, dtype=torch.float32)
        model.eval()
        meta = run_metadata(args.root, cfg["seed_master"], args.device, "float32")
        if args.device.startswith("cuda"):
            logger.info("Memory held by the model alone: %.1f GB of %.1f GB on the card", torch.cuda.memory_allocated() / 1e9,
                        torch.cuda.get_device_properties(0).total_memory / 1e9)
        seeds = SeedManager(cfg["seed_master"])
        tracker = ProgressTracker(out_root / "checkpoints", f"{model_name}__{cfg['prompt']['selected']}")
        runner = ItemRunner(model, model_name, cfg, variants, demos, out_root, seeds, tracker,
                            build_hook_list(model, cfg["extraction"]), meta, micro)
        done = failed = skipped = 0
        t_start = time.monotonic()
        durations: list[float] = []
        try:
            for category, cat_items in items.items():
                for item in cat_items:
                    try:
                        s = runner.process(item, category)
                    except KeyboardInterrupt:
                        raise
                    except torch.cuda.OutOfMemoryError:
                        # Every following item would fail the same way and be logged as a failure: stop,
                        # so the problem is seen immediately. Nothing is lost (see the resume rules).
                        logger.error("CUDA out of memory on %s / %s. Stopping. Close other GPU programs or lower "
                                     "sampling.micro_batch in config/study2.yaml, then launch the same command.",
                                     category, item["prompt_id"])
                        raise SystemExit(2)
                    except Exception:
                        failed += 1
                        exit_code = 1
                        logger.error("FAILED %s / %s: the item is left for the next launch.", category, item["prompt_id"], exc_info=True)
                        continue
                    if s["status"] == "skipped":
                        skipped += 1
                    else:
                        done += 1
                        durations.append(s["total_s"])
                    seen = done + skipped + failed
                    eta = (sum(durations) / len(durations)) * (n_total - seen) if durations else float("nan")
                    vram = f" | peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if args.device.startswith("cuda") else ""
                    logger.info("[%s] %d/%d items (%d done now, %d already complete, %d failed) | last %s | ETA %s%s",
                                model_name, seen, n_total, done, skipped, failed, s.get("key", "?").split("__", 3)[-1],
                                fmt(eta) if eta == eta else "n/a", vram)
        except KeyboardInterrupt:
            logger.warning("Interrupted. Everything saved so far is valid; launch the same command to continue.")
            return
        finally:
            write_json_atomic({"model": model_name, "done_now": done, "already_complete": skipped, "failed": failed,
                               "elapsed_s": time.monotonic() - t_start, "n_items": n_total, "meta": meta},
                              out_root / f"production_summary_{model_name}{summary_suffix}.json")
        seeds.verify_no_collisions()
        logger.info("[%s] finished in %s: %d new, %d already complete, %d failed.", model_name,
                    fmt(time.monotonic() - t_start), done, skipped, failed)
        del model, runner
        torch.cuda.empty_cache()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
