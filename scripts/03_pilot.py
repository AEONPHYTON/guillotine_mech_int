"""Step 3 - PILOT: forward passes only. Does the instrument work, and which prompt format do we keep?

Scope (design document, section 7)
----------------------------------
The pilot validates the PLUMBING and chooses the prompt format with criteria fixed in advance:
  1. gate H1 (C6): on the sanitize positive control, share of items whose solution is in the
     top-k of the final output (k and threshold from config/study2.yaml -> gate_h1);
  2. low junk mass (C7): probability of the first token falling on whitespace / digits / punctuation;
  3. single-token solutions under the primary variant (C1).
It deliberately does NOT compute accuracy on the guillotine items or any correlation with the
article-1 difficulty (decision D10): looking at the outcome while choosing the prompt would be
tuning on the result. The raw per-item rows are saved, but the summary leaves them out.

PILOT-ONLY shortcut (logged in docs/deviazioni.md): without --demo-file, the first three
guillotine items (id order) are the few-shot demonstrations and, together with their sanitize
partners, are excluded from the test set of EVERY variant. With --demo-file (the definitive,
external demonstrations) all 30 + 30 items are tested.

What is saved per (model, variant), in outputs/pilot/<model>/:
  <variant>.csv   one row per item (ranks, log-probs, emergence layers, junk mass, top-5, timing)
  <variant>.npz   last-position residual stream of EVERY layer (float32) + final logits (float32)

Usage (project root, venv active, GPU free):
    python scripts/03_pilot.py --limit 2                    # smoke test, ~1 minute
    python scripts/03_pilot.py                              # both models, 4 variants
    python scripts/03_pilot.py --models gpt2-xl --variants B_article_answer_cue C_fewshot
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from guillomi.items import load_items, split_pilot_sets
from guillomi.prompts import load_variants, render_prompt
from guillomi.solution_variants import SOLUTION_VARIANTS
from guillomi.scoring import (emergence_layer, gate_h1, junk_mass, junk_token_mask,
                              rank_of_token, sequence_logprob)

# Spellings under which the solution is looked up; the primary one is set in config/study2.yaml.
EMERGENCE_K = (1, 5, 10, 50)


def demo_name(demo: dict) -> str:
    """Pilot-only demos are dataset items (prompt_id); the definitive external ones have a demo_id."""
    return demo.get("prompt_id") or demo.get("demo_id") or "<unnamed demo>"


def git_hash(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def junk_mask_for(tokenizer, d_vocab: int, cache_path: Path) -> np.ndarray:
    """One-off pass over the vocabulary (tens of seconds for a 256k vocabulary), then cached."""
    if cache_path.exists():
        return np.load(cache_path)
    strings = []
    for i in range(d_vocab):
        try:
            strings.append(tokenizer.decode([i]))
        except Exception:
            strings.append("")  # undecodable id: treat as junk rather than crash
    mask = junk_token_mask(strings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, mask)
    return mask


def run_model(model_name: str, args, cfg: dict, variants: dict, demos: list[dict], tests: list[dict], out_root: Path):
    from transformer_lens import HookedTransformer

    device = args.device
    print(f"\n##### {model_name}: loading in float32 on {device} #####")
    model = HookedTransformer.from_pretrained(model_name, device=device, dtype=torch.float32)
    model.eval()
    tok = model.tokenizer
    n_layers = model.cfg.n_layers
    hooks = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)]
    hook_set = set(hooks)
    d_vocab = model.cfg.d_vocab
    junk = junk_mask_for(tok, d_vocab, out_root / f"junk_mask_{model_name.replace('/', '_')}.npy")
    junk_t = torch.from_numpy(junk).to(device)
    primary = cfg["solution_tokens"]["primary_variant"]
    gate_cfg = cfg["gate_h1"]
    out_dir = out_root / model_name.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for variant in args.variants:
        rows, resid_store, logits_store = [], [], []
        for item in tests:
            text = render_prompt(variants, variant, item["words"], demos)
            tokens = model.to_tokens(text)  # BOS is prepended, as the SAEs expect
            n_prompt = int(tokens.shape[1])
            sol_ids = {v: tok.encode(fn(item["solution"]), add_special_tokens=False) for v, fn in SOLUTION_VARIANTS.items()}
            first = {v: ids[0] for v, ids in sol_ids.items()}

            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n in hook_set)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            forward_ms = (time.perf_counter() - t0) * 1000

            # Final logits exactly as the model emits them (for Gemma: AFTER the logit soft-cap),
            # i.e. what the sampler will see; this is what H4 compares against.
            final = logits[0, -1].float()
            resid = torch.stack([cache[h][0, -1] for h in hooks]).float()  # [n_layers, d_model]
            with torch.no_grad():
                # Logit lens. Soft-capping is monotonic, so ranks are unaffected by skipping it here.
                lens = model.unembed(model.ln_final(resid[None]))[0]  # [n_layers, d_vocab]
            t_first = first[primary]
            layer_ranks = ((lens > lens[:, t_first:t_first + 1]).sum(dim=1) + 1).cpu().numpy()
            ranks = {v: int((final > final[t]).sum()) + 1 for v, t in first.items()}
            lens_matches_output = int(layer_ranks[-1]) == ranks[primary]  # sanity check of the lens implementation

            log_probs = torch.log_softmax(final.double(), dim=-1)
            probs = log_probs.exp()
            ids = sol_ids[primary]
            if len(ids) == 1:
                seq_lp = float(log_probs[ids[0]])
            else:
                # Teacher forcing: the logits at position (n_prompt - 1 + t) predict solution token t.
                full = torch.cat([tokens, torch.tensor([ids], device=device)], dim=1)
                with torch.no_grad():
                    full_logits = model(full)[0].float().cpu().numpy()
                seq_lp = sequence_logprob(full_logits[n_prompt - 1:n_prompt - 1 + len(ids)], ids)
            top5 = torch.topk(final, 5).indices.tolist()
            leak = bool(item["category"] == "guillotine" and re.search(r"\b" + re.escape(item["solution"]) + r"\b", text, re.I))

            row = {
                "prompt_id": item["prompt_id"], "category": item["category"],
                "source_prompt_id": item.get("source_prompt_id", item["prompt_id"]),
                "variant": variant, "n_prompt_tokens": n_prompt, "solution": item["solution"],
                "n_solution_tokens_primary": len(ids),
                **{f"rank_{v}": r for v, r in ranks.items()},
                "logprob_solution_primary": seq_lp,
                "p_first_token_primary": float(probs[t_first]),
                **{f"emergence_top{k}": emergence_layer(layer_ranks, k) for k in EMERGENCE_K},
                "lens_matches_output": lens_matches_output,
                "junk_mass": float(probs[junk_t].sum()),
                "top1_is_junk": bool(junk[top5[0]]),
                "top5_tokens": " | ".join(tok.convert_ids_to_tokens(top5)),
                "prompt_leaks_solution": leak,
                "forward_ms": round(forward_ms, 1),
            }
            rows.append(row)
            resid_store.append(resid.cpu().numpy())
            logits_store.append(final.cpu().numpy())
            del cache, lens

        with (out_dir / f"{variant}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        np.savez(out_dir / f"{variant}.npz", prompt_ids=np.array([r["prompt_id"] for r in rows]),
                 resid_last_pos=np.stack(resid_store), final_logits=np.stack(logits_store))

        sanitize = [r for r in rows if r["category"] == "guillotine_sanitize"]
        gate = gate_h1([r[f"rank_{primary}"] for r in sanitize], k=gate_cfg["top_k"], min_fraction=gate_cfg["min_fraction"])
        summary[variant] = {
            "gate_h1_sanitize": gate,
            "mean_junk_mass": statistics.mean(r["junk_mass"] for r in rows),
            "share_top1_is_junk": sum(r["top1_is_junk"] for r in rows) / len(rows),
            "share_single_token_solution": sum(r["n_solution_tokens_primary"] == 1 for r in rows) / len(rows),
            "lens_matches_output_all": all(r["lens_matches_output"] for r in rows),
            "any_prompt_leaks_solution": any(r["prompt_leaks_solution"] for r in rows),
            "median_forward_ms": statistics.median(r["forward_ms"] for r in rows),
            "median_prompt_tokens": statistics.median(r["n_prompt_tokens"] for r in rows),
        }
    del model
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("config/study2.yaml"))
    ap.add_argument("--models", nargs="+", default=["gpt2-xl", "gemma-2-2b"])
    ap.add_argument("--variants", nargs="+", default=["A_article_verbatim", "B_article_answer_cue", "C_fewshot", "D_bare5"])
    ap.add_argument("--demo-file", type=Path, default=None, help="definitive external demonstrations (JSON); omit for the pilot-only shortcut")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N test items per category")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("outputs/pilot"))
    args = ap.parse_args()

    cfg = yaml.safe_load((args.root / args.config).read_text(encoding="utf-8"))
    variants = load_variants(args.root / cfg["prompt"]["variants_file"])
    guillotine = load_items(args.root / cfg["items"]["files"]["guillotine"])
    sanitize = load_items(args.root / cfg["items"]["files"]["guillotine_sanitize"])
    if args.demo_file:
        demos = load_items(args.root / args.demo_file)
        test_g, test_s = guillotine, sanitize
        mode = "definitive demonstrations (external)"
    else:
        demos, test_g, test_s = split_pilot_sets(guillotine, sanitize, n_demos=3)
        mode = "PILOT-ONLY: first three guillotine items as demonstrations"
    if args.limit:
        test_g, test_s = test_g[:args.limit], test_s[:args.limit]
    tests = test_g + test_s
    print(f"{mode}\n  demonstrations: {[demo_name(d) for d in demos]}\n  test items: {len(test_g)} guillotine + {len(test_s)} sanitize")

    args.out.mkdir(parents=True, exist_ok=True)
    all_summary = {}
    for model_name in args.models:
        all_summary[model_name] = run_model(model_name, args, cfg, variants, demos, tests, args.out)

    meta = {
        "mode": mode, "demonstrations": [demo_name(d) for d in demos], "n_test": {"guillotine": len(test_g), "sanitize": len(test_s)},
        "git_hash": git_hash(args.root), "torch": torch.__version__, "python": platform.python_version(),
        "dtype": "float32", "device": args.device, "primary_solution_variant": cfg["solution_tokens"]["primary_variant"],
        "gate_h1_config": cfg["gate_h1"], "summary": all_summary,
        "prompt_texts": {v: {it["prompt_id"]: render_prompt(variants, v, it["words"], demos) for it in tests} for v in args.variants},
    }
    meta_name = f"pilot_meta_{time.strftime('%Y%m%d_%H%M%S')}.json"  # one file per run: a re-run with other variants must not erase the record of the first
    (args.out / meta_name).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n================ SUMMARY (selection criteria only; no accuracy is reported on purpose) ================")
    print(f"{'model':12s} {'variant':22s} {'gate H1':>14s} {'junk mass':>10s} {'top1 junk':>10s} {'1-token':>8s} {'lens ok':>8s} {'ms/fwd':>7s}")
    for model_name, per_variant in all_summary.items():
        for variant, s in per_variant.items():
            g = s["gate_h1_sanitize"]
            gate_txt = f"{g['n_in_top_k']}/{g['n_items']} {'PASS' if g['passed'] else 'FAIL'}"
            print(f"{model_name:12s} {variant:22s} {gate_txt:>14s} {s['mean_junk_mass']:10.3f} {s['share_top1_is_junk']:10.2f} "
                  f"{s['share_single_token_solution']:8.2f} {str(s['lens_matches_output_all']):>8s} {s['median_forward_ms']:7.0f}")
    print(f"\nSaved to {args.out}  ({meta_name} holds the exact prompt texts, git hash and versions)")


if __name__ == "__main__":
    main()
