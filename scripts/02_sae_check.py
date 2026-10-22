"""Step 2 - do the chosen SAEs actually fit the tensors we plan to store?

Why this exists
---------------
Step 0 told us WHICH hook point each SAE was trained on. It did not tell us that
the tensor we read from TransformerLens at that hook is the SAME tensor the SAE
saw in training (e.g. Gemma-2 normalises the MLP output after the MLP: is
`hook_mlp_out` before or after that norm?). A SAE fed the wrong tensor still
returns numbers, just meaningless ones. The empirical test is reconstruction
quality: on the right tensor a Gemma Scope SAE explains most of the variance;
on the wrong one it does not.

What it does (read-only, forward passes only, a few minutes on a 16 GB GPU)
----------------------------------------------------------------------------
1. Canonical -> L0: for each release in config/study2.yaml (sae.entries) prints
   which concrete SAE the "canonical" id points to, and all alternatives.
2. Fit: on a handful of real prompts (variant B), for each SAE reports
   L0 (active features per token), explained variance and normalised MSE,
   EXCLUDING position 0 (BOS: huge-norm attention sink, not representative).
3. C3: SAE applied inside the forward pass vs SAE applied to the activation
   after a float32 HDF5 round trip (the storage format of the production runs).
4. Optional --sweep-l0: repeat (2) for every L0 available for the residual SAE,
   which is the only one used in the pre-registered analysis (H5).

Usage (project root, venv active, GPU free, Hugging Face reachable):
    python scripts/02_sae_check.py
    python scripts/02_sae_check.py --sweep-l0          # downloads ~5 more SAEs (~300 MB each)
    python scripts/02_sae_check.py --n-per-category 5
    python scripts/02_sae_check.py --text-file data/generic_text_check.txt   # baseline on ordinary prose
    python scripts/02_sae_check.py --sweep-l0 --n-per-category 5 # comando copleto

Why --text-file: our prompts share ~60 of 65 tokens (the instruction) and are far from the
web text the SAEs were trained on. Running ordinary English prose through the same SAEs gives
a reference fit: if attn / mlp_out / transcoder reconstruct much better there, the low fit on
our prompts is a distribution effect; if they stay low, suspect the hook tensor.

Send back the printed table (and outputs/checks/sae_check_*.json).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml


def get_directory():
    """The directory module moved between SAELens versions: try both locations."""
    try:
        from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory
    except ImportError:
        from sae_lens.toolkit.pretrained_saes_directory import get_pretrained_saes_directory
    return get_pretrained_saes_directory()


def build_prompts(root: Path, n_per_category: int) -> list[dict]:
    """Real prompts, variant B (instruction + 'Answer:'), first n items of each category."""
    variants = yaml.safe_load((root / "data/prompt_variants.yaml").read_text(encoding="utf-8"))
    template = variants["B_article_answer_cue"]["template"]
    prompts = []
    for category, fname in (("guillotine", "data/guillotine.json"),
                            ("guillotine_sanitize", "data/guillotine_sanitize.json")):
        items = json.loads((root / fname).read_text(encoding="utf-8"))[:n_per_category]
        for it in items:
            w = it["words"]
            text = template.format(w1=w[0], w2=w[1], w3=w[2], w4=w[3], w5=w[4])
            prompts.append({"prompt_id": it["prompt_id"], "category": category, "text": text})
    return prompts


def load_sae(release: str, sae_id: str, device: str):
    from sae_lens import SAE
    out = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
    sae = out[0] if isinstance(out, tuple) else out
    return sae.to(device).eval()


def fit_metrics(sae, x_in: torch.Tensor, x_out: torch.Tensor) -> dict:
    """Reconstruction quality of encode->decode.

    x_in is what the SAE reads, x_out what it must reproduce (equal for a plain
    SAE; ln2.hook_normalized -> hook_mlp_out for a transcoder). Variance is
    computed around the mean of this sample, so with few prompts the absolute
    value is indicative, the comparison between SAEs is what matters.
    """
    with torch.no_grad():
        feats = sae.encode(x_in)
        recon = sae.decode(feats)
    x = x_out.double()
    err = (x - recon.double()).pow(2).sum()
    var = (x - x.mean(0, keepdim=True)).pow(2).sum()
    return {
        "n_tokens": int(x.shape[0]),
        "l0": float((feats > 0).float().sum(-1).mean()),
        "explained_variance": float(1 - err / var),
        "nmse": float(err / x.pow(2).sum()),
    }


def collect_activations(model, prompts: list[dict], hooks: set[str]) -> tuple[dict, dict]:
    """acts[hook] = list over prompts of [n_pos, d] float32 tensors (CPU); info = tokenisation facts."""
    acts = {h: [] for h in hooks}
    info = {"bos_first": [], "n_tokens": []}
    bos_id = model.tokenizer.bos_token_id
    for p in prompts:
        tokens = model.to_tokens(p["text"])
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in hooks)
        for h in hooks:
            acts[h].append(cache[h][0].float().cpu())
        info["bos_first"].append(bool(bos_id is not None and tokens[0, 0].item() == bos_id))
        info["n_tokens"].append(int(tokens.shape[1]))
        del cache
    return acts, info


def c3_online_vs_offline(model, sae, hook_in: str, prompt_text: str, device: str) -> dict:
    """C3: features computed inside the forward pass vs after a float32 HDF5 round trip."""
    tokens = model.to_tokens(prompt_text)
    online = {}

    def _hook(act, hook):
        with torch.no_grad():
            online["f"] = sae.encode(act).float().cpu()
        return act  # do not modify the forward pass

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=lambda n: n == hook_in)
        model.run_with_hooks(tokens, fwd_hooks=[(hook_in, _hook)])
    stored = cache[hook_in][0].float().cpu().numpy()  # [pos, d]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "act.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("act", data=stored, dtype="float32")
        with h5py.File(path, "r") as f:
            reloaded = f["act"][:]

    with torch.no_grad():
        offline = sae.encode(torch.from_numpy(reloaded).to(device)).float().cpu()
    diff = (online["f"][0] - offline).abs()
    scale = online["f"][0].abs().max().clamp(min=1e-12)
    return {"max_abs_diff": float(diff.max()), "max_rel_to_peak": float(diff.max() / scale),
            "same_active_set": bool(((online["f"][0] > 0) == (offline > 0)).all())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("config/study2.yaml"))
    ap.add_argument("--model", default="gemma-2-2b", help="TransformerLens model name")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-per-category", type=int, default=3)
    ap.add_argument("--text-file", type=Path, default=None,
                    help="paragraphs separated by blank lines; replaces the study prompts (baseline on ordinary text)")
    ap.add_argument("--sweep-l0", action="store_true", help="also measure every L0 of the residual SAE")
    ap.add_argument("--out", type=Path, default=Path("outputs/checks"))
    args = ap.parse_args()

    cfg = yaml.safe_load((args.root / args.config).read_text(encoding="utf-8"))
    entries = cfg["sae"]["entries"]
    layer, width = cfg["sae"]["layer"], cfg["sae"]["width"]
    report: dict = {"model": args.model, "layer": layer, "width": width, "canonical_map": {}, "fit": {}, "c3": {}}

    # ---- 1. canonical -> concrete L0 -------------------------------------------------
    directory = get_directory()
    print("\n=== 1. What does 'canonical' point to? ===")
    for name, e in entries.items():
        release, sae_id = e["release"], e["sae_id"]
        saes_map = getattr(directory[release], "saes_map", {})
        concrete = saes_map.get(sae_id, "?")
        base = release.replace("-canonical", "")
        base_map = getattr(directory.get(base), "saes_map", {}) if base in directory else {}
        options = sorted(i for i in base_map if f"layer_{layer}/width_{width}" in i)
        report["canonical_map"][name] = {"release": release, "sae_id": sae_id, "concrete": concrete, "options": options}
        print(f"  {name:10s} {release} / {sae_id} -> {concrete}")
        if options and base != release:
            print(f"             all L0 options in {base}: {[o.split('/')[-1] for o in options]}")

    # ---- model + real prompts --------------------------------------------------------
    from transformer_lens import HookedTransformer
    print(f"\nLoading {args.model} in float32 on {args.device} ...")
    model = HookedTransformer.from_pretrained(args.model, device=args.device, dtype=torch.float32)
    model.eval()
    if args.text_file:
        paragraphs = [p.strip() for p in (args.root / args.text_file).read_text(encoding="utf-8").split("\n\n") if p.strip()]
        prompts = [{"prompt_id": f"text_{i:02d}", "category": "generic", "text": t} for i, t in enumerate(paragraphs)]
    else:
        prompts = build_prompts(args.root, args.n_per_category)
    hooks = {e.get("hook") or e["hook_in"] for e in entries.values()} | \
            {e["hook_out"] for e in entries.values() if "hook_out" in e}
    acts, info = collect_activations(model, prompts, hooks)
    print(f"{len(prompts)} prompts, token counts {info['n_tokens']}, BOS first in all: {all(info['bos_first'])}")
    report["prompts"] = {"n": len(prompts), "n_tokens": info["n_tokens"], "bos_first": info["bos_first"]}

    def stack(hook: str) -> torch.Tensor:
        """All positions of all prompts EXCLUDING position 0 (BOS)."""
        return torch.cat([a[1:] for a in acts[hook]]).to(args.device)

    # BOS norm vs the rest: the reason position 0 is excluded
    for h in sorted(hooks):
        bos = torch.stack([a[0].norm() for a in acts[h]]).mean().item()
        rest = torch.cat([a[1:].norm(dim=-1) for a in acts[h]]).mean().item()
        print(f"  mean norm at {h}: BOS {bos:.1f} vs other positions {rest:.1f}")

    # ---- 2. reconstruction fit -------------------------------------------------------
    print("\n=== 2. Reconstruction fit (BOS excluded) ===")
    print(f"  {'SAE':10s} {'concrete id':34s} {'L0':>8s} {'expl.var':>9s} {'nmse':>8s}")

    def run_fit(label: str, e: dict, sae_id: str, release: str | None = None) -> None:
        try:
            sae = load_sae(release or e["release"], sae_id, args.device)
            h_in = e.get("hook") or e["hook_in"]
            h_out = e.get("hook_out", h_in)
            m = fit_metrics(sae, stack(h_in), stack(h_out))
            report["fit"][f"{label}|{sae_id}"] = m
            print(f"  {label:10s} {sae_id:34s} {m['l0']:8.1f} {m['explained_variance']:9.3f} {m['nmse']:8.3f}")
            if label in entries and sae_id == entries[label]["sae_id"]:
                report["c3"][label] = c3_online_vs_offline(model, sae, h_in, prompts[0]["text"], args.device)
        except Exception as exc:  # one broken SAE must not hide the others
            print(f"  {label:10s} {sae_id:34s} FAILED: {type(exc).__name__}: {exc}")
            report["fit"][f"{label}|{sae_id}"] = {"error": f"{type(exc).__name__}: {exc}"}

    for name, e in entries.items():
        run_fit(name, e, e["sae_id"])

    # ---- 3. C3 ----------------------------------------------------------------------
    print("\n=== 3. C3: in-forward SAE vs SAE on float32-HDF5 round-tripped activation ===")
    for name, r in report["c3"].items():
        print(f"  {name:10s} max|diff| {r['max_abs_diff']:.3e}  (relative to peak {r['max_rel_to_peak']:.3e})  same active set: {r['same_active_set']}")

    # ---- 4. optional L0 sweep on the residual SAE ----------------------------------
    if args.sweep_l0 and "resid" in entries:
        print("\n=== 4. Residual SAE: every available L0 ===")
        e = entries["resid"]
        base_release = e["release"].replace("-canonical", "")  # the canonical release only exposes 'canonical'
        for sae_id in report["canonical_map"]["resid"]["options"]:
            run_fit("resid-sweep", e, sae_id, release=base_release)

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_generic" if args.text_file else ""
    out_json = args.out / f"sae_check_{args.model}_L{layer}{suffix}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
