"""Step 0 - which hook point was each Gemma Scope SAE trained on?

Why: SAEs can be applied offline to stored activations ONLY if we store the
exact activation they were trained on. This script prints the hook point and
dimensions of the SAEs we may want to use, so that config/study2.yaml
-> extraction.hook_points can be filled with facts instead of assumptions.

Usage (venv active, SAELens installed, Hugging Face reachable):
    python scripts/00_sae_hook_check.py                  # layer 12, width 16k, all gemma-scope-2b-pt-* releases
    python scripts/00_sae_hook_check.py --layer 20 --width 65k
    python scripts/00_sae_hook_check.py --list-only      # just list releases / ids

Send the printed output back: it decides which tensors we store.
"""

from __future__ import annotations

import argparse
import dataclasses


def get_directory():
    """The directory module moved between SAELens versions: try both locations."""
    try:
        from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory
    except ImportError:
        from sae_lens.toolkit.pretrained_saes_directory import get_pretrained_saes_directory
    return get_pretrained_saes_directory()


def describe(sae) -> dict:
    cfg = sae.cfg
    meta = getattr(cfg, "metadata", None)
    if meta is not None and dataclasses.is_dataclass(meta):
        meta_dict = dataclasses.asdict(meta)
    elif meta is not None:
        meta_dict = dict(vars(meta))
    else:
        meta_dict = {}
    return {
        "hook_name": meta_dict.get("hook_name", getattr(cfg, "hook_name", None)),
        "hook_head_index": meta_dict.get("hook_head_index", getattr(cfg, "hook_head_index", None)),
        "d_in": getattr(cfg, "d_in", None),
        "d_sae": getattr(cfg, "d_sae", None),
        "architecture": getattr(cfg, "architecture", lambda: None)() if callable(getattr(cfg, "architecture", None)) else getattr(cfg, "architecture", None),
        "normalize_activations": getattr(cfg, "normalize_activations", None),
        "dtype": str(getattr(cfg, "dtype", None)),
        "metadata": meta_dict,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="gemma-scope-2b-pt-")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--width", default="16k")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    directory = get_directory()
    releases = sorted(r for r in directory if r.startswith(args.prefix))
    print("Releases:", releases)

    from sae_lens import SAE

    for release in releases:
        entry = directory[release]
        saes_map = getattr(entry, "saes_map", {})
        wanted = f"layer_{args.layer}/width_{args.width}"
        ids = sorted(i for i in saes_map if wanted in i)
        print(f"\n=== {release}: {len(saes_map)} SAEs; matching '{wanted}': {ids}")
        if args.list_only or not ids:
            continue
        canonical = [i for i in ids if "canonical" in i]
        sae_id = (canonical or ids)[0]
        try:
            out = SAE.from_pretrained(release=release, sae_id=sae_id, device=args.device)
            sae = out[0] if isinstance(out, tuple) else out
            info = describe(sae)
            print(f"  sae_id={sae_id}")
            for k, v in info.items():
                print(f"  {k}: {v}")
        except Exception as exc:  # report and go on: one broken release must not hide the others
            print(f"  FAILED to load {release} / {sae_id}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
