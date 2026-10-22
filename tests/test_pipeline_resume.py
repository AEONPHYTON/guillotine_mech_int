"""End-to-end resume guarantee on a tiny random model (no download, CPU).

The property that matters for a multi-hour run: if the process dies in the middle of an item, the
next start (a) reuses the blocks already saved, (b) recomputes only the rest, and (c) produces a
file IDENTICAL to a run that was never interrupted. (c) is what the per-key seeds are for."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")
from transformer_lens import HookedTransformer, HookedTransformerConfig  # noqa: E402

from guillomi.checkpoint import ProgressTracker  # noqa: E402
from guillomi.extraction import build_hook_list  # noqa: E402
from guillomi.pipeline import ItemRunner  # noqa: E402
from guillomi.seed_manager import SeedManager  # noqa: E402
from guillomi.storage import activation_path, final_generation_path, generation_dir, h5_is_complete  # noqa: E402


class FakeTok:
    """Minimal stand-in for a HuggingFace tokenizer: one token per character."""
    def encode(self, s, add_special_tokens=False):
        return [1 + (ord(c) % 90) for c in s]

    def batch_decode(self, rows, **kw):
        return [" ".join(f"t{i}" for i in r) for r in rows]


CFG = {
    "prompt": {"selected": "V"},
    "solution_tokens": {"primary_variant": "space_as_written"},
    "sampling": {"max_new_tokens": 4, "n_iterations": 4,
                 "grid_A": {"temperature": [0.5, 1.0], "top_p": [0.5, 1.0]}},
    "extraction": {"hook_points": {"per_layer": ["blocks.{L}.hook_resid_post", "blocks.{L}.attn.hook_z",
                                                  "blocks.{L}.hook_attn_out", "blocks.{L}.hook_mlp_out",
                                                  "blocks.{L}.ln2.hook_normalized"], "once": ["hook_embed"]},
                   "also_store": ["attention_patterns", "mlp_hidden_post"]},
}
VARIANTS = {"V": {"template": "{w1} {w2} {w3} {w4} {w5}"}}
ITEM = {"prompt_id": "guillo_99", "words": ["alpha", "beta", "gamma", "delta", "eps"], "solution": "zeta"}


def make_runner(tmp_path, out_name):
    mcfg = HookedTransformerConfig(n_layers=2, d_model=32, n_ctx=64, d_head=8, n_heads=4, d_vocab=101,
                                   act_fn="gelu", normalization_type="LN", seed=0, dtype=torch.float32,
                                   device="cpu", model_name="tiny")
    model = HookedTransformer(mcfg).eval()
    model.to_tokens = lambda text, **k: torch.tensor([[0] + FakeTok().encode(text)])
    out = tmp_path / out_name
    runner = ItemRunner(model, "tiny", CFG, VARIANTS, [], out, SeedManager(42), ProgressTracker(out / "ck", "t"),
                        build_hook_list(model, CFG["extraction"]), {"versions": {}, "git_hash": "x", "git_dirty": False,
                                                                  "seed_master": 42, "device": "cpu", "dtype": "float32"},
                        micro_batch=3)
    runner.tok = FakeTok()  # the model itself has no tokenizer: TransformerLens would then need padding attributes
    return runner, out


def test_interrupted_item_resumes_and_matches_a_clean_run(tmp_path):
    clean, out_clean = make_runner(tmp_path, "clean")
    clean.process(ITEM, "guillotine")

    broken, out_broken = make_runner(tmp_path, "broken")
    original = broken.generate_block
    calls = {"n": 0}

    def crash_on_third_block(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("simulated Ctrl-C")
        return original(*a, **k)

    broken.generate_block = crash_on_third_block
    with pytest.raises(KeyboardInterrupt):
        broken.process(ITEM, "guillotine")
    gdir = generation_dir(out_broken, "tiny", "V", "guillotine")
    assert not final_generation_path(gdir, ITEM["prompt_id"]).exists()          # nothing half-written is exposed
    assert h5_is_complete(activation_path(out_broken, "tiny", "V", ITEM["prompt_id"]))  # extraction survived

    broken.generate_block = original
    summary = broken.process(ITEM, "guillotine")
    assert summary["blocks_reused"] == 2 and summary["blocks_computed"] == 1     # greedy block + T=0.5 kept, T=1.0 redone

    a = pd.read_parquet(final_generation_path(generation_dir(out_clean, "tiny", "V", "guillotine"), ITEM["prompt_id"]))
    b = pd.read_parquet(final_generation_path(gdir, ITEM["prompt_id"]))
    assert len(a) == len(b) == 1 + 2 * 2 * 4
    assert a["run_id"].tolist() == b["run_id"].tolist()
    assert [list(x) for x in a["token_ids"]] == [list(x) for x in b["token_ids"]]
    assert a["content_checksum"].tolist() == b["content_checksum"].tolist()

    assert broken.process(ITEM, "guillotine")["status"] == "skipped"            # a finished item is not redone
