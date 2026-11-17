"""Guards of the single-cell run (docs/PIANO_ANALISI_M3.md, A7).

Only what would silently ruin 5-13 hours of generation is tested:
* the alias must give the model EXACTLY the same prompt as C_fewshot (otherwise the run answers a different question);
* the grid must be one cell with 100 000 draws plus the greedy row, and its seeds must not coincide with production seeds
  (otherwise the "new" draws would duplicate the old ones);
* the alias must not point at the production folders.
"""
from pathlib import Path

import yaml

from guillomi.items import load_items
from guillomi.prompts import load_variants, render_prompt
from guillomi.sampling import blocks_by_temperature, build_grid
from guillomi.seed_manager import SeedManager
from guillomi.storage import generation_dir

ROOT = Path(__file__).resolve().parents[1]
CFG_NEW = yaml.safe_load((ROOT / "config/study2_k100000.yaml").read_text(encoding="utf-8"))
CFG_OLD = yaml.safe_load((ROOT / "config/study2.yaml").read_text(encoding="utf-8"))


def _demos(cfg):
    allv = load_items(ROOT / cfg["prompt"]["demonstrations_file"])
    return [next(d for d in allv if d["demo_id"] == i) for i in cfg["prompt"]["demonstrations_order"]]


def test_alias_renders_identical_prompts_for_every_item():
    variants = load_variants(ROOT / CFG_NEW["prompt"]["variants_file"])
    demos = _demos(CFG_NEW)
    items = load_items(ROOT / CFG_NEW["items"]["files"]["guillotine"])
    assert len(items) == 30
    for it in items:
        assert render_prompt(variants, "C_fewshot_k100000", it["words"], demos) == render_prompt(variants, "C_fewshot", it["words"], demos)


def test_grid_is_one_long_cell_plus_greedy():
    grid = build_grid(CFG_NEW["sampling"])
    assert [(c.temperature, c.top_p, c.n_iterations) for c in grid] == [(0.0, None, 1), (1.0, 1.0, 100000)]
    assert sum(c.n_iterations for c in grid) == 100001
    assert len(blocks_by_temperature(grid)) == 2
    assert CFG_NEW["items"]["categories"] == ["guillotine"]
    # everything else must still be the production configuration (nothing drifted when the file was derived)
    for key in ("seed_master", "precision", "extraction", "solution_tokens", "prompt"):
        if key != "prompt":
            assert CFG_NEW[key] == CFG_OLD[key], key
    assert CFG_NEW["sampling"]["max_new_tokens"] == CFG_OLD["sampling"]["max_new_tokens"]
    assert CFG_NEW["sampling"]["micro_batch"] == CFG_OLD["sampling"]["micro_batch"]


def test_seeds_and_folders_do_not_collide_with_production():
    sm = SeedManager(CFG_NEW["seed_master"])
    old = {sm.get_seed("gpt2-xl", "C_fewshot", "guillotine", "guillo_01", 1.0, 1.0, None, i) for i in range(2000)}
    new = {sm.get_seed("gpt2-xl", "C_fewshot_k100000", "guillotine", "guillo_01", 1.0, 1.0, None, i) for i in range(2000)}
    assert not old & new
    assert generation_dir(Path("o"), "gpt2-xl", "C_fewshot_k100000", "guillotine") != generation_dir(Path("o"), "gpt2-xl", "C_fewshot", "guillotine")
