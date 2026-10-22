"""Tests for the loader and the prompt rendering: Study 1 lost weeks to silent loader bugs
(empty solutions, a sliced clue), so the checks C4, C14 and 'no leakage' are asserted here."""

import json
from pathlib import Path

import pytest

from guillomi.items import load_items, split_pilot_sets, validate_item
from guillomi.prompts import render_prompt

ROOT = Path(__file__).resolve().parents[1]
VARIANTS_FILE = ROOT / "data" / "prompt_variants.yaml"


def _items(n=6):
    guillotine = [{"prompt_id": f"guillo_{i:02d}", "words": [f"a{i}", f"b{i}", f"c{i}", f"d{i}", f"e{i}"],
                   "solution": f"sol{i}"} for i in range(1, n + 1)]
    sanitize = [{"prompt_id": f"guillotine_sanitize__{i:03d}", "source_prompt_id": f"guillo_{i:02d}",
                 "words": [f"sol{i}"] * 5, "solution": f"sol{i}"} for i in range(1, n + 1)]
    return guillotine, sanitize


def test_validation_rejects_empty_solution_and_wrong_clue_count():
    with pytest.raises(ValueError):
        validate_item({"prompt_id": "x", "words": ["a"] * 5, "solution": ""})
    with pytest.raises(ValueError):
        validate_item({"prompt_id": "x", "words": ["a"] * 4, "solution": "s"})
    with pytest.raises(ValueError):
        validate_item({"prompt_id": "x", "words": ["a"] * 5, "expected_answer": "s"})  # the Study 1 key mix-up


def test_pilot_split_removes_demos_and_their_sanitize_partners_everywhere():
    g, s = _items()
    demos, test_g, test_s = split_pilot_sets(g, s, n_demos=3)
    assert [d["prompt_id"] for d in demos] == ["guillo_01", "guillo_02", "guillo_03"]
    assert len(test_g) == 3 and len(test_s) == 3
    assert {it["source_prompt_id"] for it in test_s} == {it["prompt_id"] for it in test_g}


@pytest.mark.skipif(not VARIANTS_FILE.exists(), reason="run from the project checkout")
def test_all_variants_render_with_all_five_clues_and_no_leak():
    g, s = _items()
    demos, test_g, _ = split_pilot_sets(g, s)
    item = test_g[0]
    from guillomi.prompts import load_variants
    variants = load_variants(VARIANTS_FILE)
    for name in ("A_article_verbatim", "B_article_answer_cue", "C_fewshot", "D_bare5"):
        text = render_prompt(variants, name, item["words"], demos)
        for w in item["words"]:
            assert w in text, f"{name}: clue {w} missing (no slicing allowed)"
        assert item["solution"] not in text, f"{name}: the test solution leaked into the prompt"
    c = render_prompt(variants, "C_fewshot", item["words"], demos)
    assert c.endswith("Answer:") and not c.endswith(" ")  # no trailing space: the space belongs to the answer token
    assert c.count("Answer:") == 4  # 3 demonstrations + the test item
    for d in demos:
        assert f"Answer: {d['solution']}" in c


@pytest.mark.skipif(not VARIANTS_FILE.exists(), reason="run from the project checkout")
def test_one_shot_sensitivity_variant_uses_only_the_first_demonstration():
    from guillomi.prompts import load_variants
    g, s = _items()
    demos, test_g, _ = split_pilot_sets(g, s)
    text = render_prompt(load_variants(VARIANTS_FILE), "C1_fewshot_1shot", test_g[0]["words"], demos)
    assert text.count("Answer:") == 2  # one demonstration + the test item
    assert f"Answer: {demos[0]['solution']}" in text and f"Answer: {demos[1]['solution']}" not in text
