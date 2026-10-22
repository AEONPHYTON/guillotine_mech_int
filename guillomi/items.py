"""Item loading, with the guards that Study 1 lacked.

Why the guards: in Study 1 the RAT loader read the key `expected_answers`
while the JSON files used `expected_answer`, so every RAT item silently got an
empty solution (flaw F3), and `stimuli[:k]` silently cut the fifth clue of the
guillotine items (flaw F2). Here a malformed item stops the run immediately
instead of producing plausible-looking nonsense.
"""

from __future__ import annotations

import json
from pathlib import Path

N_CLUES = 5


def validate_item(item: dict) -> None:
    pid = item.get("prompt_id", "<missing prompt_id>")
    words = item.get("words")
    if not isinstance(words, list) or len(words) != N_CLUES or not all(isinstance(w, str) and w.strip() for w in words):
        raise ValueError(f"{pid}: expected exactly {N_CLUES} non-empty clue words, got {words!r}")
    solution = item.get("solution")
    if not isinstance(solution, str) or not solution.strip():
        raise ValueError(f"{pid}: empty or missing 'solution' (check the key name in the JSON)")


def load_items(path: Path | str) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in items:
        validate_item(item)
    return items


def split_pilot_sets(guillotine: list[dict], sanitize: list[dict], n_demos: int = 3):
    """PILOT ONLY (logged in docs/deviazioni.md): the first `n_demos` guillotine items,
    in id order, become few-shot demonstrations.

    They are removed from the test set of EVERY variant, together with their
    sanitize partners (the partner repeats the very same solution, so keeping it
    would leak the demonstrated answer). All variants are therefore scored on
    the same items and stay comparable. The definitive study uses external
    demonstrations (decision D4) and all 30 + 30 items.
    """
    ordered = sorted(guillotine, key=lambda it: it["prompt_id"])
    demos = ordered[:n_demos]
    demo_ids = {d["prompt_id"] for d in demos}
    test_guillotine = [it for it in ordered if it["prompt_id"] not in demo_ids]
    for it in sanitize:
        if "source_prompt_id" not in it:
            raise ValueError(f"{it.get('prompt_id')}: sanitize item without source_prompt_id (pairing impossible)")
    test_sanitize = [it for it in sanitize if it["source_prompt_id"] not in demo_ids]
    return demos, test_guillotine, test_sanitize
