"""Prompt rendering from data/prompt_variants.yaml.

One rendering path for every variant, so that the text the model sees is
exactly the text recorded in the metadata (check C14).
"""

from __future__ import annotations

from pathlib import Path

import yaml

CLUE_FIELDS = ("w1", "w2", "w3", "w4", "w5")


def load_variants(path: Path | str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_demo_block(demo_line: str, demos: list[dict]) -> str:
    """Each demo line already ends with a newline; joining with one more newline
    leaves exactly one blank line between demonstrations."""
    lines = []
    for demo in demos:
        fields = dict(zip(CLUE_FIELDS, demo["words"]))
        lines.append(demo_line.format(solution=demo["solution"], **fields))
    return "\n".join(lines)


def render_prompt(variants: dict, name: str, words: list[str], demos: list[dict] | None = None) -> str:
    spec = variants[name]
    template = spec["template"]
    fields = dict(zip(CLUE_FIELDS, words))
    if "{demo_block}" in template:
        if not demos:
            raise ValueError(f"variant {name} needs demonstration items and none were given")
        n_demos = spec.get("n_demos")  # sensitivity variants use fewer demonstrations than were passed in
        fields["demo_block"] = build_demo_block(spec["demo_line"], demos[:n_demos] if n_demos else demos)
    text = template.format(**fields)
    if "{" in text or "}" in text:  # an unfilled or stray placeholder would reach the model silently
        raise ValueError(f"variant {name}: unresolved braces in rendered prompt: {text!r}")
    return text
