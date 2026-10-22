"""Item-level orchestration: extraction -> generation by temperature blocks -> merge, resumable.

`ItemRunner.process` is idempotent: run it again after any interruption and it continues from the
last saved block (see guillomi/storage.py for the rules). The same object is used by the one-item
test script and by the production script, so what gets timed and checked is what gets run.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from guillomi.extraction import extract_item
from guillomi.generation import BatchedSampler
from guillomi.prompts import render_prompt
from guillomi.sampling import GridCell, blocks_by_temperature, build_grid, entropy_bits
from guillomi.seed_manager import SeedManager
from guillomi.solution_variants import SOLUTION_VARIANTS
from guillomi.storage import (ActivationWriter, activation_path, final_generation_path, generation_dir,
                              h5_is_complete, item_key, merge_parts, parquet_n_rows, part_path,
                              write_json_atomic, write_parquet_atomic)

logger = logging.getLogger(__name__)


class ItemRunner:
    def __init__(self, model, model_name: str, cfg: dict, variants: dict, demos: list[dict], out_root: Path,
                 seed_manager: SeedManager, tracker, hook_names: list[str], meta: dict, micro_batch: int,
                 sampler_mode: str = "kv"):
        self.model, self.model_name, self.cfg = model, model_name, cfg
        self.variants, self.demos, self.out_root = variants, demos, out_root
        self.seeds, self.tracker, self.hook_names, self.meta = seed_manager, tracker, hook_names, meta
        self.variant = cfg["prompt"]["selected"]
        self.primary = cfg["solution_tokens"]["primary_variant"]
        self.device = str(model.cfg.device)
        samp = cfg["sampling"]
        self.sampler = BatchedSampler(model, samp["max_new_tokens"], micro_batch, sampler_mode)
        self.grid = build_grid(samp)
        self.blocks = blocks_by_temperature(self.grid)
        self.total_rows = sum(c.n_iterations for c in self.grid)
        self.tok = getattr(model, "tokenizer", None)

    # ---------------------------------------------------------------- extraction
    def prompt_text(self, item: dict) -> str:
        return render_prompt(self.variants, self.variant, item["words"], self.demos)

    def solution_ids(self, item: dict) -> dict[str, list[int]]:
        return {v: self.tok.encode(fn(item["solution"]), add_special_tokens=False)
                for v, fn in SOLUTION_VARIANTS.items()}

    def ensure_extraction(self, item: dict, category: str) -> tuple[Path, dict]:
        path = activation_path(self.out_root, self.model_name, self.variant, item["prompt_id"])
        if h5_is_complete(path):
            return path, {"skipped": True}
        text = self.prompt_text(item)
        tokens = self.model.to_tokens(text)  # BOS prepended: the SAEs were trained with it
        with ActivationWriter(path) as w:
            info = extract_item(self.model, tokens, self.hook_names, self.solution_ids(item), self.primary, w)
            w.attrs(model=self.model_name, variant=self.variant, category=category, prompt_id=item["prompt_id"],
                    prompt_text=text, solution=item["solution"], created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    tl_processing="HookedTransformer.from_pretrained defaults (fold_ln, center_writing_weights)",
                    **{k: str(v) if isinstance(v, (dict, list)) else v for k, v in self.meta.items()
                       if k in ("git_hash", "git_dirty", "seed_master", "device", "dtype")},
                    versions=str(self.meta["versions"]))
        return path, info

    def load_item_state(self, h5_file: Path) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Tokens, stored last-position logits and the primary solution's first token, read back
        from the file (single source of truth for the sampler)."""
        import h5py

        with h5py.File(h5_file, "r") as f:
            tokens = torch.from_numpy(f["tokens"][:].astype(np.int64))[None].to(self.device)
            logits = torch.from_numpy(f["logits_last"][:]).to(self.device)
            first_id = int(f["solution"][self.primary].attrs["token_ids"][0])
        return tokens, logits, first_id

    # ---------------------------------------------------------------- generation
    def cell_seeds(self, category: str, prompt_id: str, cell: GridCell) -> list[int]:
        return [self.seeds.get_seed(self.model_name, self.variant, category, prompt_id,
                                    cell.temperature, cell.top_p, None, it) for it in range(cell.n_iterations)]

    def cell_frame(self, category: str, prompt_id: str, cell: GridCell, tokens: np.ndarray,
                   probs1: torch.Tensor, seeds: list[int], solution_first_id: int) -> pd.DataFrame:
        n = len(seeds)
        entropy = entropy_bits(probs1)
        p_solution = float(probs1[solution_first_id])
        texts = self.tok.batch_decode(tokens.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        tp = "greedy" if cell.top_p is None else f"{cell.top_p:.1f}"
        run_ids = [f"{self.model_name}|{self.variant}|{category}|{prompt_id}|T={cell.temperature:.1f}|p={tp}|it={i}"
                   for i in range(n)]
        token_lists = [row.tolist() for row in tokens]
        checksums = [hashlib.blake2b(f"{r}|{t}|{x}".encode("utf-8"), digest_size=8).hexdigest()
                     for r, t, x in zip(run_ids, token_lists, texts)]
        return pd.DataFrame({
            "run_id": run_ids, "model_id": self.model_name, "variant": self.variant, "category": category,
            "prompt_id": prompt_id, "temperature": cell.temperature,
            "top_p": pd.array([cell.top_p] * n, dtype="Float64"), "top_k": pd.array([pd.NA] * n, dtype="Int64"),
            "iteration": np.arange(n, dtype=np.int32), "seed": np.array(seeds, dtype=np.uint64),
            "generated_text": texts, "token_ids": token_lists, "first_token_id": tokens[:, 0].astype(np.int32),
            "entropy_cell": entropy, "p_first_token_solution": p_solution,
            "first_token_is_solution": tokens[:, 0] == solution_first_id, "content_checksum": checksums,
        })

    def generate_cell(self, category: str, prompt_id: str, cell: GridCell, solution_first_id: int) -> pd.DataFrame:
        seeds = self.cell_seeds(category, prompt_id, cell)
        tokens, probs1 = self.sampler.sample_cell(cell, seeds)
        return self.cell_frame(category, prompt_id, cell, tokens, probs1, seeds, solution_first_id)

    def generate_block(self, category: str, prompt_id: str, block: list[GridCell], solution_first_id: int) -> pd.DataFrame:
        return pd.concat([self.generate_cell(category, prompt_id, c, solution_first_id) for c in block],
                         ignore_index=True)

    # ---------------------------------------------------------------- whole item
    def process(self, item: dict, category: str) -> dict:
        pid = item["prompt_id"]
        key = item_key(self.model_name, self.variant, category, pid)
        h5p = activation_path(self.out_root, self.model_name, self.variant, pid)
        gdir = generation_dir(self.out_root, self.model_name, self.variant, category)
        final = final_generation_path(gdir, pid)
        t0 = time.perf_counter()

        if self.tracker.is_done(key):
            if h5_is_complete(h5p) and parquet_n_rows(final) == self.total_rows:
                return {"status": "skipped", "key": key}
            logger.warning("%s is marked done but its files are missing or damaged: redoing it.", key)

        h5p, ext_info = self.ensure_extraction(item, category)
        t_ext = time.perf_counter() - t0

        summary = {"status": "done", "key": key, "extraction": ext_info, "blocks_reused": 0, "blocks_computed": 0}
        if parquet_n_rows(final) != self.total_rows:
            tokens, logits, first_id = self.load_item_state(h5p)
            self.sampler.start_item(tokens, logits)
            parts = []
            t_gen = time.perf_counter()
            for block in self.blocks:
                temperature = block[0].temperature
                p = part_path(gdir, pid, temperature)
                expected = sum(c.n_iterations for c in block)
                if parquet_n_rows(p) == expected:
                    summary["blocks_reused"] += 1  # saved before an interruption: trusted only after the row check
                else:
                    tb = time.perf_counter()
                    write_parquet_atomic(self.generate_block(category, pid, block, first_id), p)
                    summary["blocks_computed"] += 1
                    logger.info("  %s T=%.1f block saved (%.1fs)", pid, temperature, time.perf_counter() - tb)
                parts.append(p)
            merge_parts(parts, final, self.total_rows)
            summary["generation_s"] = time.perf_counter() - t_gen
            write_json_atomic({"key": key, "settings": {
                "max_new_tokens": self.cfg["sampling"]["max_new_tokens"], "micro_batch": self.sampler.micro_batch,
                "sampler_mode": self.sampler.mode, "n_iterations": self.cfg["sampling"]["n_iterations"]},
                "run": self.meta, "timing": summary}, gdir / f"{pid}.meta.json")
        summary["extraction_s"] = t_ext
        summary["total_s"] = time.perf_counter() - t0
        self.tracker.mark_done(key)  # last: only after every file of the item is closed and verified
        return summary
