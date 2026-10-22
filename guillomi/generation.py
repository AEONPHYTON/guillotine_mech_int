"""Batched, resumable-by-construction sampler on top of a TransformerLens HookedTransformer.

Cost model (why it is built this way)
-------------------------------------
Study 1 called `model.generate` once per row (15 001 times per item). Here:
* the prompt is run ONCE per item to fill a key/value cache (batch 1);
* the distribution of the FIRST token is a function of the prompt alone: it is the stored
  last-position logit vector, transformed once per cell; all 100 rows of a cell draw from it;
* only the following `max_new_tokens - 1` tokens need a forward pass, one new token per row, on a
  copy of the prompt cache tiled to the batch size.
Rows never need a padded batch because all rows have the same length at every step.

Determinism
-----------
Each row owns a `torch.Generator` seeded with its 64-bit seed, so the random numbers of a row do
not depend on its neighbours. What CAN still depend on the batch layout is the floating-point
result of a batched matmul (a different micro-batch may change the last bits of a logit and, rarely,
flip a draw). That is measured, not assumed, by check C9. `micro_batch` is therefore a recorded
setting, fixed per model.

Two modes: "kv" (production) and "full" (reference: recompute the whole sequence at every step;
slow, used only to verify that the cache path gives the same logits and the same tokens).
"""

from __future__ import annotations

import numpy as np
import torch

from guillomi.sampling import GridCell, make_generators, sample_rows, transform_logits


class BatchedSampler:
    def __init__(self, model, max_new_tokens: int, micro_batch: int, mode: str = "kv"):
        if mode not in ("kv", "full"):
            raise ValueError(f"unknown mode {mode!r}")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        self.model = model
        self.device = str(model.cfg.device)
        self.max_new_tokens = max_new_tokens
        self.micro_batch = micro_batch
        self.mode = mode
        self._prompt: torch.Tensor | None = None
        self._first_logits: torch.Tensor | None = None
        self._prompt_cache = None

    # ------------------------------------------------------------------ per item
    def start_item(self, prompt_tokens: torch.Tensor, first_logits: torch.Tensor) -> None:
        """prompt_tokens: [1, L] (BOS included). first_logits: [V] float32, the last-position logits
        that were STORED by the extraction pass (as emitted by the model, soft-cap included for
        Gemma): using those exact numbers is what makes the analytic M3 and the sampler agree by
        construction on the first token."""
        if prompt_tokens.shape[0] != 1:
            raise ValueError("start_item expects a single prompt")
        self._prompt = prompt_tokens
        self._first_logits = first_logits.to(self.device)
        self._prompt_cache = None
        if self.mode == "kv":
            from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache

            cache = TransformerLensKeyValueCache.init_cache(self.model.cfg, self.model.cfg.device, 1)
            with torch.no_grad():
                # The attention mask is passed explicitly: when it is omitted TransformerLens derives
                # it from the tokenizer, and for models whose pad token equals EOS (GPT-2) a sampled
                # EOS would be masked out of the cache.
                self.model(prompt_tokens, return_type="logits", past_kv_cache=cache,
                           attention_mask=torch.ones_like(prompt_tokens))
            self._prompt_cache = cache

    def _tiled_cache(self, batch: int):
        from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache

        cache = TransformerLensKeyValueCache.init_cache(self.model.cfg, self.model.cfg.device, batch)
        for new, base in zip(cache.entries, self._prompt_cache.entries):
            new.past_keys = base.past_keys.expand(batch, -1, -1, -1).contiguous()
            new.past_values = base.past_values.expand(batch, -1, -1, -1).contiguous()
        cache.previous_attention_mask = self._prompt_cache.previous_attention_mask.expand(batch, -1).contiguous()
        return cache

    def first_token_probs(self, cell: GridCell) -> torch.Tensor:
        return transform_logits(self._first_logits, cell.temperature, cell.top_p)

    # ------------------------------------------------------------------ per cell
    def sample_cell(self, cell: GridCell, seeds: list[int], return_step_logits: bool = False):
        """Returns (tokens [n_rows, max_new_tokens] int32, first_token_probs [V] float64[, step logits]).

        step logits (only for tests): list over steps >= 1 of [n_rows, V] float32 tensors."""
        if self._prompt is None:
            raise RuntimeError("call start_item first")
        if len(seeds) != cell.n_iterations:
            raise ValueError(f"{len(seeds)} seeds for a cell with {cell.n_iterations} iterations")
        probs1 = self.first_token_probs(cell)
        chunks, step_logits_all = [], []
        for a in range(0, len(seeds), self.micro_batch):
            toks, step_logits = self._sample_chunk(cell, probs1, seeds[a:a + self.micro_batch], return_step_logits)
            chunks.append(toks)
            step_logits_all.append(step_logits)
        tokens = torch.cat(chunks, dim=0).cpu().numpy().astype(np.int32)
        if return_step_logits:
            merged = [torch.cat([c[s] for c in step_logits_all], dim=0) for s in range(len(step_logits_all[0]))]
            return tokens, probs1, merged
        return tokens, probs1

    def _sample_chunk(self, cell: GridCell, probs1: torch.Tensor, seeds: list[int], keep_logits: bool):
        b = len(seeds)
        gens = make_generators(seeds, self.device)
        tok = sample_rows(probs1.expand(b, -1), gens)
        out, kept = [tok], []
        cache = self._tiled_cache(b) if self.mode == "kv" else None
        seq = self._prompt.expand(b, -1)
        with torch.no_grad():
            for _ in range(1, self.max_new_tokens):
                if self.mode == "kv":
                    logits = self.model(tok[:, None], return_type="logits", past_kv_cache=cache,
                                        attention_mask=torch.ones_like(tok[:, None]))[:, -1]
                else:
                    seq = torch.cat([seq, tok[:, None]], dim=1)
                    logits = self.model(seq, return_type="logits")[:, -1]
                if keep_logits:
                    kept.append(logits.float().clone())
                tok = sample_rows(transform_logits(logits, cell.temperature, cell.top_p), gens)
                out.append(tok)
        return torch.stack(out, dim=1), kept
