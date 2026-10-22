"""One forward pass per item: store every raw tensor we may need, derive the rest offline.

Principle (design, section 4.6): save the tensors, apply SAEs / probes later. What is stored per
item, all float32, batch dimension removed:

* every hook in `extraction.hook_points` for EVERY layer and EVERY position (BOS included:
  position 0 is kept, analyses of SAE features must exclude it - it has ~12x the residual norm);
* `logits_last`: the last-position logits as the model emits them (Gemma: after the soft-cap).
  The sampler and the analytic measure M3 both start from exactly these numbers;
* `solution/<variant>`: token ids, teacher-forced log-probability (M1, also for multi-token
  solutions), rank and log-probability of the first token, and the same two quantities at EVERY
  layer through the logit lens (M2 is derived from the per-layer ranks).

Note on what "residual" means here: tensors come from TransformerLens' processed model
(`from_pretrained` defaults: layer-norm folding, weight centering). That is the same model the
SAE checks of step 2 used, and the logit lens is invariant to the centering; it is recorded in the
file attributes so nobody compares these tensors with raw HuggingFace activations by mistake.
"""

from __future__ import annotations

import time

import numpy as np
import torch

# `also_store` entries of the config that are plain hooks (the others are derived quantities).
ALSO_STORE_HOOKS = {
    "attention_patterns": "blocks.{L}.attn.hook_pattern",
    "mlp_hidden_post": "blocks.{L}.mlp.hook_post",
}


def build_hook_list(model, extraction_cfg: dict) -> list[str]:
    """Concrete hook names to cache. Fails immediately (first item, first minute) if the
    configuration names a hook this model does not have, instead of after hours of running."""
    hp = extraction_cfg["hook_points"]
    templates = list(hp["per_layer"]) + [ALSO_STORE_HOOKS[k] for k in extraction_cfg.get("also_store", [])
                                          if k in ALSO_STORE_HOOKS]
    names = [t.format(L=layer) for t in templates for layer in range(model.cfg.n_layers)]
    names += list(hp["once"])
    if "hook_pos_embed" in model.hook_dict:  # learned positions exist on GPT-2 only
        names.append("hook_pos_embed")
    unknown = [n for n in names if n not in model.hook_dict]
    if unknown:
        raise ValueError(f"hooks not found in {model.cfg.model_name}: {unknown[:5]} ... ({len(unknown)} in total)")
    return names


def rank_of(logits: torch.Tensor, token_id: int) -> int:
    return int((logits > logits[token_id]).sum()) + 1  # 1-based, ties count in the token's favour


def extract_item(model, tokens: torch.Tensor, hook_names: list[str], solution_ids: dict[str, list[int]],
                 primary: str, writer) -> dict:
    """Run the prompt, write everything through `writer` (an open ActivationWriter). Returns timings
    and the sanity flag lens_matches_output."""
    device = str(model.cfg.device)
    wanted = set(hook_names)
    n_layers = model.cfg.n_layers
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n in wanted)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_forward = time.perf_counter() - t0

    t1 = time.perf_counter()
    f = writer.file
    missing = [n for n in hook_names if n not in cache]
    if missing:
        raise RuntimeError(f"hooks requested but not produced by the forward pass: {missing[:5]}")
    for name in hook_names:
        writer.dataset(name, cache[name][0].float().cpu().numpy())
    writer.dataset("tokens", tokens[0].cpu().numpy().astype(np.int32))
    final = logits[0, -1].float()
    writer.dataset("logits_last", final.cpu().numpy())

    # Logit lens at the last position, every layer (Gemma: soft-capped, to match the output).
    resid_last = torch.stack([cache[f"blocks.{l}.hook_resid_post"][0, -1] for l in range(n_layers)]).float()
    with torch.no_grad():
        lens = model.unembed(model.ln_final(resid_last[None]))[0]
    cap = getattr(model.cfg, "output_logits_soft_cap", 0.0) or 0.0
    if cap > 0:
        lens = cap * torch.tanh(lens / cap)
    lens_logprob = torch.log_softmax(lens.double(), dim=-1)
    final_logprob = torch.log_softmax(final.double(), dim=-1)

    n_prompt = int(tokens.shape[1])
    group = f.create_group("solution")
    lens_ok = True
    for variant, ids in solution_ids.items():
        g = group.create_group(variant)
        first = ids[0]
        if len(ids) == 1:
            seq_logprob = float(final_logprob[first])
        else:
            # Teacher forcing: the logits at position (n_prompt - 1 + t) predict solution token t.
            full = torch.cat([tokens, torch.tensor([ids], device=tokens.device)], dim=1)
            with torch.no_grad():
                step = model(full)[0, n_prompt - 1:n_prompt - 1 + len(ids)].double()
            seq_logprob = float(sum(torch.log_softmax(step, dim=-1)[t, tid] for t, tid in enumerate(ids)))
        layer_ranks = ((lens > lens[:, first:first + 1]).sum(dim=1) + 1).cpu().numpy().astype(np.int32)
        g.create_dataset("lens_rank_first_token", data=layer_ranks)
        g.create_dataset("lens_logprob_first_token", data=lens_logprob[:, first].cpu().numpy().astype(np.float32))
        g.attrs["token_ids"] = np.array(ids, dtype=np.int64)
        g.attrs["n_tokens"] = len(ids)
        g.attrs["logprob_sequence"] = seq_logprob
        g.attrs["logprob_first_token"] = float(final_logprob[first])
        g.attrs["rank_first_token"] = rank_of(final, first)
        if variant == primary:
            lens_ok = int(layer_ranks[-1]) == rank_of(final, first)
    writer.attrs(n_prompt_tokens=n_prompt, lens_matches_output=bool(lens_ok), n_layers=n_layers,
                 hook_names=np.array(hook_names, dtype="S"), logits_soft_cap=float(cap))
    del cache, lens, lens_logprob
    return {"forward_s": t_forward, "write_s": time.perf_counter() - t1, "n_prompt_tokens": n_prompt,
            "lens_matches_output": bool(lens_ok)}
