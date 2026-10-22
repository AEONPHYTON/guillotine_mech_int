"""Deterministic, order-independent seed derivation.

Why this replaces the old SeedManager
--------------------------------------
The previous implementation handed out ``SeedSequence.spawn()`` children in
the order in which keys were *first seen*. A seed therefore depended on the
call order, not on the key: after a resume (checkpointed prompts are skipped,
so their keys are never requested) the remaining prompts received different
seeds than in a clean run. Regenerating "run X" from its key was not
reproducible.

Here the seed is a pure function of (seed_master, key): the key is hashed
with BLAKE2b (128 bit) and the four 32-bit words become the ``spawn_key`` of
a ``SeedSequence``. Two further decisions:

* the final seed is 64 bit (two uint32 words), because ``torch.Generator``
  accepts it. With 32-bit seeds, ~900k draws (60 items x 151 cells x 100
  iterations) would produce ~100 expected collisions by the birthday
  paradox, which is exactly what happened with the first implementation;
* ``verify_no_collisions`` stays as a cheap sanity check on the seeds that
  were actually issued.
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np

logger = logging.getLogger(__name__)


def _key_words(key: str) -> tuple[int, ...]:
    """Hash a string key into four 32-bit words (stable across runs/platforms)."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    return tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4))


class SeedManager:
    def __init__(self, seed_master: int):
        self.seed_master = seed_master
        self._issued: dict[str, int] = {}

    @staticmethod
    def make_key(*parts: object) -> str:
        """Canonical key. Every component that identifies a run must be part
        of it (model, variant, category, prompt, T, top_p, top_k, iteration)
        or two different runs would share a seed by construction."""
        return "|".join(str(p) for p in parts)

    def get_seed(self, *parts: object) -> int:
        key = self.make_key(*parts)
        if key in self._issued:
            return self._issued[key]
        seq = np.random.SeedSequence(entropy=self.seed_master, spawn_key=_key_words(key))
        hi, lo = seq.generate_state(2, dtype=np.uint32)
        seed = (int(hi) << 32) | int(lo)
        self._issued[key] = seed
        return seed

    def verify_no_collisions(self) -> bool:
        seeds = list(self._issued.values())
        ok = len(set(seeds)) == len(seeds)
        if ok:
            logger.info("No seed collisions among %d issued seeds.", len(seeds))
        else:
            logger.error("Seed collision: %d issued, %d unique.", len(seeds), len(set(seeds)))
        return ok
