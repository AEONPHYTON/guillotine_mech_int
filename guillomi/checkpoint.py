"""Resume support: remember which units of work are complete.

A unit is identified by a key such as ``<model>__<variant>__<category>__<prompt_id>``
(the *variant* must be part of the key, otherwise a second prompt format
would be silently skipped as "already done").

``mark_done`` must be called only AFTER every artefact of the unit (activation
file, generation table) has been written and closed. Writes are atomic
(temp file + rename) so a crash cannot corrupt a good checkpoint.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ProgressTracker:
    def __init__(self, output_dir: Path, name: str):
        self.path = output_dir / f"{name}_progress.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        self._completed: set[str] = set()
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                self._completed = set(json.load(f).get("completed_keys", []))
            logger.info("Checkpoint %s: %d units already complete.", self.path.name, len(self._completed))

    def is_done(self, key: str) -> bool:
        return key in self._completed

    def mark_done(self, key: str) -> None:
        self._completed.add(key)
        tmp = self.path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"completed_keys": sorted(self._completed)}, f, indent=2)
        tmp.replace(self.path)
