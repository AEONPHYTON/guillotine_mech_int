"""Files, atomic writes and the "is this unit really complete?" checks that make a run resumable.

Resume philosophy
-----------------
A crash, a power cut or a Ctrl-C can happen at any moment, including in the middle of writing a
file. Three rules make the next start safe, with no manual cleanup:

1. Nothing is ever written directly under its final name. Data goes to `<name>.tmp`, and only a
   finished file is renamed (`os.replace` is atomic on the same volume, also on Windows). A final
   name therefore always points to a complete write.
2. A file is trusted only after it has been checked, not because it exists: the HDF5 file carries
   a `complete` attribute written LAST, and each Parquet part must contain exactly the number of
   rows its cell block should have. A file that fails the check is discarded and recomputed.
3. The smallest saved unit of generation is a BLOCK (one temperature = 10 cells x 100 rows, plus
   the single greedy cell), so an interruption loses at most one block of one item.

The progress tracker (guillomi/checkpoint.py) is only a fast index of finished items; the files
decide. If the tracker says "done" and a file is missing or damaged, the item is redone.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import h5py
import numpy as np

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- paths
def activation_path(out_root: Path, model: str, variant: str, prompt_id: str) -> Path:
    return out_root / "activations" / model / variant / f"{prompt_id}.h5"


def generation_dir(out_root: Path, model: str, variant: str, category: str) -> Path:
    return out_root / "generations" / model / variant / category


def final_generation_path(gen_dir: Path, prompt_id: str) -> Path:
    return gen_dir / f"{prompt_id}.parquet"


def part_path(gen_dir: Path, prompt_id: str, temperature: float) -> Path:
    return gen_dir / f"{prompt_id}.parts" / f"T{temperature:.1f}.parquet"


def item_key(model: str, variant: str, category: str, prompt_id: str) -> str:
    return f"{model}__{variant}__{category}__{prompt_id}"


# ----------------------------------------------------------------------------- metadata
def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run_metadata(root: Path, seed_master: int, device: str, dtype: str) -> dict:
    """Everything needed to say later which code and libraries produced a file."""
    versions = {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__}
    # Versions come from the installed distributions, not from `module.__version__`: transformer_lens has
    # no such attribute, so every file of the first production run (Oct 2026) says "unknown" for it
    # (the pinned version in requirements-lock.txt is 3.5.1).
    for name, dist in (("torch", "torch"), ("transformer_lens", "transformer-lens"), ("pandas", "pandas"),
                       ("pyarrow", "pyarrow"), ("sae_lens", "sae-lens")):
        try:
            versions[name] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    dirty = _git(root, "status", "--porcelain")
    return {"git_hash": _git(root, "rev-parse", "HEAD"), "git_dirty": bool(dirty and dirty != "unknown"),
            "versions": versions, "seed_master": seed_master, "device": device, "dtype": dtype,
            "platform": platform.platform(), "argv": " ".join(sys.argv)}


# ----------------------------------------------------------------------------- HDF5
def h5_is_complete(path: Path) -> bool:
    """True only for a readable file whose `complete` attribute (the last thing written) is set."""
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            return bool(f.attrs.get("complete", False))
    except Exception:
        logger.warning("Unreadable HDF5 file %s: it will be rewritten.", path)
        return False


class ActivationWriter:
    """Writes one item to `<path>.tmp`; `complete=True` is the last write; then an atomic rename.

    Used as a context manager: if the block raises, the tmp file is removed and the final name is
    never created."""

    def __init__(self, path: Path):
        self.path = path
        self.tmp = path.with_name(path.name + ".tmp")

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.tmp.exists():
            self.tmp.unlink()  # leftover of an interrupted run
        self._f = h5py.File(self.tmp, "w")
        self._f.attrs["complete"] = False
        return self

    def dataset(self, name: str, array: np.ndarray, **kwargs) -> None:
        self._f.create_dataset(name, data=array, **kwargs)

    def attrs(self, **values) -> None:
        for k, v in values.items():
            self._f.attrs[k] = v

    @property
    def file(self) -> h5py.File:
        return self._f

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self._f.attrs["complete"] = True  # LAST write
            self._f.close()
        finally:
            if exc_type is None:
                os.replace(self.tmp, self.path)
            elif self.tmp.exists():
                self.tmp.unlink()
        return False


# ----------------------------------------------------------------------------- Parquet
def parquet_n_rows(path: Path) -> int | None:
    """Row count from the footer, or None if the file is missing or damaged."""
    if not path.exists():
        return None
    try:
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows
    except Exception:
        logger.warning("Unreadable Parquet file %s: it will be rewritten.", path)
        return None


def write_parquet_atomic(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    df.to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, path)


def write_json_atomic(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def merge_parts(parts: list[Path], final: Path, expected_rows: int) -> None:
    """Concatenate the block files in grid order into the item file, verify, then drop the parts."""
    import pandas as pd

    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    if len(df) != expected_rows:
        raise RuntimeError(f"{final.name}: merged {len(df)} rows, expected {expected_rows}")
    if df["run_id"].duplicated().any():
        raise RuntimeError(f"{final.name}: duplicated run_id after merge")
    write_parquet_atomic(df, final)
    if parquet_n_rows(final) != expected_rows:
        raise RuntimeError(f"{final.name}: written file failed the row-count check")
    for p in parts:
        p.unlink()
    try:
        parts[0].parent.rmdir()
    except OSError:
        pass
