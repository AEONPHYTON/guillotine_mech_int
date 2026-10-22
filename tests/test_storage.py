"""Resume logic: these functions decide whether hours of computation are trusted or redone,
so the failure modes (interrupted write, truncated file, wrong row count) are tested explicitly."""

import numpy as np
import pandas as pd
import pytest

from guillomi.storage import (ActivationWriter, h5_is_complete, merge_parts, parquet_n_rows,
                              write_parquet_atomic)


def test_interrupted_hdf5_never_appears_under_the_final_name(tmp_path):
    path = tmp_path / "item.h5"
    with pytest.raises(RuntimeError):
        with ActivationWriter(path) as w:
            w.dataset("x", np.zeros(3, dtype=np.float32))
            raise RuntimeError("simulated crash")
    assert not path.exists() and not (tmp_path / "item.h5.tmp").exists()
    assert not h5_is_complete(path)


def test_completed_hdf5_is_complete_and_leaves_no_tmp(tmp_path):
    path = tmp_path / "item.h5"
    with ActivationWriter(path) as w:
        w.dataset("x", np.arange(4, dtype=np.float32))
    assert h5_is_complete(path) and not (tmp_path / "item.h5.tmp").exists()


def test_stale_tmp_from_a_previous_crash_is_replaced(tmp_path):
    path = tmp_path / "item.h5"
    (tmp_path / "item.h5.tmp").write_bytes(b"garbage")
    with ActivationWriter(path) as w:
        w.dataset("x", np.zeros(2, dtype=np.float32))
    assert h5_is_complete(path)


def test_truncated_or_garbage_hdf5_is_not_trusted(tmp_path):
    bad = tmp_path / "bad.h5"
    bad.write_bytes(b"not an hdf5 file")
    assert not h5_is_complete(bad)


def test_parquet_row_count_detects_damage_and_missing_files(tmp_path):
    p = tmp_path / "part.parquet"
    assert parquet_n_rows(p) is None
    write_parquet_atomic(pd.DataFrame({"run_id": ["a", "b", "c"]}), p)
    assert parquet_n_rows(p) == 3
    p.write_bytes(p.read_bytes()[:20])  # truncated file
    assert parquet_n_rows(p) is None


def test_merge_checks_row_count_and_duplicates_and_removes_parts(tmp_path):
    parts = []
    for i in range(2):
        p = tmp_path / "x.parts" / f"T{i}.parquet"
        write_parquet_atomic(pd.DataFrame({"run_id": [f"{i}-{j}" for j in range(3)]}), p)
        parts.append(p)
    final = tmp_path / "x.parquet"
    with pytest.raises(RuntimeError):
        merge_parts(parts, final, expected_rows=7)
    assert not final.exists() and all(p.exists() for p in parts)  # a failed merge destroys nothing
    merge_parts(parts, final, expected_rows=6)
    assert parquet_n_rows(final) == 6 and not any(p.exists() for p in parts)
