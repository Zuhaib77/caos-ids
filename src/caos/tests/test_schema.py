"""
Unit tests for schema.py's column-canonicalisation logic — the piece that
fixes the device-index confound described in schema.py's module docstring.
Uses small synthetic column lists / DataFrames rather than the real dataset,
so these run fast and don't depend on Dataset/ being present.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from caos.schema import (
    parse_indexed_column, canonicalize_columns, apply_sar_schema,
)


def test_parse_indexed_column_simple():
    base, indexed = parse_indexed_column("cpu-load[0].usr")
    assert base == "cpu-load.usr"
    assert indexed is True


def test_parse_indexed_column_dotted_prefix():
    base, indexed = parse_indexed_column("network.net-dev[1].txpck")
    assert base == "network.net-dev.txpck"
    assert indexed is True


def test_parse_indexed_column_high_index():
    base, indexed = parse_indexed_column("interrupts[11].all")
    assert base == "interrupts.all"
    assert indexed is True


def test_parse_non_indexed_column_passthrough():
    base, indexed = parse_indexed_column("memory.active")
    assert base == "memory.active"
    assert indexed is False


def test_canonicalize_merges_multiple_device_indices():
    cols = ["network.net-dev[0].txpck", "network.net-dev[1].txpck",
            "network.net-dev[2].txpck", "memory.active", "paging.fault"]
    canon = canonicalize_columns(cols)
    assert set(canon.keys()) == {"network.net-dev.txpck", "memory.active", "paging.fault"}
    assert canon["network.net-dev.txpck"]["indexed"] is True
    assert len(canon["network.net-dev.txpck"]["raw_cols"]) == 3
    assert canon["memory.active"]["indexed"] is False


def test_device_count_invariance_across_archs():
    """
    The exact bug this schema fixes: one arch with 2 NICs, another with 4.
    After canonicalisation, both produce the SAME set of column names.
    """
    cols_2nic = ["network.net-dev[0].txpck", "network.net-dev[1].txpck", "memory.active"]
    cols_4nic = ["network.net-dev[0].txpck", "network.net-dev[1].txpck",
                 "network.net-dev[2].txpck", "network.net-dev[3].txpck", "memory.active"]
    canon_2 = canonicalize_columns(cols_2nic)
    canon_4 = canonicalize_columns(cols_4nic)
    assert set(canon_2.keys()) == set(canon_4.keys())  # same canonical schema
    assert len(canon_2["network.net-dev.txpck"]["raw_cols"]) == 2
    assert len(canon_4["network.net-dev.txpck"]["raw_cols"]) == 4  # different raw arity, fine


def test_apply_sar_schema_produces_device_invariant_values():
    schema = {
        "sar_passthrough_features": ["memory.active"],
        "sar_indexed_bases": ["network.net-dev.txpck"],
    }
    # Arch A: 2 NICs with known values
    df_a = pd.DataFrame({
        "network.net-dev[0].txpck": [10, 20],
        "network.net-dev[1].txpck": [30, 40],
        "memory.active": [100, 200],
    })
    out_a = apply_sar_schema(df_a, schema)
    assert list(out_a.columns) == [
        "memory.active",
        "network.net-dev.txpck__sum", "network.net-dev.txpck__mean", "network.net-dev.txpck__max",
    ]
    assert out_a["network.net-dev.txpck__sum"].tolist() == [40, 60]
    assert out_a["network.net-dev.txpck__mean"].tolist() == [20, 30]
    assert out_a["network.net-dev.txpck__max"].tolist() == [30, 40]

    # Arch B: 4 NICs, different device count entirely
    df_b = pd.DataFrame({
        "network.net-dev[0].txpck": [1, 1],
        "network.net-dev[1].txpck": [2, 2],
        "network.net-dev[2].txpck": [3, 3],
        "network.net-dev[3].txpck": [4, 4],
        "memory.active": [50, 50],
    })
    out_b = apply_sar_schema(df_b, schema)
    # Same column SET as arch A despite different raw device count
    assert set(out_b.columns) == set(out_a.columns)
    assert out_b["network.net-dev.txpck__sum"].tolist() == [10, 10]
    assert out_b["network.net-dev.txpck__mean"].tolist() == [2.5, 2.5]
    assert out_b["network.net-dev.txpck__max"].tolist() == [4, 4]


def test_apply_sar_schema_raises_on_missing_passthrough_column():
    schema = {"sar_passthrough_features": ["does.not.exist"], "sar_indexed_bases": []}
    df = pd.DataFrame({"memory.active": [1, 2]})
    with pytest.raises(KeyError):
        apply_sar_schema(df, schema)


def test_apply_sar_schema_raises_on_missing_indexed_base():
    schema = {"sar_passthrough_features": [], "sar_indexed_bases": ["ghost.metric"]}
    df = pd.DataFrame({"memory.active": [1, 2]})
    with pytest.raises(KeyError):
        apply_sar_schema(df, schema)
