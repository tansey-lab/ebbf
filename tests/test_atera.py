"""Tests for reading 10x Atera output and converting it to SpatialData (ebbf.data.atera).

The fixture writes a tiny Atera directory with the same zarr layout as real Atera output
(RnaDataset 6.x transcripts in grid tiles, CellSegmentationDataset polygon sets, an AnnData
zarr cell_feature_matrix), each zipped like the instrument's *.zarr.zip files.
"""

import json
import os
import shutil

import numpy as np
import polars as pl
import pytest
import zarr

from ebbf.data import atera
from ebbf.data.formats import load_cell_boundaries, load_nucleus_boundaries
from ebbf.data.st_dataset import _load_spatialdata, detect_input_format

GENES = ["GENE_A", "GENE_B", "NegControlProbe_00001"]
# codeword -> gene index; codeword 3 is a deprecated codeword of GENE_A
CW_GENE = [0, 1, 2, 0]
CAT_COLS = [
    "is_gene",
    "is_negative_control_codeword",
    "is_negative_control_probe",
    "is_unassigned_codeword",
    "is_predesigned_gene",
    "is_deprecated_codeword",
    "is_custom_gene",
    "is_genomic_control",
    "is_boosted_gene",
]
CW_CATS = np.zeros((4, 9), dtype=bool)
CW_CATS[[0, 1], 0] = True  # is_gene
CW_CATS[[0, 1], 4] = True  # predesigned
CW_CATS[2, 2] = True  # negative control probe
CW_CATS[3, 5] = True  # deprecated
# cells: prefixes 1, 2, 3 (suffix 1) -> aaaaaaab-1, aaaaaaac-1, aaaaaaad-1
CELL_PREFIX = np.array([1, 2, 3], dtype=np.uint32)
CELL_IDS = ["aaaaaaab-1", "aaaaaaac-1", "aaaaaaad-1"]
UNASSIGNED = atera.UNASSIGNED_SUFFIX


def _square(x0, y0, size, n_vertices, max_vertices=6):
    """Flat (x, y, x, y, ...) square padded with the last vertex, as Atera stores it."""
    pts = [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)][:n_vertices]
    pts += [pts[-1]] * (max_vertices - len(pts))
    return np.array(pts, dtype=np.float32).ravel()


def _write_zip(path, build):
    """Build a zarr v2 group with ``build(group)`` and zip it like *.zarr.zip."""
    tmp = str(path) + ".dir"
    root = zarr.open_group(tmp, mode="w", zarr_format=2)
    build(root)
    shutil.make_archive(str(path), "zip", tmp)
    os.rename(str(path) + ".zip", path)
    shutil.rmtree(tmp)


def _arr(group, name, data, attrs=None):
    a = group.create_array(name, shape=data.shape, dtype=data.dtype)
    a[...] = data
    if attrs:
        a.attrs.update(attrs)
    return a


@pytest.fixture
def atera_dir(tmp_path):
    d = tmp_path / "atera_out"
    d.mkdir()
    (d / "experiment.spatial").write_text(json.dumps({"analysis_sw_version": "atera-test"}))

    # two tiles; tile "1,0" transcripts listed in an order that is not spatial
    tiles = {
        "0,0": dict(
            loc=[[10, 10, 1], [600, 20, 1], [12, 11, 1], [300, 300, 1]],
            cw=[0, 1, 2, 3],
            cell=[(1, 1), (2, 1), (1, 1), (0xFFFFFFFF, UNASSIGNED)],
            nuc=[1, 0, 1, 0],
            qv=[40, 30, 10, 25],
        ),
        "1,0": dict(
            loc=[[2100, 50, 2], [2010, 40, 2]],
            cw=[1, 0],
            cell=[(3, 1), (3, 1)],
            nuc=[1, 1],
            qv=[40, 40],
        ),
    }

    def build_tx(root):
        root.attrs.update(
            {
                "name": "RnaDataset",
                "major_version": 6,
                "gene_names": GENES,
                "codeword_gene_mapping": CW_GENE,
                "codeword_gene_names": [GENES[g] for g in CW_GENE],
                "spatial_units": "micron",
            }
        )
        _arr(root, "codeword_category", CW_CATS, {"column_names": CAT_COLS})
        grid = root.create_group("grid")
        grid.attrs.update({"grid_keys": list(tiles), "grid_size": 2000.0})
        for key, t in tiles.items():
            g = grid.create_group(key)
            _arr(g, "location", np.array(t["loc"], dtype=np.float32))
            _arr(g, "codeword_identity", np.array(t["cw"], dtype=np.uint32)[:, None])
            _arr(g, "cell_id", np.array(t["cell"], dtype=np.uint32))
            _arr(g, "overlaps_nucleus", np.array(t["nuc"], dtype=np.uint8)[:, None])
            _arr(g, "quality_score", np.array(t["qv"], dtype=np.float16)[:, None])

    def build_cells(root):
        root.attrs.update({"polygon_set_names": ["nucleus", "cell"], "number_cells": 3})
        _arr(root, "cell_id", np.stack([CELL_PREFIX, np.ones(3, np.uint32)], axis=1))
        ps = root.create_group("polygon_sets")
        # nuclei: cell 0 has two (small, then large), cell 1 one, cell 2 none
        nuc = ps.create_group("0")
        _arr(nuc, "cell_index", np.array([0, 0, 1], dtype=np.uint32))
        _arr(nuc, "num_vertices", np.array([4, 4, 3], dtype=np.int32))
        _arr(
            nuc,
            "vertices",
            np.stack([_square(9, 9, 1, 4), _square(5, 5, 8, 4), _square(598, 18, 4, 3)]),
        )
        cell = ps.create_group("1")
        _arr(cell, "cell_index", np.array([0, 1, 2], dtype=np.uint32))
        _arr(cell, "num_vertices", np.array([4, 4, 4], dtype=np.int32))
        _arr(
            cell,
            "vertices",
            np.stack([_square(0, 0, 20, 4), _square(590, 10, 20, 4), _square(2000, 30, 120, 4)]),
        )

    def build_matrix(root):
        # features: GENE_A, GENE_B (Gene Expression), NegControlProbe (control)
        x = root.create_group("X")
        x.attrs.update({"encoding-type": "csr_matrix", "shape": [3, 3]})
        _arr(x, "data", np.array([1, 1, 1, 1], dtype=np.int32))
        _arr(x, "indices", np.array([0, 1, 0, 1], dtype=np.int32))
        _arr(x, "indptr", np.array([0, 1, 2, 4], dtype=np.int32))
        obs = root.create_group("obs")
        obs.create_array("barcode", shape=(3,), dtype=str)[...] = np.array(CELL_IDS)
        _arr(obs, "transcript_counts", np.array([1, 1, 2], dtype=np.int64))
        var = root.create_group("var")
        var.create_array("feature_name", shape=(3,), dtype=str)[...] = np.array(GENES)
        var.create_array("feature_id", shape=(3,), dtype=str)[...] = np.array(["E1", "E2", "C1"])
        ft = var.create_group("feature_type")
        ft.create_array("categories", shape=(2,), dtype=str)[...] = np.array(
            ["Gene Expression", "Negative Control Probe"]
        )
        _arr(ft, "codes", np.array([0, 0, 1], dtype=np.int8))

    _write_zip(d / "transcripts.zarr.zip", build_tx)
    _write_zip(d / "cells.zarr.zip", build_cells)
    _write_zip(d / "cell_feature_matrix.zarr.zip", build_matrix)
    return str(d)


def test_encode_cell_ids():
    out = atera.encode_cell_ids(
        np.array([25465, 1, 0xFFFFFFFF], np.uint32), np.array([1, 2, UNASSIGNED], np.uint32)
    )
    assert out.tolist() == ["aaaagdhj-1", "aaaaaaab-2", "UNASSIGNED"]


def test_raw_atera_dir_is_detected_with_conversion_hint(atera_dir):
    assert atera.is_atera_dir(atera_dir)
    with pytest.raises(ValueError, match="ebbf-convert-atera"):
        detect_input_format(atera_dir)


def test_read_tile_columns_and_order(atera_dir):
    tx = os.path.join(atera_dir, "transcripts.zarr.zip")
    df = atera.read_tile(tx, "0,0", 0)
    # 250 µm blocks, y-major: (10,10) and (12,11) share block (0,0); (600,20) is block (0,2);
    # (300,300) is block (1,1)
    assert df["x"].tolist() == [10, 12, 600, 300]
    assert df["feature_name"].tolist() == ["GENE_A", "NegControlProbe_00001", "GENE_B", "GENE_A"]
    assert df["cell_id"].tolist() == ["aaaaaaab-1", "aaaaaaab-1", "aaaaaaac-1", "UNASSIGNED"]
    assert df["is_gene"].tolist() == [True, False, True, False]
    assert df["codeword_category"].tolist() == [
        "predesigned_gene",
        "negative_control_probe",
        "predesigned_gene",
        "deprecated_codeword",
    ]
    assert df["transcript_id"].tolist() == [0, 2, 1, 3]  # tile 0: row within tile
    assert df["qv"].tolist() == [40, 10, 30, 25]
    assert df.index.tolist() == [0, 1, 2, 3]
    df1 = atera.read_tile(tx, "1,0", 1, index_start=4)
    assert df1.index.tolist() == [4, 5]
    assert df1["transcript_id"].tolist() == [(1 << 32) | 1, (1 << 32) | 0]


def test_convert_round_trips_through_pipeline_loaders(atera_dir, tmp_path):
    out = str(tmp_path / "sample.zarr")
    atera.convert_atera_to_spatialdata(atera_dir, out, n_threads=2)
    assert detect_input_format(out) == "spatialdata"

    points, nucs, cells, mapping = _load_spatialdata(out)
    assert mapping == {"x": "x", "y": "y"}
    tx = pl.read_parquet(os.path.join(out, "points/transcripts/points.parquet"))
    assert tx.height == 6
    assert tx["transcript_id"].n_unique() == 6
    assert set(tx.columns) >= {
        "x",
        "y",
        "transcript_id",
        "feature_name",
        "cell_id",
        "overlaps_nucleus",
        "is_gene",
        "qv",
    }
    assert tx["feature_name"].dtype == pl.String
    assert tx["cell_id"].dtype == pl.String

    # largest of cell 0's two nuclei kept; cell 2 has no nucleus
    assert sorted(nucs.index) == ["aaaaaaab-1", "aaaaaaac-1"]
    assert nucs.loc["aaaaaaab-1"].geometry.area == pytest.approx(64)
    assert sorted(cells.index) == CELL_IDS
    assert load_nucleus_boundaries(out).index.tolist() == nucs.index.tolist()
    assert load_cell_boundaries(out).index.tolist() == cells.index.tolist()

    import spatialdata

    sd = spatialdata.read_zarr(out)
    table = sd.tables["table"]
    assert table.var_names.tolist() == ["GENE_A", "GENE_B"]  # control feature dropped
    assert table.obs["cell_id"].tolist() == CELL_IDS
    assert np.asarray(table.X.sum(axis=1)).ravel().tolist() == [1, 1, 2]
