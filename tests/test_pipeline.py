"""Contracts between the three independently runnable pipeline stages."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from dynachron.np5 import frame_metrics, preprocess_images
from dynachron.trajectory_figure import read_trajectory, trajectory_figure
from dynachron.utils import get_project_root, load_config


def test_table_scripts_share_parquet_and_csv(tmp_path):
    pytest.importorskip("pyarrow")
    root = get_project_root()
    raw = tmp_path / "source.csv"
    raw.write_text(
        "sample_id,value,p_value\n001,7,.02\n002,9,.03\n003,5,.05\n004,,.01\n",
        encoding="utf-8",
    )
    cfg = load_config()
    cfg["project"]["mode"] = "full"
    cfg["paths"].update(
        raw_data=str(raw),
        processed_dir=str(tmp_path),
        results_dir=str(tmp_path),
        figures_dir=str(tmp_path),
    )
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for script in ("01_preprocess.py", "02_run_analysis.py", "03_plot_figures.py"):
        subprocess.run(
            [sys.executable, str(root / "scripts" / script), "--config", str(config)],
            check=True,
        )
    parquet = tmp_path / "clean_data.parquet"
    assert parquet.read_bytes()[:4] == b"PAR1"
    assert pd.read_parquet(parquet)["sample_id"].tolist() == ["001", "002", "003"]
    assert pd.read_csv(tmp_path / "main_metrics.csv", dtype={"sample_id": str})[
        "sample_id"
    ].tolist() == ["001", "002"]
    pdf = (tmp_path / "Fig1.pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    assert b"/Subtype /Image" not in pdf


def test_np5_png_pairs_and_target(tmp_path):
    pytest.importorskip("scipy.ndimage")

    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    y, x = np.mgrid[:72, :72]
    pixels = np.asarray(
        180 - 80 * np.exp(-((x - 32) ** 2 + (y - 41) ** 2) / 30), dtype=np.uint8
    )
    region = np.uint8((x - 32) ** 2 + (y - 41) ** 2 <= 36) * 255
    Image.fromarray(pixels).save(images / "00007.png")
    with pytest.raises(ValueError, match="same numeric frame IDs"):
        preprocess_images(images, masks)
    Image.fromarray(region).save(masks / "7.png")
    row = preprocess_images(images, masks).iloc[0]
    assert (row.frame_id, row.center_x_px, row.center_y_px) == (7, 32, 41)
    assert row.target.shape == (4096,)
    assert row.target.mean() == pytest.approx(0, abs=1e-12)
    assert np.linalg.norm(row.target) == pytest.approx(1)


def test_np5_metrics_and_figure_follow_original_frame_ids(tmp_path):
    # The fixture deliberately varies residue order and model order on disk.
    path = tmp_path / "cryostar_trajectory.pdb"
    frames = [14, 2, 5]
    blocks = []
    for model, fid in enumerate(frames, 1):
        blocks.extend([f"MODEL     {model:4d}", f"REMARK 950 FRAME_ID {fid}"])
        residues = [104, 105, 192, 193]
        if model == 2:
            residues.reverse()
        for serial, residue in enumerate(residues, 1):
            x, y, z = (residue / 8, residue % 3, fid * (residue >= 192))
            blocks.append(
                f"ATOM  {serial:5d}  CA  ALA X{residue:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
            )
        blocks.append("ENDMDL")
    path.write_text("\n".join([*blocks, "END", ""]), encoding="ascii")
    source = tmp_path / "refined.npz"
    np.savez(
        source,
        frame_ids=frames,
        candidate_ids=[48, 208, 16],
        pdb_model_ids=[4, 14, 2],
        cc_before=[0.2, 0.1, 0.3],
        cc_after=[0.3, 0.2, 0.4],
    )
    np.savez(
        tmp_path / "projection_check.npz",
        frame_ids=[5, 14, 2],
        cc_optimized=[0.4, 0.3, 0.2],
        cc_from_pdb=[0.40001, 0.29999, 0.2],
    )
    ids, coords, keys = read_trajectory(path)
    assert ids.tolist() == [2, 5, 14]
    assert coords.shape == (3, 4, 3)
    assert keys[0] == ("X", 104, "")
    index = frame_metrics(ids, source, path, tmp_path)
    assert index["candidate_md_frame"].tolist() == [208, 16, 48]
    np.testing.assert_allclose(index["cc_gain"], 0.1)
    assert (
        index.loc[0, "trajectory_sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    options = {"rrm1": ["X", 104, 105], "rrm2": ["X", 192, 193], "n_show": 2}
    fig = trajectory_figure(index.iloc[::-1], tmp_path, options)
    assert [ax.texts[0].get_text() for ax in fig.axes] == ["2", "14"]
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()
    buf = BytesIO()
    fig.savefig(buf, format="pdf")
    assert b"/Subtype /Image" not in buf.getvalue()
    with pytest.raises(ValueError, match="frame IDs"):
        trajectory_figure(index.iloc[1:], tmp_path, options)
    with pytest.raises(ValueError, match="SHA-256"):
        trajectory_figure(index.assign(trajectory_sha256="mismatch"), tmp_path, options)
    np.savez(
        tmp_path / "projection_check.npz",
        frame_ids=[2, 2, 14],
        cc_optimized=[0.2, 0.2, 0.3],
        cc_from_pdb=[0.2, 0.2, 0.3],
    )
    with pytest.raises(ValueError, match="frame ID must be unique"):
        frame_metrics(ids, source, path, tmp_path)
