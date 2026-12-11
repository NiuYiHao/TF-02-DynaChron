"""Small deterministic NP5 fixtures, kept independent of any private movie."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from dynachron.trajectory_figure import read_trajectory
from dynachron.utils import get_project_root, load_config


def test_archived_orientation_seed():
    pytest.importorskip("scipy")
    from dynachron.matching import sampled_views  # noqa: PLC0415 - optional SciPy

    expected = [
        [-0.4664778033054724, -0.6605794616303768, 0.5882458957743968],
        [-0.04750342873593649, 0.6827850008080607, 0.729073430410042],
        [-0.8832564085709376, 0.31215287527693547, -0.3498838366868513],
    ]
    np.testing.assert_allclose(sampled_views(384, 43)[0], expected, atol=1e-12, rtol=0)


def test_known_camera_roundtrip(tmp_path):
    pytest.importorskip("scipy")
    from dynachron import trajectory  # noqa: PLC0415 - optional SciPy
    from dynachron.matching import project  # noqa: PLC0415 - optional SciPy

    ids = np.array([0, 17])
    ref = np.array([[-3.0, 1, 0], [2, 1, 0], [0, -3, 2], [5, 1, 1], [7, 2, 0]])
    coords = np.stack([ref, ref + np.array([1, -2, 3])])
    coords[1, 3:] += [0.5, 2, -1]
    rotations = np.array([np.eye(3), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]])
    shifts = np.array([[0.5, -0.25], [-0.5, 0.75]])
    pixel = 1.3
    images = np.stack(
        [
            project(x @ r.T + np.r_[s * pixel, 0.0], pixel)
            for x, r, s in zip(coords, rotations, shifts, strict=True)
        ]
    )
    archive = tmp_path / "refined.npz"
    np.savez(
        archive,
        frame_ids=ids,
        coords_A=coords,
        frame0_reference_A=ref,
        rotations=rotations,
        shifts_xy_px=shifts,
        cc_after=(images * images).sum((1, 2)),
        pixel_size_A=pixel,
        chain_ids=["A"] * 5,
        residue_ids=[1, 2, 3, 4, 5],
        residue_names=["ALA"] * 5,
        insertion_codes=[""] * 5,
    )
    track = trajectory.load_refined(archive, "CryoSTAR", ids)
    region = ("A", 1, 3)
    path = tmp_path / "trajectory.pdb"
    trajectory.write_trajectory(
        path,
        "CryoSTAR",
        ids,
        track,
        trajectory.initial_rrm1(track, region),
        "CryoSTAR",
        region,
    )
    _, scores, xyz_error = trajectory.check_trajectory(
        path, "CryoSTAR", track, ids, images
    )
    np.testing.assert_allclose(scores, 1, atol=1e-5, rtol=0)
    assert xyz_error.max() <= np.sqrt(3) * 0.0005 + 1e-7
    _, aligned, _ = read_trajectory(path)
    np.testing.assert_allclose(aligned[:, :3], np.stack([ref[:3], ref[:3]]), atol=0.001)
    np.testing.assert_allclose(
        aligned[1, 3:] - aligned[0, 3:], np.tile([0.5, 2, -1], (2, 1)), atol=0.001
    )


def _candidate_file(path: Path) -> None:
    n = np.arange(414)
    coords = np.column_stack(
        [17 * np.cos(n * 0.087), 13 * np.sin(n * 0.103), 0.2 * (n % 83) - 8]
    )
    with path.open("w", encoding="ascii") as out:
        for model in range(1, 33):
            out.write(f"MODEL     {model:4d}\n")
            for atom, (x, y, z) in enumerate(coords, 1):
                perturbed_x = x + model * 0.025 * np.sin(atom * 0.7)
                out.write(
                    f"ATOM  {atom:5d}  CA  ALA X{atom:4d}    {perturbed_x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
                )
            out.write("ENDMDL\n")
        out.write("END\n")


def test_np5_scripts_from_png_to_trajectory_figure(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    pytest.importorskip("scipy")
    cfg = load_config("configs/np5.yaml")
    paths = cfg["paths"]
    for key in ("image_dir", "mask_dir", "processed_dir", "results_dir", "figures_dir"):
        path = tmp_path / key
        path.mkdir()
        paths[key] = str(path)
    library = tmp_path / "library.pdb"
    _candidate_file(library)
    paths["candidate_library"] = str(library)
    cfg["model"].update(
        n_views=2, check_archive=False, steps_per_template=1, batch_size=2
    )
    cfg["model"]["pose_search"].update(max_evaluations=16)
    config_file = tmp_path / "np5.yaml"
    config_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    y, x = np.mgrid[:74, :74]
    for fid, dx in ((7, 3), (0, 0)):
        radius = (x - 35 - dx) ** 2 + (y - 38) ** 2
        pixels = (
            190
            - 70 * np.exp(-radius / 45)
            - 10 * np.exp(-((x - 38) ** 2 + (y - 40) ** 2) / 16)
        ).astype(np.uint8)
        Image.fromarray(pixels).save(Path(paths["image_dir"]) / f"{fid:05d}.png")
        Image.fromarray(np.uint8(radius < 36) * 255).save(
            Path(paths["mask_dir"]) / f"{fid}.png"
        )
    for script in ("01_preprocess.py", "02_run_analysis.py", "03_plot_figures.py"):
        subprocess.run(
            [
                sys.executable,
                str(get_project_root() / "scripts" / script),
                "--config",
                str(config_file),
            ],
            check=True,
        )
    parquet = pd.read_parquet(Path(paths["processed_dir"]) / "clean_data.parquet")
    assert parquet["frame_id"].tolist() == [0, 7]
    assert np.asarray(parquet.loc[0, "target"]).shape == (64 * 64,)
    results = Path(paths["results_dir"])
    metrics = pd.read_csv(results / "main_metrics.csv")
    assert metrics["frame_id"].tolist() == [0, 7]
    relative = metrics.loc[0, "trajectory_pdb"]
    assert isinstance(relative, str)
    pdb = results / relative
    ids, coords, _ = read_trajectory(pdb)
    assert ids.tolist() == [0, 7]
    assert coords.shape == (2, 414, 3)
    np.testing.assert_allclose(
        metrics["cc_after"], metrics["cc_from_pdb"], atol=1e-4, rtol=0
    )
    assert sorted(p.name for p in (pdb.parent / "projections").glob("*.png")) == [
        "cryostar_frame_00000.png",
        "cryostar_frame_00007.png",
    ]
    pdf = (Path(paths["figures_dir"]) / "Fig1.pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    assert b"/Subtype /Image" not in pdf
