"""Fit template groups, persist checkpoints, and verify saved coordinates."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .cryostar import NP5Projector, fit_group
from .matching import project, reproject, sampled_views
from .utils import save_npz

if TYPE_CHECKING:
    from pathlib import Path

    from .cryostar import RefinementSettings
    from .matching import Array
    from .trajectory import Region


def run_star(
    images: Array,
    starts: dict[str, Array],
    models: Array,
    residue_keys: Array,
    library: Path,
    output_dir: Path,
    pixel_a: float,
    settings: RefinementSettings,
    label: str = "NP5",
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    projector = NP5Projector(pixel_a).to(device)
    ids = starts["frame_ids"]
    serial = starts["pdb_model_ids"]
    chains = np.array([key[4] for key in residue_keys])
    numbers = np.array([int(key[5:9]) for key in residue_keys])
    config = {
        "method": "CryoSTAR atom VAE/E3; NP5 projection",
        "protocol": "NP5-star-v2",
        "steps_per_template": settings.steps,
        "batch": settings.batch,
        "seed": settings.seed,
        "lr": settings.lr,
        "pixel_size_A": pixel_a,
        "torch": str(torch.__version__),
        "device": str(device),
        "training_label": label,
        "readout": "posterior mean; final step",
    }
    config_text = json.dumps(config, sort_keys=True)
    digest = hashlib.sha256(config_text.encode())
    for array in (
        ids,
        serial,
        starts["candidate_ids"],
        starts["cc"],
        images,
        models,
        starts["rotations"],
        starts["shifts_xy_px"],
        residue_keys,
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    run_key = digest.hexdigest()
    folder = output_dir / "cryostar" / f"{label}_s{settings.steps}_{run_key[:10]}"
    coords = np.empty((len(ids), models.shape[1], 3), dtype=np.float32)
    cc0, cc1 = np.empty(len(ids)), np.empty(len(ids))
    groups = np.unique(serial)
    for model_id in groups:
        rows = np.flatnonzero(serial == model_id)
        group_path = folder / f"model_{model_id:02d}.npz"
        if group_path.is_file():
            with np.load(group_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["frame_ids"], ids[rows])
                if str(np.asarray(saved["run_key"]).item()) != run_key:
                    msg = f"请核对已有分组文件 {group_path.name}"
                    raise ValueError(msg)
                xyz, before, after = (
                    saved[k] for k in ("coords_A", "cc_step0", "cc_final")
                )
        else:
            xyz, before, after = fit_group(
                images[rows],
                starts["rotations"][rows],
                starts["shifts_xy_px"][rows],
                models[model_id - 1],
                starts["cc"][rows],
                chains,
                numbers,
                projector,
                settings,
            )
            save_npz(
                group_path,
                frame_ids=ids[rows],
                run_key=run_key,
                coords_A=xyz,
                cc_step0=before,
                cc_final=after,
            )
        if (
            xyz.shape != (len(rows), models.shape[1], 3)
            or before.shape != (len(rows),)
            or after.shape != (len(rows),)
            or not all(np.isfinite(a).all() for a in (xyz, before, after))
        ):
            msg = f"模板组 {model_id} 的坐标或 CC 需要核对"
            raise ValueError(msg)
        coords[rows], cc0[rows], cc1[rows] = xyz, before, after

    # 由保存精度的分子坐标和固定姿态，独立用匹配阶段的 NumPy 投影器复算最终 CC。
    scores = np.array(
        [
            np.sum(im * reproject(xyz.astype(np.float64), rot, shift, pixel_a))
            for im, xyz, rot, shift in zip(
                images, coords, starts["rotations"], starts["shifts_xy_px"], strict=True
            )
        ]
    )
    np.testing.assert_allclose(cc0, starts["cc"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(scores, cc1, rtol=0, atol=1e-5)
    filename = folder / "cryostar_refined.npz"
    first = int(np.flatnonzero(ids == 0)[0])
    save_npz(
        filename,
        frame_ids=ids,
        coords_A=coords,
        cc_before=starts["cc"],
        cc_step0=cc0,
        cc_after=scores,
        candidate_ids=starts["candidate_ids"],
        pdb_model_ids=serial,
        rotations=starts["rotations"],
        shifts_xy_px=starts["shifts_xy_px"],
        pixel_size_A=pixel_a,
        frame0_reference_A=models[serial[first] - 1],
        chain_ids=chains,
        residue_ids=numbers,
        residue_names=np.array([key[:3] for key in residue_keys]),
        insertion_codes=np.array([key[9:10].strip() for key in residue_keys]),
        coordinate_system="centered template molecular frame; xyz in angstrom",
        settings=config_text,
        run_key=run_key,
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
    )
    with np.load(filename, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["frame_ids"], ids)
        np.testing.assert_array_equal(saved["coords_A"], coords)
        np.testing.assert_array_equal(saved["cc_after"], scores)
    return filename


def rigid_control(
    models: Array,
    residue_keys: Array,
    library: Path,
    output_dir: Path,
    pixel_a: float,
    settings: RefinementSettings,
    region1: Region,
    region2: Region,
) -> Path:
    ref = models[0]
    ids = np.arange(150)
    axis = np.array([0.37, 0.61, 0.70])
    axis /= np.linalg.norm(axis)
    angles = ids[:, None] * np.deg2rad(2.4) * axis
    rotations = Rotation.from_rotvec(angles).as_matrix() @ sampled_views(1, 731)[0]
    images = np.stack([project(ref @ r.T, pixel_a) for r in rotations])
    control = {
        "frame_ids": ids,
        "pdb_model_ids": np.ones(len(ids), dtype=int),
        "candidate_ids": np.zeros(len(ids), dtype=int),
        "rotations": rotations,
        "shifts_xy_px": np.zeros((len(ids), 2)),
        "cc": (images * images).sum((1, 2)),
    }
    path = run_star(
        images,
        control,
        models,
        residue_keys,
        library,
        output_dir,
        pixel_a,
        settings,
        "rigid_control",
    )
    with np.load(path, allow_pickle=False) as result:
        numbers, chains, coords = (
            np.asarray(result["residue_ids"]),
            np.asarray(result["chain_ids"]),
            np.asarray(result["coords_A"]),
        )
    rrm1 = (chains == region1[0]) & (numbers >= region1[1]) & (numbers <= region1[2])
    rrm2 = (chains == region2[0]) & (numbers >= region2[1]) & (numbers <= region2[2])
    if min(rrm1.sum(), rrm2.sum()) < 3:
        msg = "请核对 RRM1、RRM2 的链号和残基范围"
        raise ValueError(msg)

    def rotation_to(moving: Array, fixed: Array) -> Array:
        m, f = moving - moving.mean(0), fixed - fixed.mean(0)
        u, _, vt = np.linalg.svd(m.T @ f)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        return np.asarray(u @ vt)

    displacements, angles_deg = [], []
    for xyz in coords.astype(np.float64):
        aligned = (xyz - xyz[rrm1].mean(0)) @ rotation_to(xyz[rrm1], ref[rrm1]) + ref[
            rrm1
        ].mean(0)
        displacements.append(np.linalg.norm(aligned[rrm2].mean(0) - ref[rrm2].mean(0)))
        rotation = rotation_to(aligned[rrm2], ref[rrm2])
        angles_deg.append(np.rad2deg(Rotation.from_matrix(rotation).magnitude()))
    result_path = path.with_name("rigid_motion_error.npz")
    save_npz(
        result_path,
        frame_ids=ids,
        rrm2_centroid_error_A=displacements,
        rrm2_angle_error_deg=angles_deg,
    )
    return result_path
