"""NP5 image preprocessing, reconstruction and frame-indexed measurements."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from PIL import Image

from .utils import save_npz

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def _numbered_pngs(folder: Path) -> dict[int, Path]:
    files: dict[int, Path] = {}
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() == ".png" and path.stem.isdecimal():
            frame = int(path.stem)
            if frame in files:
                msg = f"Duplicate PNG frame {frame} in {folder}"
                raise ValueError(msg)
            files[frame] = path
    return files


def preprocess_frame(
    pixels: NDArray[Any], region: NDArray[Any], fid: int
) -> tuple[tuple[float, float], NDArray[Any], NDArray[Any]]:
    """Crop at the mask centroid, suppress background and normalize the fit image."""
    # Load the optional NP5 dependencies only when processing images.
    # pylint: disable=import-outside-toplevel
    from scipy.ndimage import (  # noqa: PLC0415 - NP5 extra
        gaussian_filter,
        map_coordinates,
    )

    from .matching import CENTER, SIZE, WINDOW  # noqa: PLC0415 - NP5 extra

    if pixels.ndim != 2 or pixels.shape != region.shape or region.min() == region.max():
        msg = f"Check image dimensions and mask foreground at frame {fid}"
        raise ValueError(msg)
    cy, cx = np.argwhere(region).mean(axis=0)
    y, x = np.mgrid[:SIZE, :SIZE]
    crop = map_coordinates(
        pixels.astype(float, copy=False),
        [y + cy - CENTER, x + cx - CENTER],
        order=1,
        mode="reflect",
    )
    target = (gaussian_filter(-crop, 1.2) - gaussian_filter(-crop, 8)) * WINDOW
    target -= target.mean()
    norm = np.linalg.norm(target)
    if norm == 0:
        msg = f"Constant crop at frame {fid}"
        raise ValueError(msg)
    return (cx, cy), crop, np.asarray(target / (norm + 1e-12))


def preprocess_images(images: Path, masks: Path) -> pd.DataFrame:
    """One row per original frame. Targets use notebook 01's 64 x 64 pixel order."""
    frames, segments = _numbered_pngs(images), _numbered_pngs(masks)
    if not frames or frames.keys() != segments.keys():
        msg = f"Images and masks need the same numeric frame IDs: {images}, {masks}"
        raise ValueError(msg)
    rows = []
    for fid, image_path in sorted(frames.items()):
        with Image.open(image_path) as image, Image.open(segments[fid]) as mask:
            pixels = np.asarray(image.convert("L"), dtype=float)
            region = np.asarray(mask.convert("L")) > 127
        (cx, cy), _, target = preprocess_frame(pixels, region, fid)
        rows.append(
            (
                fid,
                image_path.name,
                segments[fid].name,
                cx,
                cy,
                target.ravel(),
            )
        )
    return pd.DataFrame(
        rows,
        columns=["frame_id", "image", "mask", "center_x_px", "center_y_px", "target"],
    )


def frame_metrics(
    ids: NDArray[Any], refined: Path, trajectory: Path, results: Path
) -> pd.DataFrame:
    """Join the actual refinement and PDB readback by original frame ID."""
    with np.load(refined, allow_pickle=False) as data:
        fit = pd.DataFrame(
            {
                "candidate_md_frame": data["candidate_ids"],
                "candidate_pdb_model": data["pdb_model_ids"],
                "cc_before": data["cc_before"],
                "cc_after": data["cc_after"],
            },
            index=pd.Index(data["frame_ids"], name="frame_id"),
        ).sort_index()
    with np.load(
        trajectory.parent / "projection_check.npz", allow_pickle=False
    ) as data:
        check = pd.DataFrame(
            {"cc_optimized": data["cc_optimized"], "cc_from_pdb": data["cc_from_pdb"]},
            index=pd.Index(data["frame_ids"], name="frame_id"),
        ).sort_index()
    if not fit.index.is_unique or not check.index.is_unique:
        msg = "Each original frame ID must be unique in refinement and PDB readback"
        raise ValueError(msg)
    np.testing.assert_array_equal(fit.index.to_numpy(), ids)
    np.testing.assert_array_equal(check.index.to_numpy(), ids)
    if (
        not np.isfinite(fit[["cc_before", "cc_after"]]).all().all()
        or not np.isfinite(check).all().all()
    ):
        msg = "Refinement and PDB readback must provide finite CC values"
        raise ValueError(msg)
    np.testing.assert_allclose(
        fit["cc_after"], check["cc_optimized"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(fit["cc_after"], check["cc_from_pdb"], atol=1e-4, rtol=0)
    fit["cc_from_pdb"] = check["cc_from_pdb"]
    fit["cc_gain"] = fit["cc_after"] - fit["cc_before"]
    fit["trajectory_pdb"] = trajectory.relative_to(results).as_posix()
    fit["trajectory_sha256"] = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    return fit.reset_index()


def run_reconstruction(
    table: pd.DataFrame, root: Path, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Run 02 directly from a processed table, returning matched metrics and the PDB path."""
    # The table demo runs without the NP5 scientific stack.
    # pylint: disable=import-outside-toplevel
    from .cryostar import RefinementSettings  # noqa: PLC0415 - NP5 extra
    from .matching import read_library, validate_targets  # noqa: PLC0415 - NP5 extra
    from .refinement import run_star  # noqa: PLC0415 - NP5 extra
    from .trajectory import export_trajectories  # noqa: PLC0415 - NP5 extra
    from .workflow import match_settings, matching_stage  # noqa: PLC0415 - NP5 extra

    ids = table["frame_id"].to_numpy()
    flat = np.stack(table["target"].tolist())
    if flat.shape != (len(ids), 4096):
        msg = "Each NP5 target must contain 4096 row-major pixel values"
        raise ValueError(msg)
    ids, targets = validate_targets(ids, flat.reshape(-1, 64, 64))
    library = (root / cfg["paths"]["candidate_library"]).resolve(strict=True)
    results = (root / cfg["paths"]["results_dir"]).resolve()
    model = cfg["model"]
    pose = match_settings(cfg)
    refinement = RefinementSettings(
        model["steps_per_template"],
        model["batch_size"],
        model["learning_rate"],
        model["refinement_seed"],
    )
    chain, lo, hi = cfg["figure"]["rrm1"]
    options = (cfg["project"]["seed"], model, (chain, lo, hi))
    digest = hashlib.sha256(b"NP5-reconstruction-v2")
    digest.update(json.dumps(options, sort_keys=True).encode())
    for source in (
        ids.astype("<i8").tobytes(),
        targets.tobytes(),
        library.read_bytes(),
    ):
        digest.update(source)
    out = results / "reconstruction" / digest.hexdigest()[:16]
    save_npz(out / "np5.npz", frame_ids=ids, targets=targets)
    models, residues = read_library(library)
    starts = matching_stage(ids, targets, models, library, out, pose)
    refined = run_star(
        targets, starts, models, residues, library, out, pose.pixel_a, refinement
    )
    paths = export_trajectories(
        {"CryoSTAR": refined}, ids, targets, out / "trajectories", (chain, lo, hi)
    )
    return frame_metrics(ids, refined, paths["CryoSTAR"], results)
