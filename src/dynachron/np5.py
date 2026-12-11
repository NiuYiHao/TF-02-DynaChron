"""NP5 image preprocessing, reconstruction and frame-indexed measurements."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from PIL import Image

from .utils import staged_output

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


def preprocess_images(images: Path, masks: Path) -> pd.DataFrame:
    """One row per original frame. Targets use notebook 01's 64 x 64 pixel order."""
    from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: PLC0415 - NP5 extra

    frames, segments = _numbered_pngs(images), _numbered_pngs(masks)
    if not frames or frames.keys() != segments.keys():
        msg = f"Images and masks need the same numeric frame IDs: {images}, {masks}"
        raise ValueError(msg)
    y, x = np.mgrid[:64, :64]
    window = np.exp(-(((x - 31.5) ** 2 + (y - 31.5) ** 2) ** 2) / (2 * 25**4))
    rows = []
    for fid, image_path in sorted(frames.items()):
        with Image.open(image_path) as image, Image.open(segments[fid]) as mask:
            pixels = np.asarray(image.convert("L"), dtype=float)
            region = np.asarray(mask.convert("L")) > 127
        if pixels.shape != region.shape or region.min() == region.max():
            msg = f"Check image dimensions and mask foreground at frame {fid}"
            raise ValueError(msg)
        cy, cx = np.argwhere(region).mean(axis=0)
        crop = map_coordinates(
            pixels, [y + cy - 31.5, x + cx - 31.5], order=1, mode="reflect"
        )
        target = (gaussian_filter(-crop, 1.2) - gaussian_filter(-crop, 8)) * window
        target -= target.mean()
        norm = np.linalg.norm(target)
        if norm == 0:
            msg = f"Constant crop at frame {fid}"
            raise ValueError(msg)
        rows.append(
            (
                fid,
                image_path.name,
                segments[fid].name,
                cx,
                cy,
                (target / (norm + 1e-12)).ravel(),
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
        fit = (
            pd.DataFrame(
                {
                    name: data[field]
                    for name, field in {
                        "frame_id": "frame_ids",
                        "candidate_md_frame": "candidate_ids",
                        "candidate_pdb_model": "pdb_model_ids",
                        "cc_before": "cc_before",
                        "cc_after": "cc_after",
                    }.items()
                }
            )
            .set_index("frame_id", verify_integrity=True)
            .sort_index()
        )
    with np.load(
        trajectory.parent / "projection_check.npz", allow_pickle=False
    ) as data:
        check = (
            pd.DataFrame(
                {
                    "frame_id": data["frame_ids"],
                    "cc_optimized": data["cc_optimized"],
                    "cc_from_pdb": data["cc_from_pdb"],
                }
            )
            .set_index("frame_id", verify_integrity=True)
            .sort_index()
        )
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
    """Run the repository's standalone notebook 02 in the current Python environment."""
    from IPython.core.interactiveshell import InteractiveShell  # noqa: PLC0415 - NP5 extra
    from matplotlib import pyplot as plt  # noqa: PLC0415 - only used for reconstruction

    table = table.sort_values("frame_id")
    ids = table["frame_id"].to_numpy()
    if (
        ids.dtype.kind not in "iu"
        or len(ids) == 0
        or ids[0] != 0
        or not table["frame_id"].is_unique
    ):
        msg = "NP5 requires unique nonnegative original frame IDs including 0"
        raise ValueError(msg)
    targets = np.stack(table["target"].to_numpy()).astype(np.float64, copy=False)
    if targets.shape != (len(ids), 4096) or not np.isfinite(targets).all():
        msg = "Each NP5 target must contain 4096 finite row-major pixel values"
        raise ValueError(msg)
    targets = np.ascontiguousarray(targets.reshape(-1, 64, 64))
    library = (root / cfg["paths"]["candidate_library"]).resolve(strict=True)
    results = (root / cfg["paths"]["results_dir"]).resolve()
    notebook = root / "notebooks" / "02_run_analysis.ipynb"
    model = cfg["model"]
    options = {
        "seed": int(cfg["project"]["seed"]),
        "n_views": int(model["n_views"]),
        "pixel_a": float(model["pixel_size_A"]),
        "check_archive": model["check_archive"],
        "star_seed": int(model["refinement_seed"]),
        "star_steps": int(model["steps_per_template"]),
        "star_batch": int(model["batch_size"]),
        "star_lr": float(model["learning_rate"]),
    }
    if (
        not isinstance(options["check_archive"], bool)
        or options["n_views"] < 1
        or options["star_steps"] < 1
        or options["star_batch"] < 1
        or not np.isfinite([options["pixel_a"], options["star_lr"]]).all()
        or options["pixel_a"] <= 0
        or options["star_lr"] <= 0
    ):
        msg = "Check the NP5 sampling, calibration and refinement settings"
        raise ValueError(msg)
    digest = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for source in (
        ids.astype("<i8").tobytes(),
        targets.tobytes(),
        library.read_bytes(),
        notebook.read_bytes(),
    ):
        digest.update(source)
    run_dir = results / "reconstruction" / digest.hexdigest()[:16]
    with staged_output(run_dir / "np5.npz") as tmp:
        np.savez_compressed(tmp, frame_ids=ids, targets=targets)
    options.update(data_dir=str(run_dir), library=str(library), output_dir=str(run_dir))
    plt.switch_backend("Agg")
    shell = InteractiveShell(user_ns={"DYNACHRON_OPTIONS": options})
    shell.safe_execfile_ipy(str(notebook), raise_exceptions=True)
    return frame_metrics(
        ids,
        shell.user_ns["refined_path"],
        shell.user_ns["trajectory_paths"]["CryoSTAR"],
        results,
    )
