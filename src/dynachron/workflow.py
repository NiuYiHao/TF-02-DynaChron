"""Save the frame-matching results and run individual reconstruction steps."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from io import BytesIO
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from .matching import (
    MD_IDS,
    MatchSettings,
    match_frames,
    read_starts,
    reproject,
    target_digest,
)
from .utils import save_npz, staged_output

if TYPE_CHECKING:
    from pathlib import Path

    from .matching import Array, Fit


def match_settings(cfg: dict[str, Any]) -> MatchSettings:
    model = cfg["model"]
    return MatchSettings(
        float(model["pixel_size_A"]),
        int(model["n_views"]),
        int(cfg["project"]["seed"]),
        model["check_archive"],
        **model.get("pose_search", {}),
    )


def frame_zero_figure(
    target: Array, models: Array, fits: list[Fit], pixel_a: float
) -> Figure:
    panels = [target] + [
        reproject(models[f.candidate_index], f.rotation, f.shift_xy_px, pixel_a)
        for f in fits[:2]
    ]
    titles = ["Frame 0"] + [
        f"MD {MD_IDS[f.candidate_index]} · CC {f.cc:.4f}" for f in fits[:2]
    ]
    figure = Figure(figsize=(6.6, 2.3), layout="constrained")
    for ax, panel, title in zip(figure.subplots(1, 3), panels, titles, strict=True):
        ax.imshow(
            panel,
            cmap="gray",
            origin="upper",
            interpolation="nearest",
            vmin=np.min(panels),
            vmax=np.max(panels),
        )
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    return figure


def matching_stage(
    ids: Array,
    targets: Array,
    models: Array,
    library: Path,
    out: Path,
    settings: MatchSettings,
    *,
    reuse: bool = True,
) -> dict[str, Array]:
    """Save validated poses for reuse by the interactive and script interfaces."""
    path = out / "frame_matches.npz"
    settings_text = json.dumps(asdict(settings), sort_keys=True)
    use_saved = False
    if reuse and path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            use_saved = (
                "match_settings" in archive
                and str(np.asarray(archive["match_settings"]).item()) == settings_text
            )
            # Legacy archives used the published NP5 pose settings.
            if "match_settings" not in archive:
                use_saved = settings == MatchSettings(2.7090114, 384, 43, True)
    if not use_saved:
        poses, fits = match_frames(ids, targets, models, settings)
        figure = frame_zero_figure(targets[0], models, fits, settings.pixel_a)
        with staged_output(out / "frame_00000_top2.png") as tmp, BytesIO() as buf:
            figure.savefig(buf, format="png", dpi=300, facecolor="white")
            buf.seek(0)
            with Image.open(buf) as image:
                image.convert("RGB").save(tmp, dpi=(300, 300))
        save_npz(
            path,
            **poses,
            match_settings=settings_text,
            pixel_size_A=settings.pixel_a,
            library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            targets_sha256=target_digest(targets),
        )
    starts = read_starts(path, ids, targets, library, settings.pixel_a)
    rescored = [
        np.sum(image * reproject(models[k - 1], r, s, settings.pixel_a))
        for image, k, r, s in zip(
            targets,
            starts["pdb_model_ids"],
            starts["rotations"],
            starts["shifts_xy_px"],
            strict=True,
        )
    ]
    np.testing.assert_allclose(rescored, starts["cc"], rtol=0, atol=1e-8)
    return starts
