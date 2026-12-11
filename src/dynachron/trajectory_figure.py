"""Fixed-view vector rendering of an RRM1-aligned trajectory from step 02."""

from __future__ import annotations

import hashlib
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from numpy.typing import NDArray


Residue = tuple[str, int, str]
PALETTE = np.array(["#C9CFD2", "#277DA8", "#D47B26"])


def read_trajectory(
    path: Path,
) -> tuple[NDArray[Any], NDArray[Any], tuple[Residue, ...]]:
    """Return original frame IDs, C-alpha coordinates in Å and consistent residue identities."""
    frames: dict[int, list[list[float]]] = {}
    reference_names: dict[Residue, str] | None = None
    atoms: dict[Residue, tuple[str, list[float]]] = {}
    active = False
    frame_id: int | None = None
    keys: tuple[Residue, ...] = ()
    with path.open(encoding="ascii") as source:
        for line in source:
            record = line[:6].strip()
            if record == "MODEL":
                if active:
                    msg = "Missing ENDMDL before the next MODEL"
                    raise ValueError(msg)
                atoms, frame_id, active = {}, None, True
            elif record == "REMARK" and line.split()[:3] == [
                "REMARK",
                "950",
                "FRAME_ID",
            ]:
                fields = line.split()
                if not active or frame_id is not None or len(fields) != 4:
                    msg = "Each MODEL must contain one REMARK 950 FRAME_ID"
                    raise ValueError(msg)
                frame_id = int(fields[3])
            elif record == "ATOM" and line[12:16].strip() == "CA" and line[16] in " A":
                key = (line[21].strip(), int(line[22:26]), line[26].strip())
                if not active or key in atoms:
                    msg = f"Unexpected or duplicate C-alpha residue {key} in MODEL"
                    raise ValueError(msg)
                atoms[key] = (
                    line[17:20].strip(),
                    [float(line[k : k + 8]) for k in (30, 38, 46)],
                )
            elif record == "ENDMDL":
                if not active or not atoms or frame_id is None or frame_id in frames:
                    msg = "Expected C-alpha coordinates and a unique FRAME_ID in each MODEL"
                    raise ValueError(msg)
                names = {key: atom[0] for key, atom in atoms.items()}
                if reference_names is None:
                    reference_names, keys = names, tuple(sorted(names))
                if names != reference_names:
                    msg = f"Residue identities changed at frame {frame_id}"
                    raise ValueError(msg)
                frames[frame_id] = [atoms[key][1] for key in keys]
                active = False
    if not frames or active:
        msg = "Expected a complete multi-model trajectory"
        raise ValueError(msg)
    ids = np.asarray(sorted(frames), dtype=int)
    coords = np.asarray([frames[i] for i in ids])
    if not np.isfinite(coords).all():
        msg = "Expected finite C-alpha coordinates"
        raise ValueError(msg)
    return ids, coords, keys


def common_view(
    xyz: NDArray[Any], rrm1: NDArray[Any], rrm2: NDArray[Any]
) -> tuple[NDArray[Any], float]:
    origin = xyz[0, rrm1].mean(axis=0)
    right = xyz[0, rrm2].mean(axis=0) - origin
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    reference = xyz[0, rrm1] - origin
    perpendicular = reference - np.outer(reference @ right, right)
    if np.linalg.norm(perpendicular) > 1e-8:
        up = np.linalg.svd(perpendicular, full_matrices=False)[2][0]
    else:
        up = np.eye(3)[np.argmin(np.abs(right))]
    up -= (up @ right) * right
    up /= np.linalg.norm(up)
    if up[np.argmax(np.abs(up))] < 0:
        up *= -1
    points = (xyz - origin) @ np.column_stack([right, up, np.cross(right, up)])
    return points, max(1.0, 1.06 * float(np.max(np.abs(points[:, :, :2]))))


def backbone_edges(keys: tuple[Residue, ...]) -> NDArray[Any]:
    edges = []
    for i, ((chain, number, code), (other, nxt, insert)) in enumerate(pairwise(keys)):
        adjacent = nxt == number + 1 and insert == ""
        insertion = nxt == number and insert and ord(insert) == ord(code or "@") + 1
        if chain == other and (adjacent or insertion):
            edges.append(i)
    return np.asarray(edges, dtype=int)


def draw_backbone(
    ax: Axes,
    xyz: NDArray[Any],
    edges: NDArray[Any],
    domains: NDArray[Any],
    limit: float,
) -> None:
    mid = (xyz[edges] + xyz[edges + 1]) / 2
    start = np.vstack([xyz[edges], mid, xyz])
    end = np.vstack([mid, xyz[edges + 1], xyz + np.array([0.0001, 0.0, 0.0])])
    groups = np.r_[domains[edges], domains[edges + 1], domains]
    widths = np.r_[
        np.where(groups[: 2 * len(edges)], 0.82, 0.45), np.where(domains, 1.58, 0.76)
    ]
    order = np.argsort(start[:, 2] + end[:, 2], kind="stable")
    segments = np.stack([start[:, :2], end[:, :2]], axis=1)
    ax.add_collection(
        LineCollection(
            list(segments[order]),
            colors=PALETTE[groups[order]],
            linewidths=widths[order],
            capstyle="round",
        )
    )
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.set_axis_off()


def select_frames(ids: NDArray[Any], options: dict[str, Any]) -> NDArray[Any]:
    requested = options.get("frame_ids")
    if requested is not None:
        picks = np.asarray(requested)
        if (
            picks.ndim != 1
            or not picks.size
            or picks.dtype.kind not in "iu"
            or len(np.unique(picks)) != len(picks)
            or not np.isin(picks, ids).all()
        ):
            msg = (
                "figure.frame_ids must be distinct original frame IDs in the trajectory"
            )
            raise ValueError(msg)
        return np.sort(picks)
    count = options.get("n_show", 5)
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        msg = "figure.n_show must be a positive integer"
        raise ValueError(msg)
    positions = np.linspace(0, len(ids) - 1, min(count, len(ids)))
    return np.asarray(ids[np.floor(positions + 0.5).astype(int)])


def trajectory_figure(
    metrics: pd.DataFrame, results: Path, options: dict[str, Any]
) -> Figure:
    """Resolve the step-02 trajectory from the CSV and draw native vector paths."""
    sources = metrics[["trajectory_pdb", "trajectory_sha256"]].drop_duplicates()
    if len(sources) != 1 or sources.isna().any().any():
        msg = "main_metrics.csv must identify one trajectory and its SHA-256"
        raise ValueError(msg)
    relative, checksum = sources.iloc[0]
    path = (results / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not path.is_relative_to(results.resolve()):
        msg = "Expected a trajectory path relative to the results directory"
        raise ValueError(msg)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        msg = "Trajectory SHA-256 differs from main_metrics.csv"
        raise ValueError(msg)
    ids, coords, keys = read_trajectory(path)
    csv_ids = metrics["frame_id"].to_numpy()
    if csv_ids.dtype.kind not in "iu" or not np.array_equal(np.sort(csv_ids), ids):
        msg = "Original frame IDs in main_metrics.csv and the PDB must match one to one"
        raise ValueError(msg)

    def domain_mask(name: str) -> NDArray[Any]:
        chain, lo, hi = options[name]
        return np.asarray([c == chain and lo <= number <= hi for c, number, _ in keys])

    rrm1, rrm2 = domain_mask("rrm1"), domain_mask("rrm2")
    if not rrm1.any() or not rrm2.any() or np.any(rrm1 & rrm2):
        msg = "RRM1 and RRM2 must identify two separate sets of C-alpha atoms"
        raise ValueError(msg)
    domains = rrm1.astype(int) + 2 * rrm2
    points, limit = common_view(coords, rrm1, rrm2)
    edges = backbone_edges(keys)
    picks = select_frames(ids, options)
    width = 1.435 * len(picks) + 0.045
    fig = Figure(figsize=(width, 1.88), facecolor="white")
    axes = fig.subplots(1, len(picks), squeeze=False)[0]
    fig.subplots_adjust(
        left=0.04 / width,
        right=1 - 0.04 / width,
        bottom=0.23 / 1.88,
        top=1 - 0.25 / 1.88,
        wspace=0.035 / 1.4,
    )
    for ax, fid in zip(axes, picks, strict=True):
        draw_backbone(ax, points[np.searchsorted(ids, fid)], edges, domains, limit)
        ax.text(
            0.5,
            -0.018,
            str(fid),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color="#26343B",
        )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=color,
            markersize=4.8,
            markeredgewidth=0,
            label=label,
        )
        for color, label in zip(PALETTE[1:], ("RRM1", "RRM2"), strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncols=2,
        frameon=False,
        fontsize=7.5,
        handlelength=0.8,
        handletextpad=0.25,
        columnspacing=1.4,
        borderaxespad=0.25,
    )
    return fig
