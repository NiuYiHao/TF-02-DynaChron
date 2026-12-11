"""NP5 forward projection and multi-reference pose matching, in the original frame order."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from pathlib import Path

Array = NDArray[Any]
# The archived NP5 library numbers PDB models 1..32 and samples every 16th MD frame.
MD_IDS = np.arange(0, 512, 16)
SIZE = 64
CENTER = (SIZE - 1) / 2
_y, _x = np.mgrid[:SIZE, :SIZE]
WINDOW = np.exp(-(((_x - CENTER) ** 2 + (_y - CENTER) ** 2) ** 2) / (2 * 25**4))


@dataclass(frozen=True)
class MatchSettings:
    """Physical calibration and pose search settings for one library."""

    pixel_a: float
    n_views: int
    seed: int
    check_archive: bool
    top_k: int = 3
    rotation_bound_rad: float = 0.5
    shift_bound_px: float = 5.0
    max_evaluations: int = 100
    xtol: float = 0.01
    ftol: float = 0.001

    def __post_init__(self) -> None:
        scales = (
            self.pixel_a,
            self.rotation_bound_rad,
            self.shift_bound_px,
            self.xtol,
            self.ftol,
        )
        if not all(np.isfinite(x) and x > 0 for x in scales):
            msg = "Pixel size, search bounds and optimizer tolerances must be positive and finite"
            raise ValueError(msg)
        if not (
            self.n_views >= 1
            and 2 <= self.top_k <= len(MD_IDS)
            and self.max_evaluations >= 1
            and isinstance(self.check_archive, bool)
        ):
            msg = "Check the number of views, shortlisted templates, evaluations and archive setting"
            raise ValueError(msg)


class Fit(NamedTuple):
    """One candidate and its optimized camera pose."""

    candidate_index: int
    rotation: Array
    shift_xy_px: Array
    cc: float


def target_digest(targets: Array) -> str:
    return hashlib.sha256(np.ascontiguousarray(targets).tobytes()).hexdigest()


def validate_targets(ids: Array, images: Array) -> tuple[Array, Array]:
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or images.shape != (len(ids), SIZE, SIZE)
    ):
        msg = "Expected one integer ID and one 64 x 64 target per frame"
        raise ValueError(msg)
    if len(np.unique(ids)) != len(ids) or 0 not in ids or np.any(ids < 0):
        msg = "Expected distinct nonnegative original frame IDs including 0"
        raise ValueError(msg)
    images = images.astype(np.float64, copy=False)
    flat = images.reshape(len(ids), -1)
    if not (
        np.allclose(flat.mean(axis=1), 0, atol=1e-7)
        and np.allclose(np.linalg.norm(flat, axis=1), 1, atol=1e-6)
    ):
        msg = "Each NP5 target must have zero mean and unit L2 norm"
        raise ValueError(msg)
    order = np.argsort(ids)
    return ids[order], images[order]


def read_targets(path: Path) -> tuple[Array, Array]:
    with np.load(path, allow_pickle=False) as data:
        return validate_targets(data["frame_ids"], data["targets"])


def read_library(path: Path) -> tuple[Array, Array]:
    models: dict[int, list[tuple[str, list[float]]]] = {}
    current: int | None = None
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("MODEL "):
            current = int(line.split()[1])
            if current in models:
                msg = f"Duplicate candidate MODEL {current}"
                raise ValueError(msg)
            models[current] = []
        elif line.startswith("ENDMDL"):
            current = None
        elif line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            if current is None:
                msg = "C-alpha records must lie inside a MODEL"
                raise ValueError(msg)
            models[current].append(
                (line[17:27], [float(line[i : i + 8]) for i in (30, 38, 46)])
            )
    if sorted(models) != list(range(1, len(MD_IDS) + 1)):
        msg = "The NP5 archive requires PDB models 1 through 32"
        raise ValueError(msg)
    residues = [key for key, _ in models[1]]
    if len(residues) != 414 or any(
        [key for key, _ in model] != residues for model in models.values()
    ):
        msg = "Each NP5 model must contain the same 414 C-alpha residues in the same order"
        raise ValueError(msg)
    coords = np.asarray([[point for _, point in models[i]] for i in sorted(models)])
    if not np.isfinite(coords).all():
        msg = "Expected finite candidate coordinates"
        raise ValueError(msg)
    return coords - coords.mean(axis=1, keepdims=True), np.asarray(residues)


def project(camera_xyz: Array, pixel_a: float) -> Array:
    """Bilinear C-alpha rasterization and the archived NP5 image transfer function."""
    pixels = camera_xyz[:, :2] / pixel_a + CENTER
    base = np.floor(pixels).astype(int)
    fx, fy = (pixels - base).T
    image = np.zeros((SIZE, SIZE), dtype=np.float32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xx, yy = (base + np.array([dx, dy])).T
        inside = (xx >= 0) & (xx < SIZE) & (yy >= 0) & (yy < SIZE)
        weight = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
        np.add.at(image, (yy[inside], xx[inside]), weight[inside])
    blur = gaussian_filter(image, 1.0)
    filtered = (gaussian_filter(blur, 1.2) - gaussian_filter(blur, 8)) * WINDOW
    filtered -= filtered.mean()
    return np.asarray(filtered / (np.linalg.norm(filtered) + 1e-12))


def reproject(
    model: Array, rotation: Array, shift_xy_px: Array, pixel_a: float
) -> Array:
    camera = model @ rotation.T
    camera[:, :2] += shift_xy_px * pixel_a
    return project(camera, pixel_a)


def sampled_views(count: int, seed: int) -> Array:
    """Archive sampling: normalized Gaussian quaternions from the MT19937 stream."""
    generator = np.random.RandomState(seed)
    quaternions = generator.normal(size=(count, 4))
    return np.asarray(Rotation.from_quat(quaternions).as_matrix())


def make_bank(models: Array, views: Array, pixel_a: float) -> Array:
    bank = np.empty((len(models), len(views), SIZE * SIZE), dtype=np.float32)
    for i, model in enumerate(models):
        for j, rotation in enumerate(views):
            bank[i, j] = project(model @ rotation.T, pixel_a).ravel()
    return bank


def shortlist(bank: Array, images: Array, top_k: int) -> tuple[Array, Array]:
    observed = images.reshape(len(images), -1).T
    score = np.empty((len(images), len(bank)))
    directions = np.empty(score.shape, dtype=int)
    for k, projections in enumerate(bank):
        cc = projections @ observed
        directions[:, k] = cc.argmax(axis=0)
        score[:, k] = cc[directions[:, k], np.arange(len(images))]
    top = np.argsort(score, axis=1)[:, -top_k:][:, ::-1]
    return top, np.take_along_axis(directions, top, axis=1)


def refine_pose(
    target: Array, model: Array, orientation: Array, config: MatchSettings, index: int
) -> Fit:
    def loss(params: Array) -> float:
        rotation = Rotation.from_rotvec(params[:3]).as_matrix() @ orientation
        return -float(
            np.sum(target * reproject(model, rotation, params[3:], config.pixel_a))
        )

    bounds = [(-config.rotation_bound_rad, config.rotation_bound_rad)] * 3 + [
        (-config.shift_bound_px, config.shift_bound_px)
    ] * 2
    result = minimize(
        loss,
        np.zeros(5),
        method="Powell",
        bounds=bounds,
        options={
            "maxfev": config.max_evaluations,
            "xtol": config.xtol,
            "ftol": config.ftol,
        },
    )
    rotation = Rotation.from_rotvec(result.x[:3]).as_matrix() @ orientation
    return Fit(index, rotation, result.x[3:].copy(), -float(result.fun))


def match_frames(
    ids: Array, images: Array, models: Array, config: MatchSettings
) -> tuple[dict[str, Array], list[Fit]]:
    """Check frame zero before fine-fitting the remaining poses."""
    ids, images = validate_targets(ids, images)
    if config.check_archive and not np.array_equal(ids, np.arange(150)):
        msg = "The NP5 archive uses original frames 0 through 149"
        raise ValueError(msg)
    views = sampled_views(config.n_views, config.seed)
    bank = make_bank(models, views, config.pixel_a)

    def fit_batch(batch: Array) -> list[list[Fit]]:
        indices, directions = shortlist(bank, batch, config.top_k)
        rankings = []
        for target, candidates, angles in zip(batch, indices, directions, strict=True):
            fits = [
                refine_pose(target, models[k], views[j], config, int(k))
                for k, j in zip(candidates, angles, strict=True)
            ]
            rankings.append(sorted(fits, key=lambda fit: fit.cc, reverse=True))
        return rankings

    first = fit_batch(images[:1])[0]
    if config.check_archive:
        np.testing.assert_array_equal(
            [MD_IDS[f.candidate_index] for f in first[:2]], [208, 48]
        )
        np.testing.assert_allclose(
            [f.cc for f in first[:2]], [0.50767362, 0.50333733], atol=0.001, rtol=0
        )
    winners = [first[0]] + (
        [r[0] for r in fit_batch(images[1:])] if len(images) > 1 else []
    )
    indices = np.asarray([f.candidate_index for f in winners])
    return {
        "frame_ids": ids,
        "candidate_ids": MD_IDS[indices],
        "pdb_model_ids": indices + 1,
        "rotations": np.stack([f.rotation for f in winners]),
        "shifts_xy_px": np.stack([f.shift_xy_px for f in winners]),
        "cc": np.asarray([f.cc for f in winners]),
    }, first


def read_starts(
    path: Path, ids: Array, targets: Array, library: Path, pixel_a: float
) -> dict[str, Array]:
    with np.load(path, allow_pickle=False) as data:
        raw_ids = np.asarray(data["frame_ids"])
        if (
            raw_ids.ndim != 1
            or raw_ids.dtype.kind not in "iu"
            or len(np.unique(raw_ids)) != len(raw_ids)
        ):
            msg = "Expected unique integer IDs in the pose archive"
            raise ValueError(msg)
        order = np.argsort(raw_ids)
        np.testing.assert_array_equal(raw_ids[order], ids)
        if (
            str(np.asarray(data["library_sha256"]).item())
            != hashlib.sha256(library.read_bytes()).hexdigest()
        ):
            msg = "Candidate library checksum differs from the pose archive"
            raise ValueError(msg)
        if "targets_sha256" in data and str(
            np.asarray(data["targets_sha256"]).item()
        ) != target_digest(targets):
            msg = "Normalized targets differ from the pose archive"
            raise ValueError(msg)
        np.testing.assert_allclose(data["pixel_size_A"], pixel_a, atol=1e-10, rtol=0)
        result = {
            key: data[key][order]
            for key in (
                "frame_ids",
                "candidate_ids",
                "pdb_model_ids",
                "rotations",
                "shifts_xy_px",
                "cc",
            )
        }
    n = len(ids)
    for key, shape in {
        "pdb_model_ids": (n,),
        "candidate_ids": (n,),
        "rotations": (n, 3, 3),
        "shifts_xy_px": (n, 2),
        "cc": (n,),
    }.items():
        if result[key].shape != shape or not np.isfinite(result[key]).all():
            msg = f"Invalid pose field {key}, expected finite values with shape {shape}"
            raise ValueError(msg)
    serial = result["pdb_model_ids"]
    if serial.dtype.kind not in "iu" or np.any((serial < 1) | (serial > len(MD_IDS))):
        msg = "Invalid candidate PDB model number"
        raise ValueError(msg)
    np.testing.assert_array_equal(result["candidate_ids"], MD_IDS[serial - 1])
    rotations = result["rotations"]
    np.testing.assert_allclose(
        rotations @ rotations.transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), rotations.shape),
        atol=1e-5,
        rtol=0,
    )
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-5, rtol=0)
    return result
