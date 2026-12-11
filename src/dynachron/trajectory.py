"""RRM1 alignment, multi-model PDB export and independent camera-space readback."""

from __future__ import annotations

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from .matching import Array, project

Region = tuple[str, int, int]
Residue = tuple[str, int, str, str]
CameraModel = tuple[int, tuple[Residue, ...], Array, Array, Array, float]


class RefinedTrack(NamedTuple):
    """Coordinates, residue identities and camera transforms from an optimization."""

    coords: Array
    reference: Array
    residues: tuple[Residue, ...]
    rotations: Array
    shifts: Array
    scores: Array
    pixel_a: float


def refined_sources(
    choices: dict[str, str | Path | None],
    data_dir: Path,
    output_dir: Path,
    current: Path | None = None,
) -> dict[str, Path]:
    """Resolve each method independently and require an explicit choice for competing runs."""
    sources: dict[str, Path] = {}
    for method, choice in choices.items():
        if method not in ("CryoSTAR", "CryoDyna"):
            msg = f"Unknown refinement method {method}"
            raise ValueError(msg)
        if choice is None:
            continue
        if choice != "auto":
            sources[method] = Path(choice).expanduser().resolve(strict=True)
            continue
        if method == "CryoSTAR" and current is not None:
            sources[method] = current.resolve(strict=True)
            continue
        stem = method.lower()
        filename = f"{stem}_refined.npz"
        method_dir = output_dir / stem
        candidates = [
            data_dir / filename,
            method_dir / filename,
            *method_dir.glob(f"NP5_*/{filename}"),
        ]
        found = sorted({p.resolve() for p in candidates if p.is_file()})
        if len(found) > 1:
            msg = f"Select one {method} refinement explicitly: {found}"
            raise ValueError(msg)
        if found:
            sources[method] = found[0]
    return sources


def load_refined(source: Path, method: str, frame_ids: Array) -> RefinedTrack:
    fields = (
        "frame_ids",
        "coords_A",
        "frame0_reference_A",
        "rotations",
        "shifts_xy_px",
        "cc_after",
        "pixel_size_A",
        "chain_ids",
        "residue_ids",
        "insertion_codes",
        "residue_names",
    )
    with np.load(source, allow_pickle=False) as data:
        missing = sorted(set(fields) - set(data.files))
        if missing:
            msg = f"{source.name} 需要字段 {', '.join(missing)}"
            raise ValueError(msg)
        source_ids = np.asarray(data["frame_ids"])
        if source_ids.ndim != 1 or source_ids.dtype.kind not in "iu":
            msg = "frame_ids 应为一维整数数组。"
            raise ValueError(msg)
        order = np.argsort(source_ids)
        np.testing.assert_array_equal(
            source_ids[order],
            frame_ids,
            err_msg="优化结果与 np5.npz 的原始帧号需一一对应",
        )
        if "settings" in data:
            metadata = json.loads(np.asarray(data["settings"]).item())
            label = str(metadata.get("method", method)).lower()
            if (
                method.lower() not in label
                or metadata.get("training_label") == "rigid_control"
            ):
                msg = f"请核对 {method} 的方法名和实验数据标识：{metadata}"
                raise ValueError(msg)

        numbers = np.asarray(data["residue_ids"])
        chains, codes, names = [
            np.char.strip(np.asarray(data[k], dtype=str))
            for k in ("chain_ids", "insertion_codes", "residue_names")
        ]
        if (
            numbers.ndim != 1
            or numbers.dtype.kind not in "iu"
            or any(a.shape != numbers.shape for a in (chains, codes, names))
        ):
            msg = "请核对 Cα 残基字段的类型和长度。"
            raise ValueError(msg)
        residues = tuple(
            (str(c), int(n), str(i), str(r))
            for c, n, i, r in zip(chains, numbers, codes, names, strict=True)
        )
        if len({r[:3] for r in residues}) != len(residues):
            msg = "同一条链的 Cα 残基编号和插入码应唯一。"
            raise ValueError(msg)
        for chain, number, code, name in residues:
            if (
                len(chain) > 1
                or len(code) > 1
                or not 1 <= len(name) <= 3
                or not -999 <= number <= 9999
            ):
                msg = f"请核对 PDB 残基字段：{(chain, number, code, name)}"
                raise ValueError(msg)
        n, m = len(frame_ids), len(residues)

        def array(key: str, shape: tuple[int, ...]) -> Array:
            value = np.asarray(data[key], dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                msg = f"{source.name} 的 {key} 需要有限值，形状为 {shape}"
                raise ValueError(msg)
            return value

        xyz = array("coords_A", (n, m, 3))[order]
        reference = array("frame0_reference_A", (m, 3))
        rotations = array("rotations", (n, 3, 3))[order]
        shifts = array("shifts_xy_px", (n, 2))[order]
        scores = array("cc_after", (n,))[order]
        pixel_a = float(array("pixel_size_A", ()))
    if pixel_a <= 0 or np.any(np.abs(scores) > 1.00001):
        msg = "请核对像素尺寸和最终 CC 的取值。"
        raise ValueError(msg)
    if not (
        np.allclose(
            rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5, rtol=0
        )
        and np.allclose(np.linalg.det(rotations), 1, atol=1e-5, rtol=0)
    ):
        msg = "旋转矩阵应正交且行列式为 +1。"
        raise ValueError(msg)
    return RefinedTrack(xyz, reference, residues, rotations, shifts, scores, pixel_a)


def initial_rrm1(track: RefinedTrack, region: Region) -> dict[Residue, Array]:
    # 键含链、残基号、插入码、残基名，支持两份输入使用不同的原子排列顺序。
    return {
        key: p
        for key, p in zip(track.residues, track.reference, strict=True)
        if key[0] == region[0] and region[1] <= key[1] <= region[2]
    }


def align_to_reference(
    xyz: Array, indices: list[int], reference: Array
) -> tuple[Array, Array, Array]:
    moving = xyz[indices]
    cm, cr = moving.mean(axis=0), reference.mean(axis=0)
    u, singular, vt = np.linalg.svd((moving - cm).T @ (reference - cr))
    if singular[1] <= max(singular[0] * 1e-10, 1e-12):
        msg = "RRM1 对齐至少需要三个非共线的 Cα。"
        raise ValueError(msg)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    q = u @ vt  # aligned = xyz @ q + b
    b = cr - cm @ q
    return xyz @ q + b, q, b


def write_trajectory(
    path: Path,
    method: str,
    frame_ids: Array,
    track: RefinedTrack,
    reference: dict[Residue, Array],
    reference_method: str,
    region: Region,
) -> None:
    if len(frame_ids) > 9999 or len(track.residues) > 99999:
        msg = "模型数或原子数超过 PDB 固定列宽。"
        raise ValueError(msg)
    if len(reference) < 3 or set(initial_rrm1(track, region)) != set(reference):
        msg = "请核对各方法第 0 帧初始构象的 RRM1 残基标识。"
        raise ValueError(msg)
    indices = [i for i, key in enumerate(track.residues) if key in reference]
    target_rrm1 = np.stack([reference[track.residues[i]] for i in indices])
    prefix = "REMARK 950 "
    with path.open("w", encoding="ascii", newline="\n") as out:

        def line(s: str) -> None:
            if len(s) > 80:
                msg = f"PDB 行超出 80 列：{s}"
                raise ValueError(msg)
            out.write(s + "\n")

        line(prefix + f"METHOD {method}")
        line(
            prefix
            + f"REFERENCE {reference_method} FRAME 0 INITIAL CA CHAIN {region[0]} {region[1]}-{region[2]}"
        )
        line(prefix + "CAMERA_A = ALIGNED_A @ CAM_R.T + CAM_T_A (ROW VECTORS)")
        line(prefix + f"PIXEL_A {track.pixel_a:.17g}")
        line(prefix + "PROJECTOR NP5_BILINEAR_DOG_V1")
        line(prefix + "64X64; X RIGHT, Y DOWN; CENTER (31.5,31.5); UNIT CA WEIGHTS")
        line(
            prefix + "GAUSSIAN 1 PX; DOG 1.2,8 PX; REFLECT; SUPERGAUSSIAN WINDOW 25 PX"
        )
        line(prefix + "MEAN SUBTRACTION AND L2 NORMALIZATION")
        for i, fid in enumerate(frame_ids):
            aligned, q, b = align_to_reference(track.coords[i], indices, target_rrm1)
            camera_r = track.rotations[i] @ q
            shift_a = np.r_[track.shifts[i] * track.pixel_a, 0.0]
            camera_t = shift_a - b @ camera_r.T
            line(f"MODEL     {i + 1:4d}")
            line(prefix + f"FRAME_ID {int(fid)}")
            line(prefix + f"CC_AFTER {track.scores[i]:.15g}")
            for row, values in enumerate(camera_r, 1):
                line(prefix + f"CAM_R{row} " + " ".join(f"{v:.13g}" for v in values))
            line(prefix + "CAM_T_A " + " ".join(f"{v:.13g}" for v in camera_t))
            for serial, (key, coord) in enumerate(
                zip(track.residues, aligned, strict=True), 1
            ):
                chain, number, code, name = key
                pos = "".join(f"{v:8.3f}" for v in coord)
                if len(pos) != 24:
                    msg = f"帧 {fid} 的坐标超出 PDB 的 8.3 列宽。"
                    raise ValueError(msg)
                line(
                    f"ATOM  {serial:5d}  CA  {name:>3} {chain:1}{number:4d}{code:1}   "
                    f"{pos}  1.00  0.00           C  "
                )
            line("ENDMDL")
        line("END")


def read_camera_models(path: Path) -> tuple[dict[str, str], list[CameraModel]]:
    header: dict[str, str] = {}
    models: list[CameraModel] = []
    atoms: list[Residue] = []
    xyz: list[list[float]] = []
    meta: dict[str, str] = {}
    active = False
    ended = False
    with path.open(encoding="ascii") as file:
        for line in file:
            if line.startswith("MODEL "):
                if active or int(line[10:14]) != len(models) + 1:
                    msg = "请核对 PDB 的 MODEL 顺序。"
                    raise ValueError(msg)
                meta, atoms, xyz, active = {}, [], [], True
            elif line.startswith("REMARK 950 "):
                key, _, value = line[11:].strip().partition(" ")
                info = header if not active else meta
                if key in (
                    "METHOD",
                    "PIXEL_A",
                    "PROJECTOR",
                    "FRAME_ID",
                    "CC_AFTER",
                    "CAM_R1",
                    "CAM_R2",
                    "CAM_R3",
                    "CAM_T_A",
                ):
                    if key in info:
                        msg = f"PDB 中有重复字段 {key}"
                        raise ValueError(msg)
                    info[key] = value
            elif line.startswith("ATOM  "):
                if not active or line[12:16].strip() != "CA":
                    msg = "请核对 MODEL 内的 Cα 记录。"
                    raise ValueError(msg)
                atoms.append(
                    (
                        line[21].strip(),
                        int(line[22:26]),
                        line[26].strip(),
                        line[17:20].strip(),
                    )
                )
                xyz.append([float(line[k : k + 8]) for k in (30, 38, 46)])
            elif line.startswith("ENDMDL"):
                if not active or not atoms:
                    msg = "空的 PDB 模型。"
                    raise ValueError(msg)

                def vector(value: str) -> Array:
                    values = np.array([float(v) for v in value.split()])
                    if values.shape != (3,) or not np.isfinite(values).all():
                        msg = f"请核对 PDB 三维变换 {value}"
                        raise ValueError(msg)
                    return values

                cam_r = np.stack([vector(meta[f"CAM_R{row}"]) for row in (1, 2, 3)])
                models.append(
                    (
                        int(meta["FRAME_ID"]),
                        tuple(atoms),
                        np.array(xyz),
                        cam_r,
                        vector(meta["CAM_T_A"]),
                        float(meta["CC_AFTER"]),
                    )
                )
                active = False
            elif line.rstrip() == "END":
                ended = True
                break
    if (
        not ended
        or active
        or not models
        or header.get("PROJECTOR") != "NP5_BILINEAR_DOG_V1"
    ):
        msg = "请核对 PDB 模型边界和投影参数版本。"
        raise ValueError(msg)
    return header, models


def check_trajectory(
    path: Path, method: str, track: RefinedTrack, frame_ids: Array, images: Array
) -> tuple[Array, Array, Array]:
    header, models = read_camera_models(path)  # 使用磁盘中保留 3 位小数的坐标与 REMARK
    pixel_a = float(header["PIXEL_A"])
    if header["METHOD"] != method or pixel_a != track.pixel_a:
        msg = "PDB 方法名或像素尺寸与优化输入有差异。"
        raise ValueError(msg)
    np.testing.assert_array_equal(
        [m[0] for m in models], frame_ids, err_msg="PDB 原始帧号与影像需一一对应"
    )
    projections = np.empty_like(images)
    cc_pdb, max_xyz_error = np.empty(len(models)), np.empty(len(models))
    for i, (fid, atoms, aligned, r, t, cc_saved) in enumerate(models):
        if atoms != track.residues or not np.isclose(
            cc_saved, track.scores[i], rtol=0, atol=1e-12
        ):
            msg = f"帧 {fid} 的残基顺序或优化 CC 需要核对。"
            raise ValueError(msg)
        cam = aligned @ r.T + t
        native_cam = track.coords[i] @ track.rotations[i].T
        native_cam[:, :2] += track.shifts[i] * pixel_a
        err = np.linalg.norm(cam - native_cam, axis=1).max()
        # 各轴最多舍入 0.0005 Å，刚体旋转保持欧氏距离。
        if not np.isfinite(err) or err > np.sqrt(3) * 0.0005 + 1e-7:
            msg = f"帧 {fid} 成像坐标回读误差 {err:.6g} Å 超出 PDB 舍入范围。"
            raise ValueError(msg)
        native_cc = np.sum(images[i] * project(native_cam, pixel_a))
        if not np.isclose(native_cc, track.scores[i], rtol=0, atol=1e-5):
            msg = (
                f"帧 {fid} 优化 CC {track.scores[i]:.6f}，原坐标复算 {native_cc:.6f}。"
            )
            raise ValueError(msg)
        projections[i] = project(cam, pixel_a)
        cc_pdb[i] = np.sum(images[i] * projections[i])
        if not np.isclose(cc_pdb[i], track.scores[i], rtol=0, atol=1e-4):
            msg = f"帧 {fid} 优化 CC {track.scores[i]:.6f}，PDB 回读 {cc_pdb[i]:.6f}。"
            raise ValueError(msg)
        max_xyz_error[i] = err
    return projections, cc_pdb, max_xyz_error


def comparison_figure(
    target: Array,
    projection: Array,
    method: str,
    fid: int,
    cc: float,
    gray_limits: tuple[float, float],
    diff_limit: float,
) -> Figure:
    fig = Figure(figsize=(5.4, 1.93))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.025, top=0.88, wspace=0.045)
    panels = [
        (target, "gray", *gray_limits, f"LP-TEM · frame {fid}"),
        (projection, "gray", *gray_limits, f"{method} PDB · CC {cc:.4f}"),
        (target - projection, "RdBu_r", -diff_limit, diff_limit, "LP-TEM − PDB"),
    ]
    for ax, (image, cmap, low, high, title) in zip(axes, panels, strict=True):
        ax.imshow(
            image,
            cmap=cmap,
            vmin=low,
            vmax=high,
            origin="upper",
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=8, pad=4)
        ax.set_axis_off()
    return fig


def export_method(
    method: str,
    source: Path,
    track: RefinedTrack,
    frame_ids: Array,
    images: Array,
    reference: dict[Residue, Array],
    reference_method: str,
    export_dir: Path,
    region: Region,
) -> Path:
    stem = method.lower()
    # 同一结果重复运行写入同一处。影像、优化结果或共用参考改变时另存一组。
    digest = hashlib.sha256(b"NP5-trajectory-v1")
    digest.update(source.read_bytes())
    digest.update(np.ascontiguousarray(images).tobytes())
    digest.update(repr((reference_method, region)).encode("ascii"))
    for key in sorted(reference):
        digest.update(str(key).encode("ascii"))
        digest.update(np.ascontiguousarray(reference[key]).tobytes())
    destination = export_dir / f"{stem}_{digest.hexdigest()[:12]}"
    destination.mkdir(parents=True, exist_ok=True)
    pdb_name = f"{stem}_trajectory.pdb"
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        write_trajectory(
            stage / pdb_name,
            method,
            frame_ids,
            track,
            reference,
            reference_method,
            region,
        )
        projections, scores, camera_errors = check_trajectory(
            stage / pdb_name, method, track, frame_ids, images
        )
        gray = (
            min(images.min(), projections.min()),
            max(images.max(), projections.max()),
        )
        diff_limit = max(np.max(np.abs(images - projections)), sys.float_info.epsilon)
        plots = stage / "projections"
        plots.mkdir()
        for i, fid in enumerate(frame_ids):
            fig = comparison_figure(
                images[i], projections[i], method, fid, scores[i], gray, diff_limit
            )
            with BytesIO() as buffer:
                fig.savefig(buffer, format="png", dpi=300, facecolor="white")
                buffer.seek(0)
                with Image.open(buffer) as png:
                    png.convert("RGB").save(
                        plots / f"{stem}_frame_{fid:05d}.png", dpi=(300, 300)
                    )
        delta = scores - track.scores
        audit = "projection_check.npz"
        np.savez_compressed(
            stage / audit,
            frame_ids=frame_ids,
            cc_optimized=track.scores,
            cc_from_pdb=scores,
            delta_cc=delta,
            max_camera_error_A=camera_errors,
            gray_limits=gray,
            residual_limit=diff_limit,
        )
        (destination / "projections").mkdir(exist_ok=True)
        for path in plots.iterdir():
            path.replace(destination / "projections" / path.name)
        (stage / pdb_name).replace(destination / pdb_name)
        (stage / audit).replace(destination / audit)
    return destination / pdb_name


def export_trajectories(
    sources: dict[str, Path],
    frame_ids: Array,
    images: Array,
    export_dir: Path,
    region: Region,
) -> dict[str, Path]:
    if (
        not sources
        or not set(sources).issubset({"CryoDyna", "CryoSTAR"})
        or len({p.resolve() for p in sources.values()}) != len(sources)
    ):
        msg = "Supply a distinct refined input for each method"
        raise ValueError(msg)
    tracks = {
        method: load_refined(path, method, frame_ids)
        for method, path in sources.items()
    }
    reference_method = "CryoSTAR" if "CryoSTAR" in tracks else "CryoDyna"
    reference = initial_rrm1(tracks[reference_method], region)
    return {
        method: export_method(
            method,
            sources[method],
            track,
            frame_ids,
            images,
            reference,
            reference_method,
            export_dir,
            region,
        )
        for method, track in tracks.items()
    }
