"""Step 6: project the 3D path onto the floor plane -> top-down 2D map.

Fit a plane to the camera positions; its least-variance axis (smallest singular vector)
is taken as vertical. This is valid for single-floor walks only. Project onto the plane
and write:
    map.json  - per frame: frame_index, x, y (metres), segment id
    map.png   - plot of the path
Done when: the pilot's map looks like the corridor.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from inspect_vo.scale import load_frame_table
from inspect_vo.trajectory import read_trajectory


def _validate_positions(positions: np.ndarray, min_rows: int = 3) -> np.ndarray:
    arr = np.asarray(positions)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"positions must be a numeric (N, 3) array, got dtype {arr.dtype}.")
    arr = arr.astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < min_rows:
        raise ValueError(f"positions must have shape (N, 3) with N >= {min_rows}, got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("positions contains non-finite values.")
    return arr


def _canonical_sign(vec: np.ndarray) -> np.ndarray:
    unit = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(unit))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize a near-zero vector.")
    unit = unit / norm
    pivot = int(np.argmax(np.abs(unit)))
    if unit[pivot] < 0.0:
        unit = -unit
    return unit


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def floor_plane(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centroid (3,), unit normal (3,)) of the best-fit plane."""
    pts = _validate_positions(positions, min_rows=3)
    centroid = pts.mean(axis=0)
    _, s, vh = np.linalg.svd(pts - centroid, full_matrices=False)
    if s[0] <= 1e-12:
        raise ValueError("Positions have zero spatial extent; cannot fit a floor plane.")
    if s[1] <= 1e-12:
        raise ValueError("Positions are collinear; cannot determine a unique floor plane.")
    normal = _canonical_sign(vh[2])
    return centroid, normal


def project_to_2d(positions: np.ndarray) -> np.ndarray:
    """(N, 2) top-down coordinates, in the same units as the input."""
    pts = _validate_positions(positions, min_rows=3)
    centroid = pts.mean(axis=0)
    _, s, vh = np.linalg.svd(pts - centroid, full_matrices=False)
    if s[0] <= 1e-12:
        raise ValueError("Positions have zero spatial extent; cannot project to 2D.")

    normal = _canonical_sign(vh[2])
    u = vh[0] / np.linalg.norm(vh[0])
    disp = pts[-1] - pts[0]
    proj_disp = float(np.dot(disp, u))
    if abs(proj_disp) > 1e-9:
        if proj_disp < 0.0:
            u = -u
    else:
        u = _canonical_sign(u)
    v = np.cross(normal, u)
    v = v / np.linalg.norm(v)

    basis = np.column_stack([u, v])
    return np.asarray((pts - pts[0]) @ basis, dtype=np.float64)


def _normalize_segments(n_rows: int, segments: list[tuple[int, int]] | None) -> list[tuple[int, int]]:
    if segments is None:
        return [(0, n_rows)]
    if not segments:
        raise ValueError("segments must not be empty.")
    normalized: list[tuple[int, int]] = []
    expected_start = 0
    for seg in segments:
        if len(seg) != 2:
            raise ValueError(f"Each segment must be (start, end_exclusive), got {seg!r}.")
        start, end = seg
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, np.integer))
            or not isinstance(end, (int, np.integer))
        ):
            raise ValueError(f"Segment bounds must be integers, got {seg!r}.")
        start_i, end_i = int(start), int(end)
        if start_i != expected_start or end_i <= start_i or end_i > n_rows:
            raise ValueError(
                f"Segments must partition [0, {n_rows}) without gaps or overlap; got {seg!r}."
            )
        normalized.append((start_i, end_i))
        expected_start = end_i
    if expected_start != n_rows:
        raise ValueError(f"Segments must cover [0, {n_rows}) completely; ended at {expected_start}.")
    return normalized


def _render_map_png(
    path: Path,
    xy: np.ndarray,
    segments: list[tuple[int, int]],
    *,
    units: str,
    title: str,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(8, 6), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    for seg_id, (start, end) in enumerate(segments):
        seg_xy = xy[start:end]
        label = f"Segment {seg_id}" if len(segments) > 1 else "Camera path"
        ax.plot(seg_xy[:, 0], seg_xy[:, 1], linewidth=1.8, label=label)

    ax.scatter([xy[0, 0]], [xy[0, 1]], color="#16a34a", s=55, zorder=5, label="Start")
    ax.scatter([xy[-1, 0]], [xy[-1, 1]], color="#dc2626", marker="s", s=55, zorder=5, label="End")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    axis_unit = "m" if units == "metres" else "arbitrary units"
    ax.set_xlabel(f"X ({axis_unit})")
    ax.set_ylabel(f"Y ({axis_unit})")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()

    handle = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            fig.savefig(handle, format="png", dpi=150)
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def write_map(
    workdir: Path,
    frame_indices: np.ndarray,
    xy: np.ndarray,
    *,
    timestamps: np.ndarray | None = None,
    segments: list[tuple[int, int]] | None = None,
    units: str = "metres",
    meta: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write map.json and map.png."""
    workdir = Path(workdir)
    idx_arr = np.asarray(frame_indices)
    if idx_arr.ndim != 1 or len(idx_arr) == 0 or idx_arr.dtype == bool or not np.issubdtype(idx_arr.dtype, np.integer):
        raise ValueError("frame_indices must be a non-empty 1D integer array.")

    xy_arr = np.asarray(xy)
    if xy_arr.dtype == bool or not np.issubdtype(xy_arr.dtype, np.number):
        raise ValueError(f"xy must be a numeric (N, 2) array, got dtype {xy_arr.dtype}.")
    xy_arr = xy_arr.astype(np.float64, copy=False)
    if xy_arr.ndim != 2 or xy_arr.shape != (len(idx_arr), 2):
        raise ValueError(f"xy must have shape ({len(idx_arr)}, 2), got {xy_arr.shape}.")
    if not np.isfinite(xy_arr).all():
        raise ValueError("xy contains non-finite values.")

    ts_arr: np.ndarray | None = None
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=np.float64)
        if ts_arr.shape != (len(idx_arr),) or not np.isfinite(ts_arr).all():
            raise ValueError(f"timestamps must be finite with shape ({len(idx_arr)},).")

    norm_segments = _normalize_segments(len(idx_arr), segments)
    seg_ids = np.empty(len(idx_arr), dtype=np.int64)
    path_length = 0.0
    segment_records: list[dict[str, int]] = []
    for seg_id, (start, end) in enumerate(norm_segments):
        seg_ids[start:end] = seg_id
        if end - start >= 2:
            path_length += float(np.linalg.norm(np.diff(xy_arr[start:end], axis=0), axis=1).sum())
        segment_records.append({
            "id": seg_id,
            "start_row": start,
            "end_row_exclusive": end,
            "start_frame": int(idx_arr[start]),
            "end_frame": int(idx_arr[end - 1]),
        })

    frames: list[dict[str, Any]] = []
    for row in range(len(idx_arr)):
        entry: dict[str, Any] = {
            "frame_index": int(idx_arr[row]),
            "x": float(xy_arr[row, 0]),
            "y": float(xy_arr[row, 1]),
            "segment": int(seg_ids[row]),
        }
        if ts_arr is not None:
            entry["source_timestamp_s"] = float(ts_arr[row])
        frames.append(entry)

    payload: dict[str, Any] = {
        "version": 1,
        "units": units,
    }
    if meta:
        for key in ("run", "source_trajectory", "plane"):
            if key in meta:
                payload[key] = meta[key]
    payload["summary"] = {
        "num_frames": len(idx_arr),
        "num_segments": len(norm_segments),
        "path_length": path_length,
    }
    payload["segments"] = segment_records
    payload["frames"] = frames

    json_path = workdir / "map.json"
    _atomic_write_bytes(json_path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))

    run_label = meta.get("run") if meta else None
    title = f"Top-down camera path ({run_label})" if run_label else "Top-down camera path"
    if units != "metres":
        title += " — unscaled"
    png_path = _render_map_png(workdir / "map.png", xy_arr, norm_segments, units=units, title=title)
    return json_path, png_path


def _find_run_trajectory(run_dir: Path) -> tuple[Path, str, list[str]]:
    metric = run_dir / "trajectory_metric.tum"
    raw = run_dir / "trajectory.tum"
    if metric.is_file():
        return metric, "metres", []
    if raw.is_file():
        return raw, "arbitrary", [
            f"{run_dir.name}: trajectory_metric.tum not found; flattening unscaled {raw.name} (arbitrary units)."
        ]
    raise FileNotFoundError(
        f"No trajectory_metric.tum or trajectory.tum found in {run_dir}."
    )


def flatten_run(
    workdir: Path,
    run_dir: Path,
    *,
    frame_indices: np.ndarray | None = None,
    frame_timestamps: np.ndarray | None = None,
    segments: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Flatten one `run_XX` trajectory onto its best-fit floor plane and write map artifacts."""
    workdir = Path(workdir)
    run_dir = Path(run_dir)
    if frame_indices is None or frame_timestamps is None:
        frame_indices, frame_timestamps = load_frame_table(workdir)

    source_path, units, warnings = _find_run_trajectory(run_dir)
    timestamps, poses = read_trajectory(source_path)
    if len(timestamps) != len(frame_indices) or not np.allclose(timestamps, frame_timestamps, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"Trajectory {source_path} does not align with {workdir / 'frames.csv'} timestamps."
        )

    positions = poses[:, :3]
    xy = project_to_2d(positions)
    try:
        centroid, normal = floor_plane(positions)
        residual_rms = float(np.sqrt(np.mean(((positions - centroid) @ normal) ** 2)))
        collinear = False
    except ValueError:
        centroid = positions.mean(axis=0)
        _, _, vh = np.linalg.svd(positions - centroid, full_matrices=False)
        normal = _canonical_sign(vh[2])
        residual_rms = 0.0
        collinear = True

    plane_meta: dict[str, Any] = {
        "centroid": [float(v) for v in centroid],
        "normal": [float(v) for v in normal],
        "residual_rms": residual_rms,
        "collinear": collinear,
    }
    json_path, png_path = write_map(
        run_dir,
        frame_indices,
        xy,
        timestamps=timestamps,
        segments=segments,
        units=units,
        meta={
            "run": run_dir.name,
            "source_trajectory": source_path.name,
            "plane": plane_meta,
        },
    )

    norm_segments = _normalize_segments(len(frame_indices), segments)
    path_length = 0.0
    for start, end in norm_segments:
        if end - start >= 2:
            path_length += float(np.linalg.norm(np.diff(xy[start:end], axis=0), axis=1).sum())

    return {
        "run": run_dir.name,
        "units": units,
        "source_trajectory": source_path.name,
        "path_length": path_length,
        "num_frames": len(frame_indices),
        "num_segments": len(norm_segments),
        "plane": plane_meta,
        "warnings": warnings,
        "map_json": str(json_path),
        "map_png": str(png_path),
    }


def flatten_workdir(workdir: Path, *, run_index: int | None = None) -> dict[str, Any]:
    """Flatten one or all `run_XX` directories and promote the median-length run to `workdir/`."""
    workdir = Path(workdir)
    frame_indices, frame_timestamps = load_frame_table(workdir)

    if run_index is not None:
        if isinstance(run_index, bool) or not isinstance(run_index, (int, np.integer)) or int(run_index) < 0:
            raise ValueError(f"run_index must be a non-negative integer, got {run_index!r}")
        run_dir = workdir / "runs" / f"run_{int(run_index):02d}"
        _find_run_trajectory(run_dir)
        run_dirs = [run_dir]
    else:
        runs_root = workdir / "runs"
        candidates = sorted(p for p in runs_root.glob("run_*") if p.is_dir()) if runs_root.is_dir() else []
        run_dirs = [
            d for d in candidates
            if (d / "trajectory_metric.tum").is_file() or (d / "trajectory.tum").is_file()
        ]
        if not run_dirs:
            raise FileNotFoundError(
                f"No run_* trajectories (trajectory_metric.tum or trajectory.tum) found under {runs_root}."
            )

    records = [
        flatten_run(
            workdir,
            run_dir,
            frame_indices=frame_indices,
            frame_timestamps=frame_timestamps,
        )
        for run_dir in run_dirs
    ]

    if len(records) == 1:
        selected = records[0]
    else:
        median_len = float(np.median([rec["path_length"] for rec in records]))
        selected = min(records, key=lambda rec: abs(rec["path_length"] - median_len))

    top_json = _atomic_write_bytes(workdir / "map.json", Path(selected["map_json"]).read_bytes())
    top_png = _atomic_write_bytes(workdir / "map.png", Path(selected["map_png"]).read_bytes())
    return {
        "selected_run": selected["run"],
        "map_json": str(top_json),
        "map_png": str(top_png),
        "runs": records,
    }
