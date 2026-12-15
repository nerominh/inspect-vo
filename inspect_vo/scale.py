"""Step 5: give the path metric scale from one known distance.

The user names two frames (camera over mark A, camera over mark B) and the real
distance between the marks. scale = real distance / estimated distance between the
two camera positions; every position is multiplied by it.
Done when: the pilot's two floor marks come out at the measured distance.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from inspect_vo.trajectory import read_trajectory, write_trajectory


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _require_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return num


def _validate_positions(positions: np.ndarray, min_rows: int) -> np.ndarray:
    arr = np.asarray(positions)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"positions must be a numeric (N, 3) array, got dtype {arr.dtype}.")
    arr = arr.astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < min_rows:
        raise ValueError(f"positions must have shape (N, 3) with N >= {min_rows}, got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("positions contains non-finite values.")
    return arr


def _write_temp_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def scale_factor(positions: np.ndarray, frame_a: int, frame_b: int, distance_m: float) -> float:
    """Metres per unit of the unscaled DPVO path."""
    pts = _validate_positions(positions, min_rows=2)
    idx_a = _require_non_negative_int(frame_a, "frame_a")
    idx_b = _require_non_negative_int(frame_b, "frame_b")
    if idx_a >= len(pts) or idx_b >= len(pts):
        raise ValueError(
            f"Frame indices ({idx_a}, {idx_b}) out of range for {len(pts)} positions."
        )
    if idx_a == idx_b:
        raise ValueError(f"frame_a and frame_b must be distinct, got {idx_a}.")
    dist_m = _require_positive_float(distance_m, "distance_m")

    estimated = float(np.linalg.norm(pts[idx_b] - pts[idx_a]))
    if not math.isfinite(estimated) or estimated <= 1e-12:
        raise ValueError(
            "Estimated distance between frames is zero; choose two frames where the camera moved."
        )
    return float(dist_m / estimated)


def apply_scale(positions: np.ndarray, factor: float) -> np.ndarray:
    """Positions (N, 3) in metres."""
    pts = _validate_positions(positions, min_rows=1)
    scale = _require_positive_float(factor, "factor")
    return np.array(pts * scale, dtype=np.float64, copy=True)


def load_frame_table(workdir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read `frames.csv` -> (frame_indices (N,), source_timestamps (N,))."""
    frames_csv = Path(workdir) / "frames.csv"
    if not frames_csv.is_file():
        raise FileNotFoundError(f"Missing ingested frame table: {frames_csv}")

    indices: list[int] = []
    timestamps: list[float] = []
    with frames_csv.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "frame_index" not in reader.fieldnames or "source_timestamp_s" not in reader.fieldnames:
            raise ValueError(f"{frames_csv} must have `frame_index` and `source_timestamp_s` columns.")
        prev_idx = -1
        prev_ts: float | None = None
        for row_num, row in enumerate(reader, start=2):
            try:
                frame_idx = int(row["frame_index"])
                timestamp = float(row["source_timestamp_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid frame row {row_num} in {frames_csv}: {row!r}") from exc
            if frame_idx < 0 or frame_idx <= prev_idx:
                raise ValueError(f"Frame indices in {frames_csv} must be non-negative and strictly increasing.")
            if not math.isfinite(timestamp) or (prev_ts is not None and timestamp <= prev_ts):
                raise ValueError(f"Timestamps in {frames_csv} must be finite and strictly increasing.")
            indices.append(frame_idx)
            timestamps.append(timestamp)
            prev_idx = frame_idx
            prev_ts = timestamp

    if not indices:
        raise ValueError(f"No frames listed in {frames_csv}.")
    return np.asarray(indices, dtype=np.int64), np.asarray(timestamps, dtype=np.float64)


def resolve_frame_row(frame_indices: np.ndarray, frame_index: int) -> int:
    """Map an original `frame_index` from `frames.csv` to its 0-based trajectory row."""
    indices = np.asarray(frame_indices)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("frame_indices must be a non-empty 1D array.")
    target = _require_non_negative_int(frame_index, "frame_index")

    pos = int(np.searchsorted(indices, target))
    if pos < len(indices) and int(indices[pos]) == target:
        return pos

    neighbors: list[int] = []
    if pos > 0:
        neighbors.append(int(indices[pos - 1]))
    if pos < len(indices):
        neighbors.append(int(indices[pos]))
    raise ValueError(
        f"Frame {target} is not present in frames.csv (nearest available frames: {neighbors})."
    )


def scale_run(
    workdir: Path,
    run_dir: Path,
    frame_a: int,
    frame_b: int,
    distance_m: float,
    *,
    frame_indices: np.ndarray | None = None,
    frame_timestamps: np.ndarray | None = None,
) -> dict[str, Any]:
    """Scale one `run_XX` trajectory to metres and write `trajectory_metric.tum` + `scale.json`."""
    workdir = Path(workdir)
    run_dir = Path(run_dir)
    if frame_indices is None or frame_timestamps is None:
        frame_indices, frame_timestamps = load_frame_table(workdir)

    idx_a = _require_non_negative_int(frame_a, "frame_a")
    idx_b = _require_non_negative_int(frame_b, "frame_b")
    if idx_a == idx_b:
        raise ValueError(f"frame_a and frame_b must be distinct, got {idx_a}.")
    row_a = resolve_frame_row(frame_indices, idx_a)
    row_b = resolve_frame_row(frame_indices, idx_b)

    traj_path = run_dir / "trajectory.tum"
    if not traj_path.is_file():
        raise FileNotFoundError(f"Missing trajectory file: {traj_path}")
    timestamps, poses = read_trajectory(traj_path)
    if len(timestamps) != len(frame_indices) or not np.allclose(timestamps, frame_timestamps, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"Trajectory {traj_path} does not align with {workdir / 'frames.csv'} timestamps."
        )

    estimated = float(np.linalg.norm(poses[row_b, :3] - poses[row_a, :3]))
    factor = scale_factor(poses[:, :3], row_a, row_b, distance_m)

    scaled_poses = poses.copy()
    scaled_poses[:, :3] = apply_scale(poses[:, :3], factor)
    metric_path = write_trajectory(run_dir / "trajectory_metric.tum", timestamps, scaled_poses)

    record: dict[str, Any] = {
        "run": run_dir.name,
        "frame_a": idx_a,
        "frame_b": idx_b,
        "row_a": row_a,
        "row_b": row_b,
        "timestamp_a_s": float(timestamps[row_a]),
        "timestamp_b_s": float(timestamps[row_b]),
        "distance_m": float(distance_m),
        "estimated_distance_unscaled": estimated,
        "scale_factor": factor,
        "units": "metres",
        "trajectory_file": metric_path.name,
    }
    scale_json = run_dir / "scale.json"
    temp_json = _write_temp_json(scale_json, record)
    os.replace(temp_json, scale_json)
    return record


def scale_workdir(
    workdir: Path,
    frame_a: int,
    frame_b: int,
    distance_m: float,
    *,
    run_index: int | None = None,
) -> list[dict[str, Any]]:
    """Scale one or all `run_XX` trajectories in `workdir` using a known distance."""
    workdir = Path(workdir)
    frame_indices, frame_timestamps = load_frame_table(workdir)

    if run_index is not None:
        idx = _require_non_negative_int(run_index, "run_index")
        run_dir = workdir / "runs" / f"run_{idx:02d}"
        if not (run_dir / "trajectory.tum").is_file():
            raise FileNotFoundError(f"Missing trajectory file: {run_dir / 'trajectory.tum'}")
        run_dirs = [run_dir]
    else:
        run_dirs = [path.parent for path in sorted((workdir / "runs").glob("run_*/trajectory.tum"))]
        if not run_dirs:
            raise FileNotFoundError(f"No run_*/trajectory.tum files found under {workdir / 'runs'}")

    return [
        scale_run(
            workdir,
            run_dir,
            frame_a,
            frame_b,
            distance_m,
            frame_indices=frame_indices,
            frame_timestamps=frame_timestamps,
        )
        for run_dir in run_dirs
    ]
