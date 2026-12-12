"""Step 3: run DPVO on an ingested video. The ONLY module that imports DPVO.

Feeds the frames listed in frames.csv (undistorted with our calibration) to
`dpvo.dpvo.DPVO`, the same way DPVO's demo.py / evaluate_tum.py do, and writes:
    runs/run_XX/trajectory.tum   - timestamp tx ty tz qx qy qz qw (TUM format, no metric scale)
    runs/run_XX/points.ply       - sparse point cloud (optional)
Done when: a trajectory file exists for the pilot video.

DPVO is not deterministic (random patch selection): run it several times (default 5).
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from inspect_vo.calibrate import read_calib
from inspect_vo.ingest import video_hash


def _require_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _write_temp(path: Path, writer) -> Path:
    """Write one output beside its destination and return the temporary path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            writer(handle)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def load_dpvo_settings(config_path: Path | None = None) -> dict[str, Any]:
    """Load `dpvo` settings from a pipeline YAML file, expanding user `~` paths."""
    if config_path is None:
        local = Path("configs/default.yaml")
        cfg_file = local if local.is_file() else Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    else:
        cfg_file = Path(config_path).expanduser()
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Pipeline config file does not exist: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("dpvo"), dict):
        raise ValueError(f"Pipeline config {cfg_file} must define a `dpvo` mapping.")
    dpvo_cfg = raw["dpvo"]

    settings: dict[str, Any] = {
        "runs": _require_int(dpvo_cfg.get("runs", 5), "dpvo.runs", 1),
    }
    for key in ("repo", "network", "config"):
        value = dpvo_cfg.get(key)
        if value is not None:
            settings[key] = Path(str(value)).expanduser()
    if dpvo_cfg.get("scale") is not None:
        scale = float(dpvo_cfg["scale"])
        if isinstance(dpvo_cfg["scale"], bool) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"dpvo.scale must be finite and positive, got {dpvo_cfg['scale']!r}")
        settings["scale"] = scale
    if dpvo_cfg.get("buffer_size") is not None:
        settings["buffer_size"] = _require_int(dpvo_cfg["buffer_size"], "dpvo.buffer_size", 16)
    return settings


def load_ingested(
    workdir: Path,
    *,
    verify_hash: bool = True,
    allow_rotated: bool = False,
) -> tuple[dict[str, Any], list[tuple[int, float]], Path]:
    """Load and validate `video.json` and `frames.csv` from an ingest work directory."""
    workdir = Path(workdir)
    video_json = workdir / "video.json"
    frames_csv = workdir / "frames.csv"
    if not video_json.is_file():
        raise FileNotFoundError(f"Missing ingested metadata file: {video_json}")
    if not frames_csv.is_file():
        raise FileNotFoundError(f"Missing ingested frame table: {frames_csv}")

    metadata = json.loads(video_json.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("path"), str) or not metadata["path"]:
        raise ValueError(f"Invalid video.json metadata in {video_json}: missing source `path`.")

    video_path = Path(metadata["path"]).expanduser()
    if not video_path.is_file():
        raise FileNotFoundError(f"Ingested source video does not exist: {video_path}")

    expected_sha = metadata.get("sha256")
    if verify_hash and expected_sha:
        actual_sha = video_hash(video_path)
        if actual_sha.lower() != str(expected_sha).lower():
            raise ValueError(
                f"Source video SHA-256 mismatch for {video_path}: "
                f"expected {expected_sha}, got {actual_sha}."
            )

    rotation_raw = metadata.get("rotation", 0.0)
    rotation = float(0.0 if rotation_raw is None else rotation_raw)
    if not allow_rotated and not math.isclose(rotation % 360.0, 0.0, abs_tol=1e-3):
        raise ValueError(
            f"Video display rotation is {rotation:g} degrees (calibration is landscape-only). "
            "Confirm the displayed orientation matches your calibration and pass --allow-rotated, "
            "or re-record/transcode in landscape."
        )

    entries: list[tuple[int, float]] = []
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
                raise ValueError(
                    f"Timestamps in {frames_csv} must be finite and strictly increasing "
                    f"(got {timestamp} after {prev_ts} at row {row_num})."
                )
            entries.append((frame_idx, timestamp))
            prev_idx = frame_idx
            prev_ts = timestamp

    if not entries:
        raise ValueError(f"No frames listed in {frames_csv}.")
    return metadata, entries, video_path


def load_calibration(calib: Path, expected_size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read DPVO calibration and check sidecar JSON `image_size` if present."""
    calib_path = Path(calib).expanduser()
    if not calib_path.is_file():
        raise FileNotFoundError(f"Calibration file does not exist: {calib_path}")
    K, dist = read_calib(calib_path)

    if expected_size is not None and expected_size[0] is not None and expected_size[1] is not None:
        json_path = calib_path.with_suffix(".json")
        if json_path.is_file():
            rec = json.loads(json_path.read_text(encoding="utf-8"))
            img_size = rec.get("image_size")
            if isinstance(img_size, (list, tuple)) and len(img_size) == 2:
                calib_size = (int(img_size[0]), int(img_size[1]))
                if calib_size != (int(expected_size[0]), int(expected_size[1])):
                    raise ValueError(
                        f"Calibration image_size {calib_size} in {json_path} does not match "
                        f"video display dimensions {expected_size}."
                    )
    return K, dist


def prepare_frame_geometry(
    K: np.ndarray,
    dist: np.ndarray,
    size: tuple[int, int],
    resize: float = 1.0,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int], tuple[np.ndarray, np.ndarray] | None]:
    """Compute scaled DPVO intrinsics, mod-16 crop size, and undistortion remap tables."""
    if isinstance(resize, bool) or not math.isfinite(resize) or resize <= 0:
        raise ValueError(f"resize must be finite and positive, got {resize!r}")
    w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {size!r}")

    if resize == 1.0:
        scaled_w, scaled_h = w, h
    else:
        scaled_w, scaled_h = int(round(w * resize)), int(round(h * resize))

    crop_w = scaled_w - (scaled_w % 16)
    crop_h = scaled_h - (scaled_h % 16)
    if crop_w < 16 or crop_h < 16:
        raise ValueError(f"Cropped frame size {crop_w}x{crop_h} is too small for DPVO.")

    sx = scaled_w / w
    sy = scaled_h / h
    # Cropping only the bottom/right edges keeps the (0, 0) top-left origin and cx, cy unchanged.
    intrinsics = np.array(
        [K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy],
        dtype=np.float32,
    )
    maps: tuple[np.ndarray, np.ndarray] | None = None
    if dist.size > 0 and np.any(dist != 0):
        maps = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    return intrinsics, (scaled_w, scaled_h), (crop_w, crop_h), maps


def iter_ingested_frames(
    video_path: Path,
    frame_entries: list[tuple[int, float]],
    K: np.ndarray,
    dist: np.ndarray,
    *,
    resize: float = 1.0,
    expected_size: tuple[int, int] | None = None,
) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
    """Sequentially decode, undistort, resize, and mod-16 crop the frames listed in `frames.csv`."""
    if not frame_entries:
        raise ValueError("frame_entries must not be empty.")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    try:
        decoded_idx = 0
        entry_pos = 0
        frame_size: tuple[int, int] | None = None
        intrinsics: np.ndarray | None = None
        scaled_size: tuple[int, int] | None = None
        crop_size: tuple[int, int] | None = None
        maps: tuple[np.ndarray, np.ndarray] | None = None

        while entry_pos < len(frame_entries):
            ok, frame = cap.read()
            if not ok:
                break
            target_idx, timestamp = frame_entries[entry_pos]
            if decoded_idx == target_idx:
                h, w = frame.shape[:2]
                if frame_size is None:
                    if (
                        expected_size is not None
                        and expected_size[0] is not None
                        and expected_size[1] is not None
                        and (w, h) != (int(expected_size[0]), int(expected_size[1]))
                    ):
                        raise ValueError(
                            f"Decoded frame size {(w, h)} does not match expected size {expected_size}."
                        )
                    frame_size = (w, h)
                    intrinsics, scaled_size, crop_size, maps = prepare_frame_geometry(
                        K, dist, frame_size, resize=resize,
                    )
                elif (w, h) != frame_size:
                    raise ValueError(f"Frame size changed mid-video from {frame_size} to {(w, h)}.")

                if maps is not None:
                    frame = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
                if scaled_size != frame_size:
                    interp = cv2.INTER_AREA if resize < 1.0 else cv2.INTER_LINEAR
                    frame = cv2.resize(frame, scaled_size, interpolation=interp)

                crop_w, crop_h = crop_size
                cropped = np.ascontiguousarray(frame[:crop_h, :crop_w])
                yield target_idx, timestamp, cropped, intrinsics
                entry_pos += 1
            decoded_idx += 1

        if entry_pos < len(frame_entries):
            missing_idx = frame_entries[entry_pos][0]
            raise RuntimeError(
                f"Video {video_path} ended at decoded frame {decoded_idx} before reaching "
                f"frame {missing_idx} from frames.csv ({entry_pos}/{len(frame_entries)} read)."
            )
    finally:
        cap.release()


def write_trajectory(path: Path, timestamps: np.ndarray, poses: np.ndarray) -> Path:
    """Write a TUM trajectory file (`timestamp tx ty tz qx qy qz qw`) atomically."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64)
    if timestamps.ndim != 1 or len(timestamps) == 0:
        raise ValueError("timestamps must be a non-empty 1D array.")
    if poses.shape != (len(timestamps), 7):
        raise ValueError(f"poses must have shape ({len(timestamps)}, 7), got {poses.shape}.")
    if not np.isfinite(timestamps).all() or not np.isfinite(poses).all():
        raise ValueError("Trajectory contains non-finite timestamps or poses.")

    path = Path(path)
    data = np.column_stack([timestamps, poses])
    temp_path = _write_temp(
        path,
        lambda stream: np.savetxt(
            stream, data, fmt="%.9f", header="timestamp tx ty tz qx qy qz qw", comments="# ",
        ),
    )
    os.replace(temp_path, path)
    return path


def read_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a TUM trajectory file -> (timestamps (N,), poses (N, 7))."""
    path = Path(path)
    data = np.loadtxt(path, dtype=np.float64, comments="#")
    data = np.atleast_2d(data)
    if data.size == 0 or data.shape[1] != 8:
        raise ValueError(f"{path}: expected 8 columns (timestamp tx ty tz qx qy qz qw), got {data.shape}.")
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: trajectory contains non-finite values.")
    return data[:, 0].copy(), data[:, 1:].copy()


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> Path:
    """Write a sparse XYZ + RGB point cloud to ASCII PLY atomically."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (M, 3), got {points.shape}.")
    mask = np.isfinite(points).all(axis=1)
    valid_points = points[mask]
    if len(valid_points) == 0:
        raise ValueError("No finite 3D points to write.")

    if colors is None:
        valid_colors = np.full((len(valid_points), 3), 128, dtype=np.uint8)
    else:
        colors_arr = np.asarray(colors)
        if colors_arr.shape != (len(points), 3):
            raise ValueError(f"colors must have shape ({len(points)}, 3), got {colors_arr.shape}.")
        valid_colors = np.clip(np.rint(colors_arr[mask]), 0, 255).astype(np.uint8)

    path = Path(path)

    def _write(stream) -> None:
        stream.write(
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {len(valid_points)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        for (x, y, z), (r, g, b) in zip(valid_points, valid_colors, strict=True):
            stream.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")

    temp_path = _write_temp(path, _write)
    os.replace(temp_path, path)
    return path


def _import_dpvo(dpvo_repo: Path | None = None):
    """Lazily import torch and DPVO so CPU-only CLI usage and tests do not require CUDA."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to run DPVO. Run inside the DPVO WSL environment.") from exc

    try:
        from dpvo.config import cfg
        from dpvo.dpvo import DPVO
    except ImportError as first_exc:
        if dpvo_repo is not None:
            repo_path = Path(dpvo_repo).expanduser()
            if repo_path.is_dir() and str(repo_path) not in sys.path:
                sys.path.insert(0, str(repo_path))
                try:
                    from dpvo.config import cfg
                    from dpvo.dpvo import DPVO
                except ImportError as second_exc:
                    raise RuntimeError(
                        f"Could not import DPVO even after adding {repo_path} to sys.path."
                    ) from second_exc
            else:
                raise RuntimeError(f"Could not import DPVO and repo path does not exist: {repo_path}") from first_exc
        else:
            raise RuntimeError("Could not import DPVO. Run inside the DPVO WSL environment.") from first_exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run DPVO, but torch.cuda.is_available() is False.")
    return torch, cfg, DPVO


def _run_dpvo_tracker(
    frame_iter: Iterator[tuple[int, float, np.ndarray, np.ndarray]],
    *,
    network: Path,
    dpvo_config: Path,
    dpvo_repo: Path | None,
    seed: int | None,
    buffer_size: int | None,
    save_points: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    torch, cfg, DPVO = _import_dpvo(dpvo_repo)

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    run_cfg = cfg.clone()
    run_cfg.merge_from_file(str(dpvo_config))
    if buffer_size is not None:
        run_cfg.BUFFER_SIZE = buffer_size

    slam = None
    try:
        with torch.no_grad():
            for _, timestamp, frame, intrinsics in frame_iter:
                image_tensor = torch.from_numpy(frame).permute(2, 0, 1).cuda()
                intrinsics_tensor = torch.from_numpy(intrinsics).to(device="cuda", dtype=torch.float32)
                if slam is None:
                    _, ht, wd = image_tensor.shape
                    # DPVO.load_weights checks isinstance(network, str), so never pass a Path.
                    slam = DPVO(run_cfg, str(network), ht=ht, wd=wd, viz=False)
                slam(float(timestamp), image_tensor, intrinsics_tensor)

            if slam is None or not slam.is_initialized:
                raise RuntimeError(
                    "DPVO failed to initialize tracking (too few frames or insufficient camera motion)."
                )
            poses, tstamps = slam.terminate()
            points = None
            colors = None
            if save_points and int(slam.m) > 0:
                m = int(slam.m)
                points = slam.pg.points_.detach().cpu().numpy()[:m].copy()
                colors = slam.pg.colors_.view(-1, 3).detach().cpu().numpy()[:m].copy()
        return tstamps, poses, points, colors
    finally:
        if slam is not None:
            del slam
        torch.cuda.empty_cache()


def run_dpvo(
    workdir: Path,
    calib: Path,
    network: Path,
    dpvo_config: Path,
    run_index: int = 0,
    seed: int | None = None,
    *,
    save_points: bool = True,
    resize: float = 1.0,
    allow_rotated: bool = False,
    dpvo_repo: Path | None = None,
    buffer_size: int | None = None,
    verify_hash: bool = True,
    _runner=None,
) -> Path:
    """One DPVO run over the ingested frames. Returns the trajectory file path."""
    _require_int(run_index, "run_index", 0)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")
    if buffer_size is not None:
        _require_int(buffer_size, "buffer_size", 16)

    workdir = Path(workdir)
    calib_path = Path(calib).expanduser()
    network_path = Path(network).expanduser()
    dpvo_config_path = Path(dpvo_config).expanduser()
    repo_path = Path(dpvo_repo).expanduser() if dpvo_repo is not None else None
    if _runner is None:
        if not network_path.is_file():
            raise FileNotFoundError(f"DPVO network checkpoint does not exist: {network_path}")
        if not dpvo_config_path.is_file():
            raise FileNotFoundError(f"DPVO config file does not exist: {dpvo_config_path}")

    metadata, frame_entries, video_path = load_ingested(
        workdir, verify_hash=verify_hash, allow_rotated=allow_rotated,
    )
    raw_size = (metadata.get("width"), metadata.get("height"))
    expected_size = raw_size if raw_size[0] is not None and raw_size[1] is not None else None
    K, dist = load_calibration(calib_path, expected_size=expected_size)

    frame_iter = iter_ingested_frames(
        video_path, frame_entries, K, dist, resize=resize, expected_size=expected_size,
    )
    runner = _run_dpvo_tracker if _runner is None else _runner
    tstamps, poses, points, colors = runner(
        frame_iter,
        network=network_path,
        dpvo_config=dpvo_config_path,
        dpvo_repo=repo_path,
        seed=seed,
        buffer_size=buffer_size,
        save_points=save_points,
    )

    tstamps_arr = np.asarray(tstamps, dtype=np.float64)
    poses_arr = np.asarray(poses, dtype=np.float64)
    expected_ts = np.array([ts for _, ts in frame_entries], dtype=np.float64)
    if len(poses_arr) != len(frame_entries) or tstamps_arr.shape != expected_ts.shape:
        raise RuntimeError(
            f"DPVO returned {len(poses_arr)} poses for {len(frame_entries)} ingested frames."
        )
    if not np.allclose(tstamps_arr, expected_ts, rtol=0.0, atol=1e-9):
        raise RuntimeError("DPVO output timestamps do not match frames.csv source timestamps.")
    if not np.isfinite(poses_arr).all():
        raise RuntimeError("DPVO returned non-finite camera poses.")

    run_dir = workdir / "runs" / f"run_{run_index:02d}"
    traj_path = write_trajectory(run_dir / "trajectory.tum", tstamps_arr, poses_arr)
    if save_points and points is not None and len(points) > 0:
        write_ply(run_dir / "points.ply", points, colors)
    return traj_path


def run_trials(
    workdir: Path,
    calib: Path,
    network: Path,
    dpvo_config: Path,
    runs: int = 5,
    base_seed: int | None = None,
    **kwargs,
) -> list[Path]:
    """Run DPVO `runs` times on an ingested video and return trajectory file paths."""
    _require_int(runs, "runs", 1)
    if base_seed is not None and (isinstance(base_seed, bool) or not isinstance(base_seed, int)):
        raise ValueError(f"base_seed must be an integer or None, got {base_seed!r}")

    outputs: list[Path] = []
    for run_index in range(runs):
        seed = None if base_seed is None else base_seed + run_index
        outputs.append(
            run_dpvo(
                workdir, calib, network, dpvo_config,
                run_index=run_index, seed=seed, **kwargs,
            )
        )
    return outputs
