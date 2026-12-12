"""Step 3 unit tests for trajectory preparation, I/O, validation, and CLI wiring."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from inspect_vo import cli
from inspect_vo.calibrate import write_calib
from inspect_vo.ingest import video_hash
from inspect_vo.trajectory import (
    load_calibration,
    load_dpvo_settings,
    load_ingested,
    prepare_frame_geometry,
    read_trajectory,
    run_dpvo,
    run_trials,
    write_ply,
    write_trajectory,
)


def _write_test_video(path: Path, n_frames: int = 10, size: tuple[int, int] = (640, 480)) -> None:
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    assert vw.isOpened(), "OpenCV cannot write mp4 here"
    try:
        for idx in range(n_frames):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.rectangle(img, (20 + idx * 10, 40), (120 + idx * 10, 140), (255, 255, 255), -1)
            vw.write(img)
    finally:
        vw.release()


def _write_ingest_workdir(
    workdir: Path,
    video_path: Path,
    entries: list[tuple[int, float]],
    *,
    width: int = 640,
    height: int = 480,
    rotation: float = 0.0,
    sha256: str | None = None,
) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "path": str(video_path.resolve()),
        "width": width,
        "height": height,
        "coded_width": width,
        "coded_height": height,
        "rotation": rotation,
        "frame_count": max(idx for idx, _ in entries) + 1 if entries else 0,
        "frames_used": len(entries),
        "stride": 1,
        "sha256": sha256 if sha256 is not None else video_hash(video_path),
        "start_time_s": entries[0][1] if entries else 0.0,
    }
    (workdir / "video.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (workdir / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "source_timestamp_s"])
        writer.writerows((idx, f"{ts:.9f}") for idx, ts in entries)


def test_trajectory_import_is_lazy():
    """Importing inspect_vo.trajectory must not eagerly import torch or dpvo."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, inspect_vo.trajectory; assert 'dpvo' not in sys.modules and 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_tum_trajectory_roundtrip(tmp_path):
    traj = tmp_path / "runs" / "run_00" / "trajectory.tum"
    ts = np.array([0.0, 0.033333333, 0.081234567])
    poses = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.1, -0.2, 0.3, 0.01, 0.02, 0.03, 0.999],
        [0.25, -0.4, 0.6, 0.02, 0.04, 0.06, 0.997],
    ])
    write_trajectory(traj, ts, poses)
    ts_read, poses_read = read_trajectory(traj)
    np.testing.assert_allclose(ts_read, ts, atol=1e-9)
    np.testing.assert_allclose(poses_read, poses, atol=1e-9)


def test_write_ply_filters_non_finite(tmp_path):
    ply_path = tmp_path / "points.ply"
    points = np.array([
        [1.0, 2.0, 3.0],
        [np.nan, 0.0, 1.0],
        [-0.5, 0.25, 4.5],
        [np.inf, 1.0, 2.0],
    ])
    colors = np.array([
        [255.0, 0.0, 10.0],
        [1.0, 2.0, 3.0],
        [12.4, 34.6, 260.0],
        [0.0, 0.0, 0.0],
    ])
    write_ply(ply_path, points, colors)
    lines = ply_path.read_text(encoding="utf-8").splitlines()
    assert "element vertex 2" in lines
    end_idx = lines.index("end_header")
    vertex_lines = lines[end_idx + 1:]
    assert len(vertex_lines) == 2
    assert vertex_lines[0].endswith("255 0 10")
    assert vertex_lines[1].endswith("12 35 255")


def test_prepare_frame_geometry_crops_and_scales():
    K = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)

    intr_full, scaled_full, crop_full, maps_full = prepare_frame_geometry(K, dist, (1920, 1080), resize=1.0)
    assert scaled_full == (1920, 1080)
    assert crop_full == (1920, 1072)
    np.testing.assert_allclose(intr_full, [1400.0, 1400.0, 960.0, 540.0])
    assert maps_full is None

    intr_half, scaled_half, crop_half, _ = prepare_frame_geometry(K, dist, (1920, 1080), resize=0.5)
    assert scaled_half == (960, 540)
    assert crop_half == (960, 528)
    np.testing.assert_allclose(intr_half, [700.0, 700.0, 480.0, 270.0])

    intr_vga, scaled_vga, crop_vga, _ = prepare_frame_geometry(
        np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
        np.array([-0.1, 0.02, 0.0, 0.0, 0.0]),
        (640, 480),
        resize=1.0,
    )
    assert scaled_vga == (640, 480)
    assert crop_vga == (640, 480)
    np.testing.assert_allclose(intr_vga, [500.0, 500.0, 320.0, 240.0])


def test_load_ingested_validation_guards(tmp_path):
    video = tmp_path / "walk.mp4"
    _write_test_video(video, n_frames=4)

    # Hash mismatch fails.
    bad_hash_dir = tmp_path / "bad_hash"
    _write_ingest_workdir(bad_hash_dir, video, [(0, 0.0), (1, 0.033)], sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_ingested(bad_hash_dir)

    # Non-zero display rotation fails unless allow_rotated=True.
    rot_dir = tmp_path / "rotated"
    _write_ingest_workdir(rot_dir, video, [(0, 0.0), (1, 0.033)], rotation=-90.0)
    with pytest.raises(ValueError, match="display rotation"):
        load_ingested(rot_dir)
    meta, entries, _ = load_ingested(rot_dir, allow_rotated=True)
    assert meta["rotation"] == -90.0 and len(entries) == 2

    # Duplicate source_timestamp_s fails.
    dup_ts_dir = tmp_path / "dup_ts"
    _write_ingest_workdir(dup_ts_dir, video, [(0, 0.1), (1, 0.1)])
    with pytest.raises(ValueError, match="strictly increasing"):
        load_ingested(dup_ts_dir)


def test_load_calibration_checks_json_image_size(tmp_path):
    calib_txt = tmp_path / "phone.txt"
    K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
    write_calib(calib_txt, K, np.zeros(5))
    calib_txt.with_suffix(".json").write_text(json.dumps({"image_size": [1280, 720]}), encoding="utf-8")

    K_ok, _ = load_calibration(calib_txt, expected_size=(1280, 720))
    np.testing.assert_allclose(K_ok, K)
    with pytest.raises(ValueError, match="image_size"):
        load_calibration(calib_txt, expected_size=(1920, 1080))


def test_run_dpvo_and_run_trials_with_fake_runner(tmp_path):
    video = tmp_path / "corridor.mp4"
    _write_test_video(video, n_frames=10, size=(640, 480))
    entries = [(0, 0.50), (2, 0.567), (4, 0.65), (6, 0.72), (8, 0.80)]
    workdir = tmp_path / "work"
    _write_ingest_workdir(workdir, video, entries, width=640, height=480)

    calib = tmp_path / "calib.txt"
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    write_calib(calib, K, np.array([-0.08, 0.02, 0.0, 0.0, 0.0]))
    calib.with_suffix(".json").write_text(json.dumps({"image_size": [640, 480]}), encoding="utf-8")

    seen_calls: list[dict] = []

    def fake_runner(frame_iter, *, network, dpvo_config, dpvo_repo, seed, buffer_size, save_points):
        frames = list(frame_iter)
        seen_calls.append({
            "indices": [item[0] for item in frames],
            "timestamps": [item[1] for item in frames],
            "shapes": [item[2].shape for item in frames],
            "seed": seed,
            "save_points": save_points,
        })
        ts = np.array([item[1] for item in frames], dtype=np.float64)
        poses = np.zeros((len(frames), 7), dtype=np.float64)
        poses[:, 0] = np.arange(len(frames)) * 0.1
        poses[:, 6] = 1.0
        pts = np.array([[0.1, 0.2, 1.5], [0.3, -0.1, 2.0]], dtype=np.float32)
        clrs = np.array([[100, 150, 200], [50, 60, 70]], dtype=np.uint8)
        return ts, poses, pts, clrs

    outputs = run_trials(
        workdir,
        calib,
        tmp_path / "dpvo.pth",
        tmp_path / "dpvo.yaml",
        runs=2,
        base_seed=100,
        _runner=fake_runner,
    )
    assert outputs == [
        workdir / "runs" / "run_00" / "trajectory.tum",
        workdir / "runs" / "run_01" / "trajectory.tum",
    ]
    assert [c["seed"] for c in seen_calls] == [100, 101]
    assert seen_calls[0]["indices"] == [0, 2, 4, 6, 8]
    assert seen_calls[0]["shapes"] == [(480, 640, 3)] * 5
    for idx, traj_path in enumerate(outputs):
        assert traj_path.is_file()
        assert (workdir / "runs" / f"run_{idx:02d}" / "points.ply").is_file()
        ts_read, poses_read = read_trajectory(traj_path)
        np.testing.assert_allclose(ts_read, [ts for _, ts in entries], atol=1e-9)
        assert poses_read.shape == (5, 7)

    # Timestamp mismatch from runner must fail.
    def bad_ts_runner(frame_iter, **kwargs):
        frames = list(frame_iter)
        ts = np.arange(len(frames), dtype=np.float64)
        poses = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (len(frames), 1))
        return ts, poses, None, None

    with pytest.raises(RuntimeError, match="timestamps"):
        run_dpvo(workdir, calib, tmp_path / "dpvo.pth", tmp_path / "dpvo.yaml", _runner=bad_ts_runner)

    # Non-finite poses from runner must fail.
    def nan_pose_runner(frame_iter, **kwargs):
        frames = list(frame_iter)
        ts = np.array([item[1] for item in frames], dtype=np.float64)
        poses = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (len(frames), 1))
        poses[1, 0] = np.nan
        return ts, poses, None, None

    with pytest.raises(RuntimeError, match="non-finite"):
        run_dpvo(workdir, calib, tmp_path / "dpvo.pth", tmp_path / "dpvo.yaml", _runner=nan_pose_runner)


def test_cli_track_loads_config_and_applies_overrides(monkeypatch, tmp_path, capsys):
    import inspect_vo.trajectory as traj_module

    recorded: list[dict] = []

    def fake_run_trials(workdir, calib, network, dpvo_config, runs=5, base_seed=None, **kwargs):
        recorded.append({
            "workdir": workdir,
            "calib": calib,
            "network": network,
            "dpvo_config": dpvo_config,
            "runs": runs,
            "base_seed": base_seed,
            **kwargs,
        })
        return [workdir / "runs" / f"run_{i:02d}" / "trajectory.tum" for i in range(runs)]

    monkeypatch.setattr(traj_module, "run_trials", fake_run_trials)

    # Default config check.
    defaults = load_dpvo_settings(None)
    assert defaults["runs"] == 5
    rc = cli.main(["track", str(tmp_path / "work"), "--calib", str(tmp_path / "c.txt")])
    assert rc == 0
    assert recorded[-1]["runs"] == defaults["runs"]
    assert recorded[-1]["network"] == defaults["network"]
    assert recorded[-1]["dpvo_config"] == defaults["config"]
    assert recorded[-1]["dpvo_repo"] == defaults["repo"]
    assert recorded[-1]["save_points"] is True
    assert recorded[-1]["allow_rotated"] is False
    assert "Wrote " in capsys.readouterr().out

    # Explicit overrides check.
    rc = cli.main([
        "track",
        str(tmp_path / "work"),
        "--calib", str(tmp_path / "c.txt"),
        "--runs", "2",
        "--network", str(tmp_path / "custom.pth"),
        "--dpvo-config", str(tmp_path / "fast.yaml"),
        "--dpvo-repo", str(tmp_path / "dpvo"),
        "--scale", "0.5",
        "--seed", "42",
        "--buffer-size", "512",
        "--no-points",
        "--allow-rotated",
    ])
    assert rc == 0
    call = recorded[-1]
    assert call["runs"] == 2
    assert call["network"] == tmp_path / "custom.pth"
    assert call["dpvo_config"] == tmp_path / "fast.yaml"
    assert call["dpvo_repo"] == tmp_path / "dpvo"
    assert call["resize"] == 0.5
    assert call["base_seed"] == 42
    assert call["buffer_size"] == 512
    assert call["save_points"] is False
    assert call["allow_rotated"] is True
