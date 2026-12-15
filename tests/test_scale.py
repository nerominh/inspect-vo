"""Step 5 unit tests for metric scaling, frame mapping, persistence, and CLI wiring."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from inspect_vo import cli
from inspect_vo.scale import apply_scale, load_frame_table, resolve_frame_row, scale_factor, scale_workdir
from inspect_vo.trajectory import read_trajectory, write_trajectory


def _make_workdir(tmp_path: Path, frame_indices: list[int], timestamps: list[float]) -> Path:
    workdir = tmp_path / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    with (workdir / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "source_timestamp_s"])
        writer.writerows((idx, f"{ts:.9f}") for idx, ts in zip(frame_indices, timestamps, strict=True))
    return workdir


def test_scale_factor_validation_errors():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="distinct"):
        scale_factor(pts, 0, 0, 5.0)
    with pytest.raises(ValueError, match="non-negative integer"):
        scale_factor(pts, -1, 1, 5.0)
    with pytest.raises(ValueError, match="non-negative integer"):
        scale_factor(pts, True, 1, 5.0)
    with pytest.raises(ValueError, match="out of range"):
        scale_factor(pts, 0, 3, 5.0)
    with pytest.raises(ValueError, match="positive finite"):
        scale_factor(pts, 0, 1, 0.0)
    with pytest.raises(ValueError, match="positive finite"):
        scale_factor(pts, 0, 1, np.nan)
    with pytest.raises(ValueError, match="positive finite"):
        scale_factor(pts, 0, 1, True)
    with pytest.raises(ValueError, match="zero"):
        scale_factor(pts, 1, 2, 5.0)
    with pytest.raises(ValueError, match="shape"):
        scale_factor(np.array([[0.0, 0.0]]), 0, 1, 5.0)
    with pytest.raises(ValueError, match="non-finite"):
        scale_factor(np.array([[0.0, 0.0, 0.0], [np.inf, 0.0, 0.0]]), 0, 1, 5.0)


def test_apply_scale_validation_and_immutability():
    pts = np.array([[1.0, -2.0, 0.5], [3.0, 4.0, -1.5]], dtype=np.float64)
    snapshot = pts.copy()

    scaled = apply_scale(pts, 2.5)
    np.testing.assert_allclose(pts, snapshot)
    np.testing.assert_allclose(scaled, snapshot * 2.5)
    assert scaled is not pts

    with pytest.raises(ValueError, match="positive finite"):
        apply_scale(pts, -1.0)
    with pytest.raises(ValueError, match="positive finite"):
        apply_scale(pts, np.inf)
    with pytest.raises(ValueError, match="positive finite"):
        apply_scale(pts, False)


def test_resolve_frame_row_stride_and_nearest_error(tmp_path):
    workdir = _make_workdir(tmp_path, [0, 2, 4, 6, 8], [0.0, 0.066, 0.133, 0.2, 0.266])
    indices, timestamps = load_frame_table(workdir)
    assert indices.tolist() == [0, 2, 4, 6, 8]
    assert len(timestamps) == 5

    assert resolve_frame_row(indices, 0) == 0
    assert resolve_frame_row(indices, 6) == 3

    with pytest.raises(ValueError, match="nearest available frames: \\[2, 4\\]"):
        resolve_frame_row(indices, 3)


def test_scale_workdir_scales_all_runs_and_preserves_quaternions_and_raw_tum(tmp_path):
    frame_indices = [0, 2, 4, 6, 8]
    timestamps = np.array([1.0, 1.07, 1.15, 1.22, 1.30])
    workdir = _make_workdir(tmp_path, frame_indices, timestamps.tolist())

    quats = np.array([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.1, 0.0, 0.994987437],
        [0.0, 0.2, 0.0, 0.979795897],
        [0.0, 0.3, 0.0, 0.953939201],
        [0.0, 0.4, 0.0, 0.916515139],
    ])
    # Run 00: unscaled distance between frame 2 (row 1) and frame 6 (row 3) is 2.0 -> factor 5.0.
    poses_0 = np.column_stack([
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]),
        quats,
    ])
    # Run 01: unscaled distance between frame 2 (row 1) and frame 6 (row 3) is 4.0 -> factor 2.5.
    poses_1 = np.column_stack([
        np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [6.0, 0.0, 0.0], [8.0, 0.0, 0.0]]),
        quats,
    ])

    raw_0 = write_trajectory(workdir / "runs" / "run_00" / "trajectory.tum", timestamps, poses_0)
    raw_1 = write_trajectory(workdir / "runs" / "run_01" / "trajectory.tum", timestamps, poses_1)
    raw_0_bytes = raw_0.read_bytes()
    raw_1_bytes = raw_1.read_bytes()

    records = scale_workdir(workdir, frame_a=2, frame_b=6, distance_m=10.0)
    assert [rec["run"] for rec in records] == ["run_00", "run_01"]
    assert records[0]["scale_factor"] == pytest.approx(5.0)
    assert records[1]["scale_factor"] == pytest.approx(2.5)

    for run_idx, expected_factor in ((0, 5.0), (1, 2.5)):
        run_dir = workdir / "runs" / f"run_{run_idx:02d}"
        ts_m, poses_m = read_trajectory(run_dir / "trajectory_metric.tum")
        np.testing.assert_allclose(ts_m, timestamps, atol=1e-9)
        np.testing.assert_allclose(poses_m[:, 3:], quats, atol=1e-9)
        assert np.linalg.norm(poses_m[3, :3] - poses_m[1, :3]) == pytest.approx(10.0)
        expected_xyz = (poses_0[:, :3] if run_idx == 0 else poses_1[:, :3]) * expected_factor
        np.testing.assert_allclose(poses_m[:, :3], expected_xyz, atol=1e-7)

        meta = json.loads((run_dir / "scale.json").read_text(encoding="utf-8"))
        assert meta["frame_a"] == 2 and meta["frame_b"] == 6
        assert meta["row_a"] == 1 and meta["row_b"] == 3
        assert meta["units"] == "metres"
        assert meta["scale_factor"] == pytest.approx(expected_factor)

    assert raw_0.read_bytes() == raw_0_bytes
    assert raw_1.read_bytes() == raw_1_bytes


def test_scale_workdir_single_run_and_alignment_error(tmp_path):
    workdir = _make_workdir(tmp_path, [0, 1, 2], [0.0, 0.1, 0.2])
    poses = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ])
    write_trajectory(workdir / "runs" / "run_00" / "trajectory.tum", np.array([0.0, 0.1, 0.2]), poses)
    write_trajectory(workdir / "runs" / "run_01" / "trajectory.tum", np.array([0.0, 0.1, 0.2]), poses * 2.0)

    records = scale_workdir(workdir, 0, 2, 6.0, run_index=1)
    assert len(records) == 1 and records[0]["run"] == "run_01"
    assert not (workdir / "runs" / "run_00" / "trajectory_metric.tum").exists()
    assert (workdir / "runs" / "run_01" / "trajectory_metric.tum").is_file()

    # Timestamp mismatch between frames.csv and trajectory.tum fails.
    write_trajectory(workdir / "runs" / "run_00" / "trajectory.tum", np.array([0.0, 0.5, 0.2]), poses)
    with pytest.raises(ValueError, match="does not align"):
        scale_workdir(workdir, 0, 2, 6.0, run_index=0)


def test_cli_scale_end_to_end(tmp_path, capsys):
    workdir = _make_workdir(tmp_path, [0, 2, 4, 6], [0.0, 0.067, 0.133, 0.200])
    poses = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ])
    write_trajectory(workdir / "runs" / "run_00" / "trajectory.tum", np.array([0.0, 0.067, 0.133, 0.200]), poses)

    rc = cli.main(["scale", str(workdir), "--frames", "2", "6", "--distance-m", "10.0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "run_00: scale=5.000000 m/unit" in out
    assert (workdir / "runs" / "run_00" / "trajectory_metric.tum").is_file()
    assert (workdir / "runs" / "run_00" / "scale.json").is_file()

    # Missing sampled frame index returns exit code 1.
    rc_bad = cli.main(["scale", str(workdir), "--frames", "1", "6", "--distance-m", "10.0"])
    assert rc_bad == 1
    assert "Scale failed:" in capsys.readouterr().err
