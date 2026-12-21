"""Step 6 unit tests for floor-plane fitting, 2D projection, map outputs, and CLI wiring."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from inspect_vo import cli
from inspect_vo.flatten import flatten_workdir, floor_plane, project_to_2d, write_map
from inspect_vo.trajectory import write_trajectory


def _make_workdir(tmp_path: Path, frame_indices: list[int], timestamps: list[float]) -> Path:
    workdir = tmp_path / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    with (workdir / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "source_timestamp_s"])
        writer.writerows((idx, f"{ts:.9f}") for idx, ts in zip(frame_indices, timestamps, strict=True))
    return workdir


def _tilted_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.array([0.8, 0.5, -0.3])
    u /= np.linalg.norm(u)
    raw_v = np.array([-0.2, 0.7, 0.6])
    v = raw_v - np.dot(raw_v, u) * u
    v /= np.linalg.norm(v)
    n = np.cross(u, v)
    return u, v, n


def test_floor_plane_and_project_validation_errors():
    with pytest.raises(ValueError, match="shape"):
        floor_plane(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="shape"):
        floor_plane(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="non-finite"):
        floor_plane(np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 1.0, 0.0]]))
    with pytest.raises(ValueError, match="zero spatial extent"):
        floor_plane(np.ones((5, 3)))
    with pytest.raises(ValueError, match="zero spatial extent"):
        project_to_2d(np.ones((5, 3)))

    # Strictly collinear line: floor_plane rejects, but project_to_2d preserves 1D distances.
    line = np.column_stack([np.linspace(0.0, 10.0, 5), np.zeros(5), np.linspace(0.0, 5.0, 5)])
    with pytest.raises(ValueError, match="collinear"):
        floor_plane(line)
    xy = project_to_2d(line)
    assert xy.shape == (5, 2)
    np.testing.assert_allclose(xy[0], [0.0, 0.0], atol=1e-12)
    expected_len = float(np.linalg.norm(line[-1] - line[0]))
    assert np.linalg.norm(xy[-1] - xy[0]) == pytest.approx(expected_len, abs=1e-9)
    np.testing.assert_allclose(xy[:, 1], 0.0, atol=1e-9)


def test_project_to_2d_exact_distances_on_tilted_corridor_and_loop():
    u, v, _ = _tilted_basis()
    offset = np.array([2.0, -3.0, 4.0])

    # L-shaped corridor (exact noiseless 3D plane).
    l_uv = np.array([
        [0.0, 0.0],
        [4.0, 0.0],
        [8.0, 0.0],
        [8.0, 3.0],
        [8.0, 6.0],
    ])
    l_3d = offset + l_uv @ np.vstack([u, v])
    l_xy = project_to_2d(l_3d)
    d_true = np.linalg.norm(l_uv[:, None, :] - l_uv[None, :, :], axis=-1)
    d_proj = np.linalg.norm(l_xy[:, None, :] - l_xy[None, :, :], axis=-1)
    np.testing.assert_allclose(d_proj, d_true, atol=1e-9)

    # Closed rectangular loop returns cleanly to (0, 0).
    loop_uv = np.array([
        [0.0, 0.0],
        [5.0, 0.0],
        [5.0, 4.0],
        [0.0, 4.0],
        [0.0, 0.0],
    ])
    loop_3d = offset + loop_uv @ np.vstack([u, v])
    loop_xy = project_to_2d(loop_3d)
    np.testing.assert_allclose(loop_xy[0], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(loop_xy[-1], [0.0, 0.0], atol=1e-9)


def test_write_map_writes_valid_json_and_png_with_segments(tmp_path):
    frame_indices = np.array([0, 2, 4, 6, 8])
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.5], [10.0, 0.5], [11.0, 0.5]])

    # 3-argument stub signature works.
    simple_dir = tmp_path / "simple"
    json_path, png_path = write_map(simple_dir, frame_indices, xy)
    assert json_path.is_file() and png_path.is_file()
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    simple_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert simple_data["summary"]["num_frames"] == 5
    assert simple_data["summary"]["num_segments"] == 1
    assert [f["segment"] for f in simple_data["frames"]] == [0, 0, 0, 0, 0]

    # Multi-segment call excludes jump gap from path_length.
    seg_dir = tmp_path / "segmented"
    json_seg, png_seg = write_map(
        seg_dir,
        frame_indices,
        xy,
        timestamps=np.array([0.0, 0.1, 0.2, 0.3, 0.4]),
        segments=[(0, 3), (3, 5)],
        units="metres",
    )
    assert png_seg.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    seg_data = json.loads(json_seg.read_text(encoding="utf-8"))
    assert seg_data["summary"]["num_segments"] == 2
    assert [f["segment"] for f in seg_data["frames"]] == [0, 0, 0, 1, 1]
    expected_seg_len = (1.0 + float(np.hypot(1.0, 0.5))) + 1.0
    assert seg_data["summary"]["path_length"] == pytest.approx(expected_seg_len)
    assert seg_data["frames"][0]["source_timestamp_s"] == 0.0

    # Invalid segment partition fails.
    with pytest.raises(ValueError, match="partition"):
        write_map(tmp_path / "bad_seg", frame_indices, xy, segments=[(0, 2), (3, 5)])


def test_flatten_workdir_prefers_metric_selects_median_run_and_handles_unscaled(tmp_path):
    frame_indices = [0, 2, 4, 6]
    timestamps = np.array([1.0, 1.1, 1.2, 1.3])
    workdir = _make_workdir(tmp_path, frame_indices, timestamps.tolist())

    def make_poses(total_x: float) -> np.ndarray:
        xs = np.linspace(0.0, total_x, 4)
        ys = np.array([0.0, 0.5, 0.5, 0.0])
        zs = np.zeros(4)
        quats = np.tile([0.0, 0.0, 0.0, 1.0], (4, 1))
        return np.column_stack([xs, ys, zs, quats])

    # Write both raw and metric trajectories; flatten must prefer metric.
    for run_idx, length in ((0, 10.0), (1, 25.0), (2, 12.0)):
        rdir = workdir / "runs" / f"run_{run_idx:02d}"
        write_trajectory(rdir / "trajectory.tum", timestamps, make_poses(1.0))
        write_trajectory(rdir / "trajectory_metric.tum", timestamps, make_poses(length))

    result = flatten_workdir(workdir)
    assert result["selected_run"] == "run_02"
    top_map = json.loads((workdir / "map.json").read_text(encoding="utf-8"))
    assert top_map["run"] == "run_02"
    assert top_map["source_trajectory"] == "trajectory_metric.tum"
    assert top_map["units"] == "metres"
    assert (workdir / "map.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # Single-run unscaled fallback emits a warning and uses arbitrary units.
    unscaled_dir = _make_workdir(tmp_path / "unscaled", frame_indices, timestamps.tolist())
    write_trajectory(unscaled_dir / "runs" / "run_00" / "trajectory.tum", timestamps, make_poses(3.0))
    res_u = flatten_workdir(unscaled_dir, run_index=0)
    assert res_u["selected_run"] == "run_00"
    assert res_u["runs"][0]["units"] == "arbitrary"
    assert res_u["runs"][0]["warnings"]

    # Timestamp mismatch fails clearly.
    bad_dir = _make_workdir(tmp_path / "bad", frame_indices, timestamps.tolist())
    write_trajectory(bad_dir / "runs" / "run_00" / "trajectory.tum", np.array([1.0, 9.9, 1.2, 1.3]), make_poses(3.0))
    with pytest.raises(ValueError, match="does not align"):
        flatten_workdir(bad_dir)


def test_cli_flatten_end_to_end(tmp_path, capsys):
    frame_indices = [0, 1, 2, 3]
    timestamps = np.array([0.0, 0.1, 0.2, 0.3])
    workdir = _make_workdir(tmp_path, frame_indices, timestamps.tolist())
    poses = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [6.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [9.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ])
    write_trajectory(workdir / "runs" / "run_00" / "trajectory_metric.tum", timestamps, poses)

    rc = cli.main(["flatten", str(workdir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Selected run_00" in out
    assert (workdir / "map.json").is_file()
    assert (workdir / "map.png").is_file()

    rc_bad = cli.main(["flatten", str(tmp_path / "missing")])
    assert rc_bad == 1
    assert "Flatten failed:" in capsys.readouterr().err
