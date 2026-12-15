# Metric scaling (Step 5)

Step 5 converts DPVO's arbitrary-scale trajectory into metres using one tape-measured distance between two known floor marks along the walk.

## Usage

From the repository root in the DPVO WSL environment (after `ingest` and `track`):

```bash
# Scale all runs in outputs/corridor/runs/ using frames 120 and 840 (10.0 m apart)
inspect-vo scale outputs/corridor --frames 120 840 --distance-m 10.0

# Scale only run_00
inspect-vo scale outputs/corridor --frames 120 840 --distance-m 10.0 --run 0
```

`--frames A B` are **original decoded video frame indices** matching `frame_index` in `frames.csv`. When `ingest` used `--stride > 1`, `scale` maps `A` and `B` to their corresponding rows in `frames.csv` and reports the nearest sampled frames if a requested index was skipped.

## How scaling works

1. Read `frames.csv` and verify `runs/run_XX/trajectory.tum` timestamps align with `frames.csv`.
2. Compute `estimated = ||p[row_b] - p[row_a]||` on the unscaled 3D positions.
3. Multiply every 3D translation `(tx, ty, tz)` by `scale_factor = distance_m / estimated`.
4. Orientation quaternions `(qx, qy, qz, qw)` and `source_timestamp_s` remain unchanged.

## Outputs

For each scaled run under `<workdir>/runs/run_XX/`:
- `trajectory_metric.tum`: metric-scaled TUM trajectory (`timestamp tx ty tz qx qy qz qw`); raw `trajectory.tum` is left untouched.
- `scale.json`: scaling record (`frame_a`, `frame_b`, `row_a`, `row_b`, `timestamp_a_s`, `timestamp_b_s`, `distance_m`, `estimated_distance_unscaled`, `scale_factor`, `units`, `trajectory_file`).
