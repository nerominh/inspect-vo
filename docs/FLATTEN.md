# Top-down map flattening (Step 6)

Step 6 fits a plane to the single-floor 3D camera trajectory via SVD (least-variance axis taken as vertical), projects positions onto that plane, and writes `map.json` and `map.png`.

## Usage

From the repository root in the DPVO WSL environment (after `ingest`, `track`, and ideally `scale`):

```bash
# Flatten all runs in outputs/corridor/runs/ and promote the median-length run to outputs/corridor/
inspect-vo flatten outputs/corridor

# Flatten only run_00
inspect-vo flatten outputs/corridor --run 0
```

## Behavior & assumptions

- **Single-floor walks only:** the smallest singular vector of the centered 3D camera positions is treated as vertical. Multi-floor walks or steep ramps violate this assumption.
- **Metric preference with unscaled fallback:** each `run_XX` uses `trajectory_metric.tum` (`units: "metres"`) if present; otherwise it falls back to `trajectory.tum` (`units: "arbitrary"`) and prints a warning.
- **Collinear straight corridors:** `floor_plane()` rejects strictly collinear point sets (no unique plane normal), while `project_to_2d()` and `flatten_run()` still project straight paths accurately with `collinear: true` in `plane` metadata.
- **Origin & orientation:** the start pose maps to `(0, 0)`, and the primary horizontal axis aligns with the overall displacement direction (`pts[-1] - pts[0]`) when non-zero.
- **Multi-run selection:** when multiple runs exist, the run whose 2D `path_length` is closest to the median across runs is promoted to `<workdir>/map.json` and `<workdir>/map.png`.

## Outputs

Per run (`<workdir>/runs/run_XX/`) and promoted to `<workdir>/`:
- `map.json`: versioned map containing `units`, `source_trajectory`, `plane` (`centroid`, `normal`, `residual_rms`, `collinear`), `summary`, `segments`, and per-frame records (`frame_index`, `x`, `y`, `segment`, `source_timestamp_s`).
- `map.png`: headless Matplotlib top-down plot with equal aspect ratio, start/end markers, and distinct colors per segment.
