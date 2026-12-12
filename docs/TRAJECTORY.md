# Trajectory estimation (Step 3)

Step 3 feeds the frames registered in `frames.csv` (Step 2) and camera calibration from Step 1 to `dpvo.dpvo.DPVO`, preserving real source timestamps rather than renumbering frames or synthesizing constant-FPS times.

`inspect_vo/trajectory.py` is the **only** module in `inspect_vo` that imports `dpvo` or `torch` (lazily at runtime, so CPU-only commands and unit tests do not require CUDA).

## Usage

From the repository root in the DPVO WSL environment (`configs/default.yaml` keeps `~/DPVO` defaults; pass overrides if your checkout/weights live elsewhere):

```bash
# Using configs/default.yaml (~DPVO paths, 5 repeated trials)
inspect-vo track outputs/corridor --calib calib/phone_minh.txt

# Local workspace paths (e.g. external/DPVO and models/dpvo.pth)
inspect-vo track outputs/corridor --calib calib/phone_minh.txt \
    --network ../models/dpvo.pth \
    --dpvo-config ../external/DPVO/config/default.yaml \
    --dpvo-repo ../external/DPVO \
    --runs 5
```

Useful optional flags:
- `--runs N`: number of repeated DPVO trials (default from `configs/default.yaml`, `5`).
- `--scale FACTOR`: resize frames before running DPVO (`1.0` by default; intrinsics scale accordingly).
- `--seed SEED`: base random seed (`run_i` uses `SEED + i`).
- `--buffer-size N`: override DPVO's `BUFFER_SIZE`.
- `--no-points`: skip writing `points.ply`.
- `--allow-rotated`: allow videos whose `video.json` has a non-zero display rotation after confirming a matching calibration.

## Input checks

Before running DPVO on the GPU, `run_dpvo` checks:
1. `video.json` and `frames.csv` exist, source video SHA-256 matches `video.json`, and `source_timestamp_s` is strictly increasing.
2. Display rotation in `video.json` is `0` degrees unless `--allow-rotated` is passed.
3. If `<calib>.json` records `image_size`, it matches the video's dimensions.
4. Decoded frames are undistorted (`cv2.initUndistortRectifyMap` + `cv2.remap`), optionally resized, and cropped on the bottom/right edges to multiples of 16 for DPVO's feature pyramid.

## Outputs

Each trial `i` writes into `<workdir>/runs/run_XX/`:
- `trajectory.tum`: TUM-format poses (`timestamp tx ty tz qx qy qz qw`) with **arbitrary monocular scale** and exact `source_timestamp_s` values from `frames.csv`.
- `points.ply`: ASCII RGB sparse point cloud from `slam.pg.points_` / `colors_` (when `--no-points` is not set).
