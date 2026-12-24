# CLAUDE.md

Guidance for working in this repository.

## What it is

Part of the code of "Large-Scale UWB Anchor Calibration and One-Shot
Localization Using Gaussian Process" (ICRA 2025, arXiv 2412.16880). Only the
anchor calibration is released (Table I); `Localization/` and
`Trajectory Estimation/` are empty.

## Architecture

- `Calibration/fit3D_MCD.py`: reads 18 MCD-NTU sequences, samples ranges per
  anchor (voxels, then range bins), fits one GP (Matern 5/3 + white noise) per
  anchor to `1/log10(sqrt(d)+1)` and stores a pickle. Runs at import, no CLI.
- `Calibration/draw3D_arround_MCD.py`: evaluates each GP on an 800 x 800 x 2
  grid; the mean of the ten highest points is the anchor estimate.
- `Calibration/MCDUWB.zip`: Git LFS file (51 MB).

Both scripts use fixed folders under `/home/lbd`; file names differ
(`..._sqrtinv_1.pkl` written, `..._sqrtinv1.pkl` read).

## Docker

    docker build -t gp-uwb-calibration .
    docker run --rm -v "$PWD/out:/out" gp-uwb-calibration      # ~2.3 h, 2 CPUs
    docker run --rm gp-uwb-calibration python /work/demo/check_ranges.py
    docker run --rm -v "$PWD/out:/out" gp-uwb-calibration \
        python /work/demo/extra_checks.py /out

- `docker/run_demo.py`: runs both scripts unmodified, compares with Table I.
- `docker/fast_gp.py`: faster exact GP evaluation; `EXACT=1` disables it.
  It does not compute the standard deviation (NaN).
- `docker/validate_fast_gp.py`: comparison with plain scikit-learn.
- `docker/extra_checks.py`: search without height prior, two baselines.
- `docker/check_ranges.py`: ranges against distances to the anchors.
- `docker/fetch_measured.sh`: measured ranges of the same sequences.
