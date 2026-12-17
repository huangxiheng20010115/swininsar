# Swin-InSAR: Adaptive Frequency-Prior Guidance for Interferometric Phase Denoising

[Evaluation data](data/) · [Recompute the comparisons](data/reproduce.py)

From the repository root, run `python3 data/reproduce.py` (Python 3.8+, standard library only). The script computes arithmetic means of per-image RMSEs in radians and counts strict paired wins for Swin-InSAR. Each patch or region contributes equally within its test. Patches from the same elevation tile share a geographic source.

## Files

- **data/N*.csv** — 1,450 simulated Wishart test patches, split by source DEM tile. Each row identifies the patch, tile, number of looks, simulation seed and patch-mean prescribed coherence (gamma). Columns ending in **_wrapped** give circular RMSE; **_unwrapped** gives RMSE against the continuous reference after SNAPHU 2.0.5 and removal of the median phase offset across the patch.
- **[terrain.csv](data/terrain.csv)** — unwrapped RMSE for six fixed Sentinel-1 IW2 regions (chuanxi = Western Sichuan). For each output we subtract its median difference from the projected Copernicus GLO-30 terrain phase over valid pixels with estimated coherence ≥ 0.5, then score all common valid pixels. The reference excludes displacement and atmospheric delay.
- **[regularity.csv](data/regularity.csv)** — six-region means of the wrapped phase derivative variability, residue density per million valid cells, local phase concentration (7 × 7), unwrapped jump fraction above π, 95th percentile of absolute unwrapped increments and local roughness (9 × 9). These describe output regularity rather than reference error.

## Method keys

| Key | Output |
| --- | --- |
| raw | Observed phase |
| boxcar | 5 × 5 boxcar |
| goldstein | Goldstein-type filter, exponent 0.5 |
| nlinsar | NL-InSAR |
| dncnn | DnCNN, residual MSE |
| monet | InSAR-MONet, retrained with three loss terms and a modified gradient implementation |
| no_prior | Swin-InSAR without spectral guidance |
| fixed025 | Swin-InSAR with fixed injection at 0.25 |
| swin | Swin-InSAR with spatially adaptive gating |

The neural models use epoch 100. This release contains derived numerical evaluation data and a script for reproducing summary statistics. It does not include source imagery, training samples or model weights. The earlier training code in this repository is separate from this evaluation release.
