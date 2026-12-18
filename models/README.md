# cdspo/models — the classifiers and the generator

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `classifier.py` (408 lines) | the GBM + MLP + RF ensemble, and the calibration path |
| `cvae_torch.py` (460 lines) | the PyTorch CVAE — the preferred backend, and what produced the checkpoints in `../../runs/20260818_143614/checkpoints/` |
| `cvae_numpy.py` (366 lines) | a NumPy CVAE fallback |

## What a newcomer must not assume

- **Calibration is fitted on a held-out split, not by cross-validation on the training data.**
  `CalibratedClassifierCV(cv='prefit')` — with `FrozenEstimator` on sklearn ≥ 1.6 — replaced an
  earlier `cv=3` on training data. Reverting that would leak.
- **Calibrated probabilities can collapse to a coarse step function** on a small validation split.
  That is why generation steers on *raw* scores and only the final pool is rescored calibrated; see
  `val_calibrated_unique_scores` in any run's `amp_metrics.json`.
- **Classifiers are never persisted.** Only the CVAE is checkpointed, so a `.pt` file in this
  project is a generator.
