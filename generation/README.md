# cdspo/generation — score-guided generation

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `pipeline.py` (319 lines) | `generate_and_optimise()` — samples from the CVAE, then mutates and reselects over several rounds, steering on raw classifier scores and rescoring the final deduplicated pool on the calibrated scale |

## What a newcomer must not assume

- **It needs four predictors, not two**: `predict_amp_raw`, `predict_cpp_raw`, `predict_amp_cal`,
  `predict_cpp_cal`. Raw scores steer the search; calibrated scores are what the filter thresholds
  in `../config.yaml` are written against.
- **Everything it returns is already on the calibrated scale.** Rescoring the output again would
  double-apply calibration.
- Candidate counts shrink at each round; every completed run in `../../runs/` ends at exactly 80,
  and why that number is always 80 is not recorded anywhere in the tree.
