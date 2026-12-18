# cdspo/diag — a calibration diagnostic

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `check_calibration_spread.py` (28 lines) | `diagnose()` — reports the actual spread of calibrated probabilities a trained classifier produces on a test set, rather than its AUC |

Called by `../run_calibration_diagnostic.py`, which trains both classifiers exactly as `../main.py`
does and then skips generation.

## What a newcomer must not assume

- **AUC does not tell you whether calibration collapsed.** A classifier can rank well and still emit
  only a handful of distinct probabilities, which is what breaks score-guided generation. That is
  what this measures.
- It is a one-off check, not part of the pipeline, and it **retrains** — a real training run, minus
  the CVAE.
