# cdspo/filters — biological hard filters

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `biological.py` (197 lines) | `FilterConfig`, `apply_biological_filters()` and `relax_and_refilter()` — the configurable hard filters applied after generation |

## What a newcomer must not assume

- **The score thresholds it applies (`min_amp_score`, `min_cpp_score` in `../config.yaml`) are on
  the calibrated scale**, so 0.50 means a calibrated probability of 0.50.
- **`relax_and_refilter()` exists because the strict pass can empty the pool.** If a run's candidate
  count looks healthy, that does not mean the strict filter alone produced it — check the run log.
- These are hard filters, not scores: a sequence that fails is dropped, not penalised.
