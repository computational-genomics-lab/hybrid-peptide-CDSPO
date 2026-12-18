# cdspo/data — data loading, cleaning and splitting

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `loader.py` (416 lines) | reads the corpus files named in `../config.yaml`, applies the length and canonical-residue filters, and makes the stratified train/val/test split. Also `load_generator_positives()` and `load_negative_sequences()` |

Reads `../../data/batch_b/*.csv` by way of `../config.yaml`.

## What a newcomer must not assume

- **This is a Python package, not the project's data.** The corpora are at `../../data/`. The old
  tree had `data/` (this package), `output/` and `outputs/` all in play at once; two of those three
  were different things.
- **The length filters differ by class**: `amp_min_len`/`amp_max_len` are 5–50, CPP 5–30. A single
  `min_len`/`max_len` pair, as upstream's placeholder config still carries, is read by nothing.
- `canonical_only: true` silently drops any sequence with a non-standard residue; the count it
  removes is in the run log, not in a return value.
