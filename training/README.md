# cdspo/training — training orchestration and evaluation

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `train.py` (281 lines) | `train_amp_classifier` → `(predict_cal, predict_raw, train_pos)`, `train_cpp_classifier` → `(predict_cal, predict_raw)`, `train_generator(seqs, …)` |
| `evaluate.py` (232 lines) | `compare_score_distributions`, `novelty_report`, `nearest_training_distance` |

`../local_evaluate.py` is a **superseded** copy of `evaluate.py` with the old `n_sample=200`
default; the duplicate of it is in `../../_quarantine/duplicates/training/`.

## What a newcomer must not assume

- **`nearest_training_distance(n_sample=None)` means no subsampling by default.** The old default of
  200 silently compared each candidate against 200 training sequences, which inflates apparent
  novelty on a 9,205-sequence pool.
- **The generator is trained on the full pool, not the classifier's positives.** `train_generator`
  takes `seqs=`; passing the classifier's 1,005-row training split instead was a real bug, fixed in
  `../main.py`.
- These signatures are why upstream's own `main.py` could not run before 2026-12-17: it unpacked two
  values where `train_amp_classifier` returns three.
