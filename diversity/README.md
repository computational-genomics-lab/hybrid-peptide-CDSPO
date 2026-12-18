# cdspo/diversity — diversity control

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `cluster.py` (177 lines) | `cluster_and_select()` — clusters candidates on edit distance plus physicochemical similarity, takes the top few per cluster, then sorts by combined score and assigns `rank` |

## What a newcomer must not assume

- **It assigns the `rank` column** in `candidates.csv`; nothing downstream re-ranks.
- **It does not rescore.** The scores on its output are the calibrated ones computed in
  `../generation/pipeline.py`.
- Clustering is what keeps a run from returning 80 near-identical sequences; `top_per_cluster` in
  `../config.yaml` controls it.
