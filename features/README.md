# cdspo/features — feature construction

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `physicochemical.py` (289 lines) | pKa-based Henderson–Hasselbalch net charge **at pH 7.4**, DIWV instability index, hydrophobic moment, Boman index, Wimley–White hydrophobicity |
| `transformers.py` (209 lines) | sklearn-compatible transformers, written to be leak-free across the split |
| `esm_embeddings.py` (157 lines) | optional ESM-2 embeddings |
| `feature_factory.py` (71 lines) | picks the transformer set from the config |

## What a newcomer must not assume

- **Net charge is pH-dependent and computed at 7.4** (`net_charge(seq, pH=7.4)`). A charge quoted
  without a pH is not comparable with these numbers.
- **ESM embeddings are optional and off unless the config asks for them**; the published runs used
  the physicochemical features.
- The transformers are fitted on the training split only — do not refit them on all data "to be
  thorough", which would reintroduce the leak they were written to avoid.
