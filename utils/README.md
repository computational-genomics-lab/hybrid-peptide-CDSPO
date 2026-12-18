# cdspo/utils — logging and config loading

**Byte-identical to GitHub HEAD `6d49e5f`** (`computational-genomics-lab/hybrid-peptide-CDSPO`),
verified by md5 in `../../_inventory/VERSION_STATE.md`. Edit upstream, not here, or the two diverge.
Every one of the 13 runs in `../../runs/` used this code.

| File | What it does |
| --- | --- |
| `logging_utils.py` (96 lines) | `setup_logging()` and `load_config()` — writes the timestamped `pipeline_<…>.log` files and reads `../config.yaml`, including `--set key=value` overrides |

The logs it wrote are all in `../../runs/logs/`.

## What a newcomer must not assume

- **The log is the only record of some things**, including which checkpoint file was written when —
  that is the sole evidence tying the checkpoints to the 2026-08-18 run.
- `load_config()` resolves `--set` overrides into the config that the run then writes out as
  `config_used.yaml`, which is why that file, not `../config.yaml`, is the record of what a past run
  actually read.
