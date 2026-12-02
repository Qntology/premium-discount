# Shared Self-Distillation Tools (`tools/distill/`)

Offline Python trainers and shard I/O matching `premium-discount-distill`:
- `shard_io.py`: Little-Endian 32-byte aligned readers/writers (`GDG2`, `GDR1`, `GDT1`, `KPM2`) + Unit-RMS Q8_0 decoder.
- `distill_gemma_dense.py`: Stage-1/2 trainer for `gemma_dense_patch_head`.
- `distill_pd_eval_nav.py`: Trainer for `pd_eval_nav_head`.
- `distill_reflex_gmo.py`: Trainer for `reflex_gmo_head` + `KPM2` bilinear Koopman operator (`scope_id` isolated).

All trainers enforce `--seed 20260501` by default and reject holdout seed `20261126` unless `--release-seal` is explicitly passed.
