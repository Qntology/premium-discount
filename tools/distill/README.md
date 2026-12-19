# Shared Self-Distillation Tools (`tools/distill/`)

Offline Python trainers and shard I/O matching `premium-discount-distill`:
- `shard_io.py`: Little-Endian 32-byte aligned readers/writers (`GDG2`, `GDR1`, `GDT1`, `KPM2`) + Unit-RMS Q8_0 decoder.
- `distill_gemma_dense.py`: Stage-1/2 trainer for `gemma_dense_patch_head`.
- `distill_pd_eval_nav.py`: Trainer for `pd_eval_nav_head`.
- `distill_reflex_gmo.py`: Trainer for `reflex_gmo_head` + `KPM2` bilinear Koopman operator (`scope_id` isolated).
- `train_mcdh_mcth.py`: MCDH-X(5,916,672) / MCTH-X(2,777,088) exact-manifest trainer and safetensors/Q8_0 exporter. `--synthetic-smoke` emits `meta_parity.json` for `verify_meta_heads`.
- `meta_shard_io.py`: MCD1/MCT1 cleanroom shard reader/writer (Rust `meta_shards`와 동일 레이아웃).
- `q8_cache.py`: Q8M1 Q8_0 cache writer (Rust `q8_cache`와 동일 레이아웃).
- `meta_heads_v1.json`: MCDH-X/MCTH-X 단일 아키텍처·손실·NegKind·수치 계약 manifest.
- `meta_recursive_synth.py`: 숫자 슬롯 JSONL에서 Slot-V/Slot-X 공생 드롭아웃과 V-STaR 네거티브 가지를 만들어 MCD1/MCT1 재귀 샤드를 생성.
- `distill_team_mcth.py`: Team-Distill v3 CN3-05/06 학습·검증기. Conscience 구면 WTA, TC-SIGReg, PTD Legendre, debiased Soft-DTW, CT-Merging + 34.00 KiB Q8_0 어댑터, ESS 순서형 IPO 및 Rust/Python F32 패리티를 자체 검증.

All trainers enforce `--seed 20260501` by default and reject holdout seed `20261126` unless `--release-seal` is explicitly passed.

```powershell
python tools/distill/train_mcdh_mcth.py --out-dir <dir> --synthetic-smoke
cargo run -p premium-discount-distill --features candle --example verify_meta_heads -- --dir <dir>
```
