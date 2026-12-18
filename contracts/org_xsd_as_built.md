# OrgXSD as-built specification (diagnostic baseline)

This file records the executable baseline. Research reports remain useful design
rationale, but where they disagree with this file the code and this file win.

## Head manifests

- `tools/distill/meta_heads_v1.json` is the single MCDH-X/MCTH-X manifest.
- MCDH-X: 5,916,672 parameters, input 1,536, hidden 1,024, block 1,152,
  3 blocks, output 768. It is not tensor-identical to the public
  `GemmaDensePatchHead` decomposition quoted in the research drafts.
- MCTH-X: 2,777,088 parameters, model dimension 384, QKV dimension 1,152,
  gate dimension 64, 2 layers, maximum 10 steps, one virtual bridge step.
- Parameter-count equality with a draft is not evidence of architectural
  equality. Python/Rust parity is checked against this manifest.

## Contract math baseline

- MRL shells: `[0..64)`, `[64..256)`, `[256..768)`.
- Nested block rotation: `SO(64) x SO(192) x SO(512)`, FP64 fitting and
  output-layer folding, F32 runtime weights.
- Current `soft_checkpoint_bridge_v2` implementation baseline is 20 Sinkhorn
  iterations at temperature 0.035 with one dustbin row/column.
- The canonical CN4-05 stress contract is 17x17, temperature 0.03, 80
  iterations. Changing production constants requires regenerated calibration
  tables and golden vectors, not a literal-only edit.
- Contract paths use `premium-discount-sds::det_math` for `exp`, `ln`, `powf`,
  and log-sum-exp. Model inference has a separate parity budget.

## Drift and reflex baseline

- The adaptive half-life baseline is 14 days. The separate 90-day RAG window
  is not the half-life base.
- `evaluate_patch_drift(2.4)` yields approximately 6.73 days.
- Team drift uses a frozen pre-patch baseline, deduplicated events, a bounded
  recent window, and a distinct-member quorum.
- The existing `resume::ReceiptGuard` protects post-payment receipt pages.
  `frozen_deduct_ms` is the independent cross-domain time-deduction mechanism;
  the two must not double-subtract time.

## Organization security baseline

- `premium-discount-schema::org::N2sfGrade` is canonical. `lv-sds` and
  `lv-domain` re-export the same type.
- General document declassification is not the same policy as OrgXSD export.
  OrgXSD blocks every C -> S/O export. S -> O requires approval, CDR, a
  deterministic field guard, k >= 15, and DP.
- Internal Entity Key v5 join keys and external HMAC pseudonyms are separate.
  Short display tokens are not the system of record.

## Hardware baseline

All VRAM and latency figures in the research drafts are budget estimates until
re-measured with a fixed module BOM on the target runner. Hard release gates are
functional correctness, zero swap, Windows companion peak <= 4,096 MiB, and
idle update <= 6,000 ms. Hardware-specific targets are recorded in the signed
diagnostic report before the one-shot holdout seal.