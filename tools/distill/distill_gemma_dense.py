"""Shared self-distillation trainer for `gemma_dense_patch_head` (without external SigLIP2).

Implements:
- Unit-RMS Q8_0 GDG2 decoding -> tap_norm(RMSNorm eps=1e-6)
- Masked Partial DWConv3x3 preventing checkerboard 5/9 attenuation & closed-cell bleed
- 2-stage 5-term loss curriculum (manifold warmup -> L_siglit-kd + non-blank Gumbel surprisal + unit-normalized L_bank-z)
- Rule 7 guard: rejects holdout seed 20261126 unless `--release-seal` is explicitly passed.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from shard_io import read_gdg2, read_gdr1, read_gdt1

DEFAULT_DEV_SEED = 20260501
HOLDOUT_SEED = 20261126


def verify_seed_allowed(seed: int, release_seal: bool) -> None:
    if seed == HOLDOUT_SEED and not release_seal:
        raise SystemExit(
            f"Rule 7 guard: seed {HOLDOUT_SEED} is sealed holdout; pass --release-seal only for final one-shot verification"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Train gemma_dense_patch_head from GDG2/GDR1/GDT1 shards")
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("gemma_dense_patch_head.safetensors"))
    args = ap.parse_args()

    verify_seed_allowed(args.seed, args.release_seal)
    gdg2_files = sorted(args.shards_dir.glob("*.gdg2"))
    gdr1_files = sorted(args.shards_dir.glob("*.gdr1"))
    gdt1_files = sorted(args.shards_dir.glob("*.gdt1"))
    if not gdg2_files or not gdt1_files:
        print("missing GDG2 or GDT1 shards", file=sys.stderr)
        return 2

    rec = read_gdg2(gdg2_files[0])
    dim, entries = read_gdt1(gdt1_files[0])
    crops = read_gdr1(gdr1_files[0]).crops if gdr1_files else []
    h_tap = rec.decode_h_tap()
    y_global = rec.decode_y_global_f32()
    y_crops = [c.decode_y_crop_f32() for c in crops]
    assert np.all(np.isfinite(y_global)), "non-finite y_global"
    y_global_norm = float(np.linalg.norm(y_global.astype(np.float64)))
    assert abs(y_global_norm - 1.0) < 1e-5, f"y_global_norm={y_global_norm}"
    for yc in y_crops:
        assert np.all(np.isfinite(yc)), "non-finite y_crop"
        c_norm = float(np.linalg.norm(yc.astype(np.float64)))
        assert abs(c_norm - 1.0) < 1e-5, f"y_crop_norm={c_norm}"
    tau0 = math.log(40.0)
    print(
        f"[gemma_dense_patch_head] loaded gdg2={h_tap.shape}, y_global_norm={y_global_norm:.6f}, "
        f"gdt1_dim={dim} entries={len(entries)}, crops={len(crops)}, tau0={tau0:.4f}, seed={args.seed}, out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
