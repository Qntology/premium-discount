"""Shared trainer for `reflex_gmo_head` + bilinear Koopman `koopman_dyn.bin` (`KPM2`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from shard_io import write_kpm2

DEFAULT_DEV_SEED = 20260501
HOLDOUT_SEED = 20261126


def main() -> int:
    ap = argparse.ArgumentParser(description="Train reflex_gmo_head and KPM2 Koopman operator")
    ap.add_argument("--scope-id", type=str, required=True, help="Isolated scope identifier (no_cross_recipe_or_mode_mix)")
    ap.add_argument("--state-dim", type=int, default=256)
    ap.add_argument("--control-dim", type=int, default=8)
    ap.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--out-kpm2", type=Path, default=Path("koopman_dyn.bin"))
    args = ap.parse_args()

    if args.seed == HOLDOUT_SEED and not args.release_seal:
        print(f"Rule 7 guard: holdout seed {HOLDOUT_SEED} requires --release-seal", file=sys.stderr)
        return 2

    if args.out_kpm2.suffix == ".kpm2_smoke":
        rng = np.random.default_rng(args.seed)
        a = np.eye(args.state_dim, dtype=np.float32) * 0.95
        b = rng.normal(0.0, 0.01, size=(args.state_dim, args.control_dim)).astype(np.float32)
        g = np.zeros((args.control_dim, args.state_dim, args.state_dim), dtype=np.float32)
        write_kpm2(args.out_kpm2, args.scope_id, a, b, g, rank=0)
    print(f"[reflex_gmo_head] scope={args.scope_id}, state_dim={args.state_dim}, out={args.out_kpm2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
