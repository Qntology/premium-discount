"""Shared trainer for `pd_eval_nav_head` (canonical full vs LocalPerforated polarity/condition calibration)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_DEV_SEED = 20260501
HOLDOUT_SEED = 20261126


def main() -> int:
    ap = argparse.ArgumentParser(description="Train pd_eval_nav_head from CanonicalFull & counterfactual quadruples")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("pd_eval_nav_head.safetensors"))
    args = ap.parse_args()

    if args.seed == HOLDOUT_SEED and not args.release_seal:
        print(f"Rule 7 guard: holdout seed {HOLDOUT_SEED} requires --release-seal", file=sys.stderr)
        return 2
    print(f"[pd_eval_nav_head] manifest={args.manifest}, seed={args.seed}, out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
