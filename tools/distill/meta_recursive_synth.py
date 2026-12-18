"""Semi-synthetic recursive shard expansion (V-STaR-style positive/negative branches).

Input JSONL records (exported by the Tier 2 runtime) contain only numeric slots and
scope metadata, never raw text/pixels:
  {"slot_v": [...], "slot_s": [...], "slot_x": [...], "slot_t": [...],
   "presence": [true,true,true,true], "topo_stage": 0, "domain": 0,
   "target": [...768...], "steps": [{"z": [...256], "kinematic_epoch": [...128]}],
   "route_op": 0, "h_prev": [...256], "decay": [...64],
   "target_course": [...256], "target_jepa": [...256], "target_aux": [...32]}
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

from meta_shard_io import write_mcdh, write_mcth
from vha_flashmask import verify_seed_allowed

NEG_PATCH_OBSOLETE = 8
NEG_PLUGIN_THEME = 9
NEG_ABUSE_CLUSTER = 10
NEG_BLIND_DESYNC = 11


def _mcdh(rec: Dict, neg_kind: int = 0) -> Dict:
    return {
        "presence": rec.get("presence", [True, True, True, True]),
        "topo_stage": rec.get("topo_stage", 7),
        "domain": rec.get("domain", 0),
        "env_tier": rec.get("env_tier", 0),
        "privacy_locked": rec.get("privacy_locked", False),
        "dag_epoch": rec.get("dag_epoch", 0),
        "puzzle_substate": rec.get("puzzle_substate", 0),
        "ruleset": rec.get("ruleset", 0),
        "neg_kind": neg_kind,
        "slot_v": rec["slot_v"],
        "slot_s": rec["slot_s"],
        "slot_x": rec["slot_x"],
        "slot_t": rec["slot_t"],
        "target": rec["target"],
    }


def _mcth(rec: Dict) -> Dict:
    return {
        "steps": rec.get("steps", [{"z": [0.0] * 256, "kinematic_epoch": [0.0] * 128}]),
        "has_bridge": "h_prev" in rec,
        "topo_stage": rec.get("topo_stage", 7),
        "route_op": rec.get("route_op", 0),
        "domain": rec.get("domain", 0),
        "h_prev": rec.get("h_prev", [0.0] * 256),
        "decay": rec.get("decay", [0.0] * 64),
        "target_course": rec.get("target_course", [0.0] * 256),
        "target_jepa": rec.get("target_jepa", [0.0] * 256),
        "target_aux": rec.get("target_aux", [0.0] * 32),
    }


def expand_records(records: List[Dict], seed: int = 20260501) -> tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    mcdh: List[Dict] = []
    mcth: List[Dict] = []
    for rec in records:
        if rec.get("privacy_locked", False):
            continue
        mcdh.append(_mcdh(rec))
        # Symbiotic Slot-V dropout (non-visual twin).
        blind = dict(rec)
        blind["presence"] = [False, True, True, True]
        mcdh.append(_mcdh(blind))
        # Symbiotic Slot-X dropout (--no-ocr bridge twin).
        no_ocr = dict(rec)
        no_ocr["presence"] = [True, True, False, True]
        mcdh.append(_mcdh(no_ocr))
        # V-STaR negative branches: deterministic high-signal traps first, then a seeded
        # sample of the recursive mining kinds.
        if float(rec.get("post_friction_z", 0.0)) >= 1.5:
            mcdh.append(_mcdh(rec, neg_kind=2))  # FrictionTrap
        if float(rec.get("drift_z", 0.0)) >= 1.5:
            mcdh.append(_mcdh(rec, neg_kind=NEG_PATCH_OBSOLETE))
        for kind in (NEG_PATCH_OBSOLETE, NEG_PLUGIN_THEME, NEG_ABUSE_CLUSTER, NEG_BLIND_DESYNC):
            if rng.random() < 0.25:
                mcdh.append(_mcdh(rec, neg_kind=kind))
        mcth.append(_mcth(rec))
    return mcdh, mcth


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260501)
    ap.add_argument("--release-seal", action="store_true")
    args = ap.parse_args()
    verify_seed_allowed(args.seed, args.release_seal)
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    mcdh, mcth = expand_records(records, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_mcdh(args.out_dir / "recursive.mcdh", mcdh)
    write_mcth(args.out_dir / "recursive.mcth", mcth)
    print(json.dumps({"mcdh": len(mcdh), "mcth": len(mcth), "out_dir": str(args.out_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())