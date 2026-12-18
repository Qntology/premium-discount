"""Versioned MCDH/MCTH cleanroom shard I/O (little-endian, no raw text/pixels).

MCD1 record:
  u8 presence_mask, u8 topo, u8 domain, u8 env_tier, u8 privacy,
  u32 dag_epoch, u32 puzzle_substate, u16 ruleset, u8 neg_kind,
  f32 slot_v[768], slot_s[384], slot_x[256], slot_t[128], target[768]

MCT1 record (fixed 10-step capacity):
  u8 step_count, u8 has_bridge, u8 topo, u8 route_op, u8 domain,
  step[z256, kinematic128] * 10,
  bridge[h_prev256, decay64],
  target_course[256], target_jepa[256], target_aux[32]
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List

import numpy as np

VERSION = 1
MCDH_MAGIC = b"MCD1"
MCTH_MAGIC = b"MCT1"
SLOT_DIMS = [768, 384, 256, 128]
MCDH_FLOATS = sum(SLOT_DIMS) + 768
MCTH_FLOATS = 10 * 384 + 256 + 64 + 256 + 256 + 32


def write_mcdh(path: Path, records: List[Dict]) -> None:
    with path.open("wb") as f:
        f.write(MCDH_MAGIC)
        f.write(struct.pack("<II", VERSION, len(records)))
        for r in records:
            mask = sum((1 << i) for i, v in enumerate(r["presence"]) if v)
            f.write(
                struct.pack(
                    "<BBBBBI I H B",
                    mask,
                    int(r.get("topo_stage", 7)),
                    int(r.get("domain", 0)),
                    int(r.get("env_tier", 0)),
                    int(bool(r.get("privacy_locked", False))),
                    int(r.get("dag_epoch", 0)),
                    int(r.get("puzzle_substate", 0)),
                    int(r.get("ruleset", 0)),
                    int(r.get("neg_kind", 0)),
                )
            )
            for key, dim in zip(["slot_v", "slot_s", "slot_x", "slot_t"], SLOT_DIMS):
                arr = np.asarray(r[key], dtype="<f4")
                if arr.shape != (dim,):
                    raise ValueError(f"{key} shape {arr.shape} != ({dim},)")
                f.write(arr.tobytes())
            target = np.asarray(r["target"], dtype="<f4")
            if target.shape != (768,):
                raise ValueError("target must be 768d")
            f.write(target.tobytes())


def read_mcdh(path: Path) -> List[Dict]:
    out: List[Dict] = []
    with path.open("rb") as f:
        if f.read(4) != MCDH_MAGIC:
            raise ValueError("bad MCDH magic")
        ver, count = struct.unpack("<II", f.read(8))
        if ver != VERSION:
            raise ValueError(f"unsupported MCDH version {ver}")
        for _ in range(count):
            mask, topo, domain, env, privacy, epoch, puzzle, ruleset, neg = struct.unpack("<BBBBBI I H B", f.read(16))
            rec = {
                "presence": [bool(mask & (1 << i)) for i in range(4)],
                "topo_stage": topo,
                "domain": domain,
                "env_tier": env,
                "privacy_locked": bool(privacy),
                "dag_epoch": epoch,
                "puzzle_substate": puzzle,
                "ruleset": ruleset,
                "neg_kind": neg,
            }
            for key, dim in zip(["slot_v", "slot_s", "slot_x", "slot_t"], SLOT_DIMS):
                rec[key] = np.frombuffer(f.read(dim * 4), dtype="<f4").copy()
            rec["target"] = np.frombuffer(f.read(768 * 4), dtype="<f4").copy()
            out.append(rec)
    return out


def write_mcth(path: Path, records: List[Dict]) -> None:
    with path.open("wb") as f:
        f.write(MCTH_MAGIC)
        f.write(struct.pack("<II", VERSION, len(records)))
        for r in records:
            steps = r["steps"]
            if not 1 <= len(steps) <= 10:
                raise ValueError("MCTH steps must be 1..10")
            f.write(
                struct.pack(
                    "<BBBBB",
                    len(steps),
                    int(bool(r.get("has_bridge", False))),
                    int(r.get("topo_stage", 7)),
                    int(r.get("route_op", 0)),
                    int(r.get("domain", 0)),
                )
            )
            for t in range(10):
                if t < len(steps):
                    z = np.asarray(steps[t]["z"], dtype="<f4")
                    kin = np.asarray(steps[t]["kinematic_epoch"], dtype="<f4")
                else:
                    z = np.zeros(256, dtype="<f4")
                    kin = np.zeros(128, dtype="<f4")
                if z.shape != (256,) or kin.shape != (128,):
                    raise ValueError("bad MCTH step shape")
                f.write(z.tobytes())
                f.write(kin.tobytes())
            for key, dim in [("h_prev", 256), ("decay", 64), ("target_course", 256), ("target_jepa", 256), ("target_aux", 32)]:
                arr = np.asarray(r.get(key, np.zeros(dim)), dtype="<f4")
                if arr.shape != (dim,):
                    raise ValueError(f"{key} must be {dim}d")
                f.write(arr.tobytes())


def read_mcth(path: Path) -> List[Dict]:
    out: List[Dict] = []
    with path.open("rb") as f:
        if f.read(4) != MCTH_MAGIC:
            raise ValueError("bad MCTH magic")
        ver, count = struct.unpack("<II", f.read(8))
        if ver != VERSION:
            raise ValueError(f"unsupported MCTH version {ver}")
        for _ in range(count):
            n_steps, has_bridge, topo, route, domain = struct.unpack("<BBBBB", f.read(5))
            steps = []
            for _ in range(10):
                z = np.frombuffer(f.read(256 * 4), dtype="<f4").copy()
                kin = np.frombuffer(f.read(128 * 4), dtype="<f4").copy()
                steps.append({"z": z, "kinematic_epoch": kin})
            rec = {
                "step_count": n_steps,
                "has_bridge": bool(has_bridge),
                "topo_stage": topo,
                "route_op": route,
                "domain": domain,
                "steps": steps[:n_steps],
            }
            for key, dim in [("h_prev", 256), ("decay", 64), ("target_course", 256), ("target_jepa", 256), ("target_aux", 32)]:
                rec[key] = np.frombuffer(f.read(dim * 4), dtype="<f4").copy()
            out.append(rec)
    return out


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        mcdh = [{
            "presence": [True, True, False, True],
            "topo_stage": 2,
            "domain": 0,
            "slot_v": np.ones(768),
            "slot_s": np.ones(384),
            "slot_x": np.ones(256),
            "slot_t": np.ones(128),
            "target": np.ones(768),
        }]
        mcth = [{
            "steps": [{"z": np.ones(256), "kinematic_epoch": np.ones(128)}],
            "has_bridge": True,
            "topo_stage": 7,
            "route_op": 0,
            "domain": 0,
            "h_prev": np.ones(256),
            "decay": np.ones(64),
            "target_course": np.ones(256),
            "target_jepa": np.ones(256),
            "target_aux": np.ones(32),
        }]
        write_mcdh(td / "x.mcdh", mcdh)
        write_mcth(td / "x.mcth", mcth)
        assert read_mcdh(td / "x.mcdh")[0]["presence"] == [True, True, False, True]
        assert len(read_mcth(td / "x.mcth")[0]["steps"]) == 1
        print("meta shard roundtrip OK")