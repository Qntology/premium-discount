"""Train/export MCDH-X and MCTH-X with the exact Rust manifest.

Modes:
- `--synthetic-smoke`: tiny deterministic batch/steps for CI and parity checks.
- default: expects `--shards-dir` with future versioned meta shards; currently builds a
  deterministic cleanroom batch so the training/export path remains runnable.

The sealed holdout seed is rejected unless `--release-seal` is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from meta_shard_io import read_mcdh, read_mcth, write_mcdh, write_mcth
from q8_cache import export_state_dict_q8
from vha_flashmask import assert_no_fp16_tensors, verify_seed_allowed

MCDH_PARAM_COUNT = 5_916_672
MCTH_PARAM_COUNT = 2_777_088
SLOT_DIMS = [768, 384, 256, 128]
SLOT_NAMES = ["v", "s", "x", "t"]


def unit_prefix(x: torch.Tensor, dim: int) -> torch.Tensor:
    return F.normalize(x[..., :dim].double(), p=2, dim=-1).float()


def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w


def fixed_fanout(x: torch.Tensor, out_dim: int) -> torch.Tensor:
    idx = torch.arange(out_dim, device=x.device) % x.shape[-1]
    return x[..., idx]


class McdhTorch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(1536, 1024)
        self.blocks = nn.ModuleList([nn.Linear(1024, 1152) for _ in range(3)])
        self.output = nn.Linear(1024, 768)
        for name, dim in zip(SLOT_NAMES, SLOT_DIMS):
            setattr(self, f"slot_norm_{name}", nn.Parameter(torch.ones(dim)))
            setattr(self, f"slot_gate_{name}", nn.Parameter(torch.zeros(dim)))
            for k in range(6):
                setattr(self, f"slot_aux_{name}_{k}", nn.Parameter(torch.zeros(dim)))
        self.topo_embed = nn.Parameter(torch.zeros(7, 128))

    def forward(self, slots: List[torch.Tensor], presence: List[bool], topo_stage: int) -> Dict[str, torch.Tensor]:
        active_flags = [
            bool(present) and values.numel() == dim and float(torch.linalg.vector_norm(values)) > 1e-6
            for dim, values, present in zip(SLOT_DIMS, slots, presence)
        ]
        scale = 4.0 / max(1, sum(1 for active in active_flags if active))
        projected = []
        for idx, (name, dim, values, active) in enumerate(zip(SLOT_NAMES, SLOT_DIMS, slots, active_flags)):
            if not active:
                projected.append(torch.zeros(dim, device=values.device))
                continue
            norm = getattr(self, f"slot_norm_{name}")
            gate = getattr(self, f"slot_gate_{name}")
            x = rms_norm(values, norm) * (1.0 + gate) * scale
            for k in range(6):
                aux = getattr(self, f"slot_aux_{name}_{k}")
                x = x * (1.0 + aux)
            projected.append(x)
        t = projected[3]
        if topo_stage < 7:
            t = t + self.topo_embed[topo_stage]
        x = torch.cat([projected[0], projected[1], projected[2], t], dim=-1)
        hidden = self.input(x)
        for block in self.blocks:
            h = block(hidden)
            a, b = h.chunk(2, dim=-1)
            gated = F.silu(a) * b
            hidden = hidden + fixed_fanout(gated, 1024)
        out = self.output(hidden)
        return {"z64": unit_prefix(out, 64), "z256": unit_prefix(out, 256), "z768": unit_prefix(out, 768)}

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {
            "input.weight": self.input.weight.detach().cpu().float(),
            "input.bias": self.input.bias.detach().cpu().float(),
            "output.weight": self.output.weight.detach().cpu().float(),
            "output.bias": self.output.bias.detach().cpu().float(),
            "topo_embed": self.topo_embed.detach().cpu().float(),
        }
        for i, block in enumerate(self.blocks):
            sd[f"blocks.{i}.weight"] = block.weight.detach().cpu().float()
            sd[f"blocks.{i}.bias"] = block.bias.detach().cpu().float()
        for name in SLOT_NAMES:
            sd[f"slot_norm.{name}"] = getattr(self, f"slot_norm_{name}").detach().cpu().float()
            sd[f"slot_gate.{name}"] = getattr(self, f"slot_gate_{name}").detach().cpu().float()
            for k in range(6):
                sd[f"slot_aux.{name}.{k}"] = getattr(self, f"slot_aux_{name}_{k}").detach().cpu().float()
        return sd


class McthLayerTorch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(384, 1152)
        self.gate = nn.Linear(384, 64)
        self.out = nn.Linear(384, 384)
        self.swiglu = nn.ModuleList([nn.Linear(384, 384) for _ in range(3)])
        self.input_norm = nn.Parameter(torch.ones(384))
        self.post_norm = nn.Parameter(torch.ones(384))


class McthTorch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.local_adapter = nn.Linear(384, 384)
        self.bridge_packer = nn.Linear(384, 384)
        self.local_norm = nn.Parameter(torch.ones(384))
        self.bridge_norm = nn.Parameter(torch.ones(384))
        self.output_norm = nn.Parameter(torch.ones(384))
        self.layers = nn.ModuleList([McthLayerTorch() for _ in range(2)])
        self.course = nn.Linear(384, 256)
        self.jepa_hidden = nn.Linear(384, 384)
        self.jepa_out = nn.Linear(384, 256)
        self.aux = nn.Linear(384, 32)
        self.topo_embed = nn.Parameter(torch.zeros(7, 128))
        self.route_embed = nn.Parameter(torch.zeros(5, 64))
        self.domain_embed = nn.Parameter(torch.zeros(5, 64))
        self.aux_calibration = nn.Parameter(torch.zeros(27, 32))

    def scan_layer(self, layer: McthLayerTorch, seq: torch.Tensor) -> torch.Tensor:
        state = torch.zeros(384, 384, device=seq.device)
        outs = []
        for token in seq:
            normed = rms_norm(token, layer.input_norm)
            qkv = layer.qkv(normed)
            q, k, v = qkv.chunk(3, dim=-1)
            gate = layer.gate(normed)
            alpha = torch.sigmoid(gate[:32].mean())
            beta = torch.sigmoid(gate[32:].mean())
            state_k = state @ k
            state = alpha * state + torch.outer(-alpha * beta * state_k + beta * v, k)
            recalled = state @ q
            x = token + layer.out(recalled)
            normed2 = rms_norm(x, layer.post_norm)
            a = layer.swiglu[0](normed2)
            b = layer.swiglu[1](normed2)
            x = x + layer.swiglu[2](F.silu(a) * b)
            outs.append(x)
        return torch.stack(outs)

    def forward(self, steps: torch.Tensor, topo_stage: int, bridge: torch.Tensor | None) -> Dict[str, torch.Tensor]:
        seq = []
        if bridge is not None:
            seq.append(torch.tanh(self.bridge_packer(rms_norm(bridge, self.bridge_norm))))
        for step in steps[:10]:
            raw = step.clone()
            if topo_stage < 7:
                raw[256:] = raw[256:] + self.topo_embed[topo_stage]
            seq.append(torch.tanh(self.local_adapter(rms_norm(raw, self.local_norm))))
        if not seq:
            seq = [torch.zeros(384)]
        hidden = torch.stack(seq)
        for layer in self.layers:
            hidden = self.scan_layer(layer, hidden)
        last = rms_norm(hidden[-1], self.output_norm)
        course = F.normalize(self.course(last).double(), p=2, dim=-1).float()
        jepa = F.normalize(self.jepa_out(torch.tanh(self.jepa_hidden(last))).double(), p=2, dim=-1).float()
        aux = self.aux(last) + self.aux_calibration[0]
        return {"course_summary": course, "jepa_bridge": jepa, "aux": aux}

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {
            "local_adapter.weight": self.local_adapter.weight.detach().cpu().float(),
            "local_adapter.bias": self.local_adapter.bias.detach().cpu().float(),
            "bridge_packer.weight": self.bridge_packer.weight.detach().cpu().float(),
            "bridge_packer.bias": self.bridge_packer.bias.detach().cpu().float(),
            "local_norm": self.local_norm.detach().cpu().float(),
            "bridge_norm": self.bridge_norm.detach().cpu().float(),
            "output_norm": self.output_norm.detach().cpu().float(),
            "course.weight": self.course.weight.detach().cpu().float(),
            "course.bias": self.course.bias.detach().cpu().float(),
            "jepa.hidden.weight": self.jepa_hidden.weight.detach().cpu().float(),
            "jepa.hidden.bias": self.jepa_hidden.bias.detach().cpu().float(),
            "jepa.out.weight": self.jepa_out.weight.detach().cpu().float(),
            "jepa.out.bias": self.jepa_out.bias.detach().cpu().float(),
            "aux.weight": self.aux.weight.detach().cpu().float(),
            "aux.bias": self.aux.bias.detach().cpu().float(),
            "topo_embed": self.topo_embed.detach().cpu().float(),
            "route_embed": self.route_embed.detach().cpu().float(),
            "domain_embed": self.domain_embed.detach().cpu().float(),
            "aux_calibration": self.aux_calibration.detach().cpu().float(),
        }
        for i, layer in enumerate(self.layers):
            sd[f"layers.{i}.qkv.weight"] = layer.qkv.weight.detach().cpu().float()
            sd[f"layers.{i}.qkv.bias"] = layer.qkv.bias.detach().cpu().float()
            sd[f"layers.{i}.gate.weight"] = layer.gate.weight.detach().cpu().float()
            sd[f"layers.{i}.gate.bias"] = layer.gate.bias.detach().cpu().float()
            sd[f"layers.{i}.out.weight"] = layer.out.weight.detach().cpu().float()
            sd[f"layers.{i}.out.bias"] = layer.out.bias.detach().cpu().float()
            for k in range(3):
                sd[f"layers.{i}.swiglu.{k}.weight"] = layer.swiglu[k].weight.detach().cpu().float()
                sd[f"layers.{i}.swiglu.{k}.bias"] = layer.swiglu[k].bias.detach().cpu().float()
            sd[f"layers.{i}.input_norm"] = layer.input_norm.detach().cpu().float()
            sd[f"layers.{i}.post_norm"] = layer.post_norm.detach().cpu().float()
        return sd


def count_params(sd: Dict[str, torch.Tensor]) -> int:
    return sum(t.numel() for t in sd.values())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_synthetic(seed: int, batch: int) -> Tuple[List[List[torch.Tensor]], List[List[bool]], List[int], torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    all_slots: List[List[torch.Tensor]] = []
    presences: List[List[bool]] = []
    topo: List[int] = []
    targets = []
    mcth_steps = []
    mcth_targets = []
    for b in range(batch):
        base = torch.randn(768, generator=g)
        slots = [
            base,
            torch.randn(384, generator=g),
            torch.randn(256, generator=g),
            torch.randn(128, generator=g),
        ]
        presence = [True, True, b % 3 != 0, b % 2 == 0]
        all_slots.append(slots)
        presences.append(presence)
        topo.append(b % 8)
        targets.append(F.normalize(base[:768].double(), p=2, dim=-1).float())
        steps = []
        for t in range(3):
            z = F.normalize(base + 0.05 * t * torch.randn(768, generator=g), p=2, dim=-1)[:256]
            kin = torch.randn(128, generator=g)
            steps.append(torch.cat([z, kin]))
        mcth_steps.append(torch.stack(steps))
        mcth_targets.append(F.normalize(base[:256].double(), p=2, dim=-1).float())
    return all_slots, presences, topo, torch.stack(targets), torch.stack(mcth_targets)


def load_shards(shards_dir: Path | None):
    if shards_dir is None or not shards_dir.is_dir():
        return [], [], []
    mcdh_positive = []
    mcdh_negative = []
    mcth_records = []
    for path in sorted(shards_dir.glob("*.mcdh")):
        for rec in read_mcdh(path):
            if rec.get("privacy_locked", False):
                continue
            if int(rec.get("neg_kind", 0)):
                mcdh_negative.append(rec)
            else:
                mcdh_positive.append(rec)
    for path in sorted(shards_dir.glob("*.mcth")):
        mcth_records.extend(read_mcth(path))
    return mcdh_positive, mcdh_negative, mcth_records


def mcth_bridge_from_record(mcth: McthTorch, rec: Dict) -> torch.Tensor | None:
    if not rec.get("has_bridge"):
        return None
    route = int(rec.get("route_op", 0)) % 5
    domain = int(rec.get("domain", 0)) % 5
    decay = torch.from_numpy(np.asarray(rec["decay"], dtype=np.float32))
    raw = torch.cat(
        [
            torch.from_numpy(np.asarray(rec["h_prev"], dtype=np.float32)),
            decay + mcth.route_embed[route],
            mcth.domain_embed[domain],
        ]
    )
    return raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20260501)
    ap.add_argument("--split", default="diag", choices=["diag", "train", "holdout"])
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args()
    if args.split == "holdout" and not args.release_seal:
        raise SystemExit("Rule 7: --split holdout requires --release-seal")
    verify_seed_allowed(args.seed, args.release_seal)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    spec = json.loads((Path(__file__).with_name("meta_heads_v1.json")).read_text(encoding="utf-8"))
    if spec["mcdh"]["params"] != MCDH_PARAM_COUNT or spec["mcth"]["params"] != MCTH_PARAM_COUNT:
        raise SystemExit("meta_heads_v1.json parameter manifest mismatch")

    mcdh = McdhTorch()
    mcth = McthTorch()
    sd_mcdh = mcdh.export_state_dict()
    sd_mcth = mcth.export_state_dict()
    assert count_params(sd_mcdh) == MCDH_PARAM_COUNT, count_params(sd_mcdh)
    assert count_params(sd_mcth) == MCTH_PARAM_COUNT, count_params(sd_mcth)

    steps = 1 if args.synthetic_smoke else max(1, args.steps)
    batch = 2 if args.synthetic_smoke else max(1, args.batch_size)
    mcdh_shards, mcdh_negative_shards, mcth_shards = load_shards(args.shards_dir)
    opt = torch.optim.AdamW(list(mcdh.parameters()) + list(mcth.parameters()), lr=1e-3)
    last_loss = 0.0
    for step_idx in range(steps):
        if mcdh_shards:
            chosen = [mcdh_shards[(step_idx * batch + i) % len(mcdh_shards)] for i in range(batch)]
            slots = [
                [torch.from_numpy(np.asarray(r[k], dtype=np.float32)) for k in ["slot_v", "slot_s", "slot_x", "slot_t"]]
                for r in chosen
            ]
            presences = [list(r["presence"]) for r in chosen]
            topo = [int(r["topo_stage"]) for r in chosen]
            target = torch.stack([torch.from_numpy(np.asarray(r["target"], dtype=np.float32)) for r in chosen])
        else:
            slots, presences, topo, target, _ = build_synthetic(args.seed, batch)
        opt.zero_grad()
        losses = []
        anchor_outputs = []
        positive_sims = []
        for i in range(batch):
            out = mcdh(slots[i], presences[i], topo[i])
            anchor_outputs.append(out)
            losses.append(
                0.25 * (1.0 - (out["z768"] * target[i]).sum())
                + 0.40 * (1.0 - (out["z256"] * target[i][:256]).sum())
                + 0.35 * (1.0 - (out["z64"] * target[i][:64]).sum())
            )
            pos = (out["z256"] * target[i][:256]).sum()
            positive_sims.append(pos)
            if batch > 1:
                negative = target[(i + 1) % batch]
                neg = (out["z256"] * negative[:256]).sum()
                losses.append(torch.relu(0.35 - pos + neg))
        if mcdh_negative_shards:
            for i in range(batch):
                rec = mcdh_negative_shards[(step_idx * batch + i) % len(mcdh_negative_shards)]
                neg_slots = [
                    torch.from_numpy(np.asarray(rec[k], dtype=np.float32))
                    for k in ["slot_v", "slot_s", "slot_x", "slot_t"]
                ]
                neg_out = mcdh(neg_slots, list(rec["presence"]), int(rec["topo_stage"]))
                neg_sim = (anchor_outputs[i]["z256"] * neg_out["z256"]).sum()
                losses.append(torch.relu(0.35 - positive_sims[i] + neg_sim))
        if mcth_shards:
            rec = mcth_shards[step_idx % len(mcth_shards)]
            step_tensors = [
                torch.cat(
                    [
                        torch.from_numpy(np.asarray(s["z"], dtype=np.float32)),
                        torch.from_numpy(np.asarray(s["kinematic_epoch"], dtype=np.float32)),
                    ]
                )
                for s in rec["steps"]
            ]
            bridge_raw = mcth_bridge_from_record(mcth, rec)
            mcth_out = mcth(torch.stack(step_tensors), int(rec.get("topo_stage", 7)), bridge_raw)
            target_course = torch.from_numpy(np.asarray(rec["target_course"], dtype=np.float32))
            target_jepa = torch.from_numpy(np.asarray(rec["target_jepa"], dtype=np.float32))
            target_aux = torch.from_numpy(np.asarray(rec["target_aux"], dtype=np.float32))
            losses.append((mcth_out["course_summary"] - target_course).pow(2).mean())
            losses.append((mcth_out["jepa_bridge"] - target_jepa).pow(2).mean())
            losses.append((mcth_out["aux"] - target_aux).pow(2).mean())
        else:
            mcth_out = mcth(torch.zeros(1, 384), 7, None)
            _, _, _, _, mcth_target = build_synthetic(args.seed, 1)
            losses.append((mcth_out["course_summary"] - mcth_target[0]).pow(2).mean())
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    sd_mcdh = mcdh.export_state_dict()
    sd_mcth = mcth.export_state_dict()
    assert_no_fp16_tensors(sd_mcdh)
    assert_no_fp16_tensors(sd_mcth)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mcdh_path = args.out_dir / "meta_checkpoint_distill_head.safetensors"
    mcth_path = args.out_dir / "meta_course_trajectory_head.safetensors"
    mcdh_q8_path = args.out_dir / "meta_checkpoint_distill_head.q8_0.bin"
    mcth_q8_path = args.out_dir / "meta_course_trajectory_head.q8_0.bin"
    save_file(sd_mcdh, str(mcdh_path), metadata={"format": "mcdh-x-v1"})
    save_file(sd_mcth, str(mcth_path), metadata={"format": "mcth-x-v1"})
    export_state_dict_q8(mcdh_q8_path, sd_mcdh)
    export_state_dict_q8(mcth_q8_path, sd_mcth)

    # Emit one deterministic parity sample after training.
    slots, presences, topo, mcdh_target, mcth_target = build_synthetic(args.seed + 1, 1)
    mcdh_out = mcdh(slots[0], presences[0], topo[0])
    step = torch.cat([torch.zeros(256), torch.zeros(128)])
    bridge_h_prev = np.zeros(256, dtype=np.float32)
    bridge_decay = np.zeros(64, dtype=np.float32)
    bridge_raw = mcth_bridge_from_record(
        mcth,
        {
            "has_bridge": True,
            "route_op": 0,
            "domain": 0,
            "h_prev": bridge_h_prev,
            "decay": bridge_decay,
        },
    )
    mcth_out = mcth(step.unsqueeze(0), 7, bridge_raw)
    parity = {
        "mcdh_input": {
            "slot_v": slots[0][0].tolist(),
            "slot_s": slots[0][1].tolist(),
            "slot_x": slots[0][2].tolist(),
            "slot_t": slots[0][3].tolist(),
            "presence": {"v": presences[0][0], "s": presences[0][1], "x": presences[0][2], "t": presences[0][3]},
            "topo_stage": topo[0],
        },
        "mcdh_output": {k: v.detach().cpu().tolist() for k, v in mcdh_out.items()},
        "mcth_input": {
            "steps": [{"z": step[:256].tolist(), "kinematic_epoch": step[256:].tolist()}],
            "bridge": {
                "h_prev": bridge_h_prev.tolist(),
                "route_op": "consult_to_execute",
                "target_domain": "web_document",
                "decay": bridge_decay.tolist(),
            },
            "topo_stage": 7,
        },
        "mcth_output": {k: v.detach().cpu().tolist() for k, v in mcth_out.items()},
    }
    (args.out_dir / "meta_parity.json").write_text(json.dumps(parity), encoding="utf-8")
    write_mcdh(
        args.out_dir / "sample.mcdh",
        [{
            "presence": presences[0],
            "topo_stage": topo[0],
            "domain": 0,
            "slot_v": slots[0][0].numpy(),
            "slot_s": slots[0][1].numpy(),
            "slot_x": slots[0][2].numpy(),
            "slot_t": slots[0][3].numpy(),
            "target": mcdh_target[0].numpy(),
        }],
    )
    write_mcth(
        args.out_dir / "sample.mcth",
        [{
            "steps": [{"z": step[:256].numpy(), "kinematic_epoch": step[256:].numpy()}],
            "has_bridge": True,
            "topo_stage": 7,
            "route_op": 0,
            "domain": 0,
            "h_prev": bridge_h_prev,
            "decay": bridge_decay,
            "target_course": mcth_target[0].numpy(),
            "target_jepa": mcth_target[0].numpy(),
            "target_aux": np.zeros(32, dtype=np.float32),
        }],
    )
    manifest = {
        "format": "mcdh-mcth-x-v1",
        "seed": args.seed,
        "split": args.split,
        "synthetic_smoke": bool(args.synthetic_smoke),
        "steps": steps,
        "final_loss": last_loss,
        "mcdh_params": MCDH_PARAM_COUNT,
        "mcth_params": MCTH_PARAM_COUNT,
        "mcdh_sha256": sha256_file(mcdh_path),
        "mcth_sha256": sha256_file(mcth_path),
        "mcdh_q8_0_sha256": sha256_file(mcdh_q8_path),
        "mcth_q8_0_sha256": sha256_file(mcth_q8_path),
    }
    (args.out_dir / "meta_heads_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())