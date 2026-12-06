"""Shared trainer for `pd_eval_nav_head` (`768 -> 2816 -> 768` residual condition/polarity head).

Implements QWENGYRE + FlashMask-3 counterfactual training:
- Shared-prefix tree masking (`J_max = 5`, `1/L_i` outer scenario normalization) + BPO/IAPO sibling margin
- 4-tier early-termination separation (`fault -> weight 0`, `timeout -> physical fidelity`,
  `abstain -> 0.5`, `fail -> 0.0`)
- Offline VHA linear Postmix on `fc2` virtual heads (`h_v = 4`, `delta = 0.15` QR-SVD clip),
  algebraically absorbed without transpose into `fc2.weight` (`fc2.bias` untouched)
- Exact match to `premium-discount-distill/src/heads.rs::PdEvalNavHead::from_vb` (`fc1.{weight,bias}`,
  `fc2.{weight,bias}`, `watchdog_bounds`) with F.gelu(approximate="tanh") & zero F16.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from vha_flashmask import (
    DEFAULT_DEV_SEED,
    assert_no_fp16_tensors,
    build_counterfactual_share_question_4vec,
    compute_tree_normalized_loss,
    fourvec_to_dense_bool_mask,
    select_4tier_target,
    verify_seed_allowed,
)


class PdEvalNavHeadTorch(nn.Module):
    def __init__(
        self,
        dim: int = 768,
        hidden_dim: int = 2816,
        use_vha: bool = True,
        h_v: int = 4,
        post_rank: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dim % h_v != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by h_v={h_v}")
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.use_vha = use_vha
        self.h_v = h_v
        self.hd = hidden_dim // h_v

        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.015)
        nn.init.zeros_(self.fc2.bias)

        if use_vha:
            self.post_a = nn.Parameter(torch.randn(h_v, post_rank) / (h_v ** 0.5))
            self.post_b = nn.Parameter(torch.zeros(h_v, post_rank))
        else:
            self.post_a = None
            self.post_b = None

    @torch.no_grad()
    def clip_spectrum_(self, delta: float = 0.15) -> float:
        if not self.use_vha or self.post_a is None or self.post_b is None:
            return 0.0
        if torch.all(self.post_b == 0):
            return 0.0
        _, rb = torch.linalg.qr(self.post_b.data.float(), mode="reduced")
        _, ra = torch.linalg.qr(self.post_a.data.float(), mode="reduced")
        s_max = float(torch.linalg.svdvals(rb @ ra.t())[0].item())
        if s_max > delta:
            self.post_b.data.mul_(delta / (s_max + 1e-12))
            s_max = float(delta)
        return s_max

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        h = F.gelu(self.fc1(x), approximate="tanh")
        if self.use_vha and self.post_a is not None and self.post_b is not None:
            m = torch.eye(self.h_v, dtype=h.dtype, device=h.device) + (self.post_b.to(h.dtype) @ self.post_a.to(h.dtype).t())
            h_mixed = torch.einsum("ij,bjd->bid", m, h.reshape(h.shape[0], self.h_v, self.hd)).reshape(h.shape[0], self.hidden_dim)
        else:
            h_mixed = h
        return x + self.fc2(h_mixed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.forward_raw(x)
        return F.normalize(raw.double(), p=2, dim=-1).float()

    @torch.no_grad()
    def export_merged_state_dict(
        self,
        watchdog_bounds: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.use_vha and self.post_a is not None and self.post_b is not None:
            m = torch.eye(self.h_v, dtype=torch.float64, device=self.fc2.weight.device) + (
                self.post_b.double() @ self.post_a.double().t()
            )
            w2 = self.fc2.weight.double().reshape(self.dim, self.h_v, self.hd)
            w2_abs = torch.einsum("oid,ij->ojd", w2, m).reshape(self.dim, self.hidden_dim).float()
        else:
            w2_abs = self.fc2.weight.detach().float()

        sd = {
            "fc1.weight": self.fc1.weight.detach().cpu().float().contiguous(),
            "fc1.bias": self.fc1.bias.detach().cpu().float().contiguous(),
            "fc2.weight": w2_abs.detach().cpu().float().contiguous(),
            "fc2.bias": self.fc2.bias.detach().cpu().float().contiguous(),
        }
        if watchdog_bounds is not None:
            sd["watchdog_bounds"] = torch.tensor(
                [float(watchdog_bounds[0]), float(watchdog_bounds[1])],
                dtype=torch.float32,
            )
        assert_no_fp16_tensors(sd)
        return sd


def select_role_priority_leaves(
    candidates: List[Dict[str, object]],
    j_max: int = 5,
) -> List[Dict[str, object]]:
    """QWENGYRE role-priority leaf selection keeping at most `J_max = 5` counterfactually paired branches."""
    if j_max <= 0 or not candidates:
        return []
    ordered = sorted(
        candidates,
        key=lambda c: (
            int(c.get("priority_tier", 1)),
            -float(c.get("utility", 0.0)),
            -int(c.get("tokens", 1)),
            str(c.get("id", "")),
        ),
    )
    return ordered[: int(j_max)]


def clip_seq_ratio_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    adv: torch.Tensor,
    seq_clip: Tuple[float, float] = (0.995, 1.005),
    tok_cap: float = 5.0,
) -> torch.Tensor:
    """QWENGYRE detached sequence importance ratio `[0.995, 1.005]` with per-token cap `5.0`."""
    delta_lp = logp_new - logp_old.detach()
    tok_ratio = torch.exp(delta_lp.clamp(max=float(np.log(tok_cap))))
    seq_ratio = torch.exp(delta_lp.mean(dim=-1, keepdim=True)).detach().clamp(seq_clip[0], seq_clip[1])
    return -(seq_ratio * tok_ratio * adv.detach()).mean()


def _generate_synthetic_quadruples(
    num_episodes: int,
    dim: int,
    seed: int,
    device: torch.device,
) -> List[Dict[str, object]]:
    """Deterministic dev-seed counterfactual quadruples across CanonicalFull, Reverse, Perforated, Twin-Abstain."""
    rng = np.random.default_rng(seed)
    statuses = ["pass", "pass", "pass", "timeout", "abstain", "fail", "fault"]
    # Validate Share Question FlashMask-3 packing alignment invariants
    lts, lte, uts, ute = build_counterfactual_share_question_4vec(16, 32, [8, 8], [8, 8])
    bool_m = fourvec_to_dense_bool_mask(lts, lte, uts, ute)
    assert bool_m[32, 0], "B+ branch must attend visual prefix [0, Lv)"
    assert not bool_m[48, 0], "B- branch must mask visual keys [0, Lv)"

    episodes = []
    for i in range(num_episodes):
        canon = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
        canon /= max(1e-8, float(np.linalg.norm(canon)))
        perforated = canon + rng.normal(0.0, 0.08, size=(dim,)).astype(np.float32)
        perforated /= max(1e-8, float(np.linalg.norm(perforated)))
        twin = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
        twin /= max(1e-8, float(np.linalg.norm(twin)))

        st = statuses[i % len(statuses)]
        assessable = not (st == "timeout" and (i % 14 == 10))
        target_score, weight = select_4tier_target(st, preserved_state_fidelity=0.92, assessable=assessable)
        pref_toks = 16 + int(i % 9)
        br_toks = [12 + int(i % 5), 18 + int((i * 3) % 7)]
        episodes.append(
            {
                "prefix_x": torch.from_numpy(canon).to(device),
                "branch_x": torch.stack(
                    [
                        torch.from_numpy(canon).to(device),
                        torch.from_numpy(perforated).to(device),
                        torch.from_numpy(twin).to(device),
                    ],
                    dim=0,
                ),
                "prefix_tokens": pref_toks,
                "branch_tokens": br_toks,
                "assessable": assessable,
                "target": float(target_score),
                "weight": float(weight),
                "status": st,
            }
        )
    return episodes


def train_pd_eval_nav(
    manifest: Optional[Path],
    out_path: Path,
    seed: int = DEFAULT_DEV_SEED,
    release_seal: bool = False,
    steps: int = 180,
    lr: float = 3e-4,
    dim: int = 768,
    hidden_dim: int = 2816,
    synthetic_episodes: int = 64,
    emit_ref: Optional[Path] = None,
) -> Dict[str, float]:
    verify_seed_allowed(seed, release_seal)
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    episodes: List[Dict[str, object]] = []
    if manifest is not None and manifest.exists() and manifest.stat().st_size > 0:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prefix_vec" in row and "branch_vecs" in row:
                st = str(row.get("status", "pass"))
                assessable = bool(row.get("assessable", True))
                tgt, w = select_4tier_target(st, float(row.get("fidelity", 1.0)), assessable=assessable)
                br_toks = [int(x) for x in row.get("branch_tokens", [16, 16])[:2]]
                while len(br_toks) < 2:
                    br_toks.append(16)
                episodes.append(
                    {
                        "prefix_x": torch.tensor(row["prefix_vec"], dtype=torch.float32, device=device),
                        "branch_x": torch.tensor(row["branch_vecs"], dtype=torch.float32, device=device),
                        "prefix_tokens": int(row.get("prefix_tokens", 16)),
                        "branch_tokens": br_toks,
                        "assessable": assessable,
                        "target": tgt,
                        "weight": w,
                        "status": st,
                    }
                )
    if not episodes:
        episodes = _generate_synthetic_quadruples(synthetic_episodes, dim, seed, device)

    model = PdEvalNavHeadTorch(dim=dim, hidden_dim=hidden_dim, use_vha=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    model.train()
    last_loss = 0.0
    for _ in range(steps):
        ep = episodes[int(rng.integers(0, len(episodes)))]
        if ep["weight"] == 0.0:
            # Tier 1 unresolved infra/parser fault: masked out (`L_i = 0`), zero gradient.
            continue
        pref_x = ep["prefix_x"]  # [dim]
        br_x = ep["branch_x"]  # [B, dim]
        pref_out = model(pref_x)[0]
        br_out = model(br_x)

        prefix_loss = 1.0 - (pref_out * pref_x).sum()
        # Branch 0 (Canonical) & Branch 1 (LocalPerforated) converge to CanonicalFull; Branch 2 (Twin distractor) stays separated
        sim_canon = (br_out[0] * pref_x).sum()
        sim_perf = (br_out[1] * pref_x).sum()
        sim_twin = (br_out[2] * pref_x).sum() if br_out.shape[0] > 2 else torch.zeros_like(sim_canon)

        b_losses = [
            1.0 - sim_canon,
            (1.0 - sim_perf) if ep["status"] in ("pass", "timeout") else F.mse_loss(sim_perf, torch.tensor(ep["target"], device=device)),
        ]
        sibling_margin = F.relu(0.18 - (sim_canon - sim_twin))
        loss = compute_tree_normalized_loss(
            b_losses,
            shared_prefix_loss=prefix_loss,
            sibling_margin_loss=sibling_margin,
            lambda_cf=0.25,
            branch_token_counts=ep.get("branch_tokens"),
            shared_prefix_tokens=int(ep.get("prefix_tokens", 0)),
        ) * float(ep["weight"])

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.clip_spectrum_(0.15)
        last_loss = float(loss.item())

    model.eval()
    raw_norms: List[float] = []
    with torch.no_grad():
        for ep in episodes:
            r = model.forward_raw(ep["branch_x"])
            raw_norms.extend(float(v) for v in torch.linalg.vector_norm(r.double(), dim=-1).tolist())

    wd_min = max(1e-4, min(0.05, min(raw_norms) * 0.2))
    wd_max = max(25.0, max(raw_norms) * 4.0)
    merged_sd = model.export_merged_state_dict(watchdog_bounds=(wd_min, wd_max))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(merged_sd, str(tmp), metadata={"format": "pd_eval_nav_head_v1"})
    os.replace(tmp, out_path)

    # Parity check unmerged vs merged
    test_x = episodes[0]["branch_x"]
    with torch.no_grad():
        unmerged_y = model(test_x)
    merged_m = PdEvalNavHeadTorch(dim=dim, hidden_dim=hidden_dim, use_vha=False).to(device)
    merged_m.eval()
    with torch.no_grad():
        merged_m.fc1.weight.copy_(merged_sd["fc1.weight"].to(device))
        merged_m.fc1.bias.copy_(merged_sd["fc1.bias"].to(device))
        merged_m.fc2.weight.copy_(merged_sd["fc2.weight"].to(device))
        merged_m.fc2.bias.copy_(merged_sd["fc2.bias"].to(device))
        merged_y = merged_m(test_x)

    cos_min = float(F.cosine_similarity(unmerged_y, merged_y).min().item())
    if cos_min < 0.999999:
        raise RuntimeError(f"PdEvalNavHead VHA absorption mismatch: cos_min={cos_min}")

    if emit_ref is not None:
        emit_ref.parent.mkdir(parents=True, exist_ok=True)
        emit_ref.write_text(
            json.dumps({"input": test_x[0].cpu().numpy().tolist(), "output": merged_y[0].cpu().numpy().tolist()}),
            encoding="utf-8",
        )

    return {
        "final_loss": last_loss,
        "cos_min": cos_min,
        "wd_min": wd_min,
        "wd_max": wd_max,
        "param_count": float(sum(t.numel() for k, t in merged_sd.items() if k != "watchdog_bounds")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train pd_eval_nav_head from CanonicalFull & counterfactual quadruples")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--out", type=Path, default=Path("pd_eval_nav_head.safetensors"))
    ap.add_argument("--emit-ref", type=Path, default=None)
    args = ap.parse_args()

    stats = train_pd_eval_nav(
        manifest=args.manifest,
        out_path=args.out,
        seed=args.seed,
        release_seal=args.release_seal,
        steps=args.steps,
        emit_ref=args.emit_ref,
    )
    print(f"[pd_eval_nav_head] trained -> {args.out} stats={json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
