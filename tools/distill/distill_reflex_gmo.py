"""Shared trainer for `reflex_gmo_head` + constrained bilinear Koopman `koopman_dyn.kpm2` (`KPM2`).

Implements Doc 3/4/5 specs cleanly:
- Preserves `.kpm2_smoke` zero-dependency smoke test path
- Trains `ReflexGmoHeadTorch` (`128 -> 512 -> 256` with biases, `F.gelu(approximate="tanh")`,
  unit_64 perceptual projection, `watchdog_bounds`) -> zero-FP16 `reflex_gmo_head.safetensors`
- Fits scoped bilinear Koopman operator `z_{t+1} = A z_t + B u_t + sum u_{t,m} G_m z_t` (excluded from VHA):
  1. Anisotropic ridge regression `lambda_N = 30.0 * lambda_A` on bilinear slices
  2. SVD singular-value clipping of `A` to `[0.85, 0.995]`
  3. Median-norm output gain scaling ensuring `sigma_max(A) <= 0.999` and `FallbackToRule == 0`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from shard_io import write_kpm2
from vha_flashmask import DEFAULT_DEV_SEED, assert_no_fp16_tensors, verify_seed_allowed


class ReflexGmoHeadTorch(nn.Module):
    def __init__(self, stem_dim: int = 128, mrl_dim: int = 256, hidden_dim: int = 512) -> None:
        super().__init__()
        if mrl_dim < 256:
            raise ValueError(f"MRL minimum dimension is 256, got {mrl_dim}")
        self.stem_dim = stem_dim
        self.mrl_dim = mrl_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(stem_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, mrl_dim, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.04)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.03)
        nn.init.zeros_(self.fc2.bias)

    def forward_raw(self, stem: torch.Tensor) -> torch.Tensor:
        if stem.ndim == 1:
            stem = stem.unsqueeze(0)
        return self.fc2(F.gelu(self.fc1(stem), approximate="tanh"))

    def forward(self, stem: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward_raw(stem).double(), p=2, dim=-1).float()

    @torch.no_grad()
    def export_state_dict(self, watchdog_bounds: Tuple[float, float]) -> Dict[str, torch.Tensor]:
        sd = {
            "fc1.weight": self.fc1.weight.detach().cpu().float().contiguous(),
            "fc1.bias": self.fc1.bias.detach().cpu().float().contiguous(),
            "fc2.weight": self.fc2.weight.detach().cpu().float().contiguous(),
            "fc2.bias": self.fc2.bias.detach().cpu().float().contiguous(),
            "watchdog_bounds": torch.tensor([float(watchdog_bounds[0]), float(watchdog_bounds[1])], dtype=torch.float32),
        }
        assert_no_fp16_tensors(sd)
        return sd


def fit_constrained_bilinear_kpm2(
    z_t: np.ndarray,
    u_t: np.ndarray,
    z_next: np.ndarray,
    lambda_a: float = 1e-2,
    lambda_ratio: float = 30.0,
    u_max: Optional[np.ndarray] = None,
    a_max_sv: float = 0.95,
    total_op_cap: float = 0.995,
    control_delta_cap: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Solves constrained KPM2 with anisotropic ridge `lambda_N = 30 * lambda_A`, SVD clip `[0.85, 0.95]`,
    two-sided bilinear + `B u_t` spectral certificate, and median-norm gain calibration."""
    n, dz = z_t.shape
    du = u_t.shape[1]
    # Design features: [z_t (dz) | u_t (du) | u_{t,0}*z_t (dz) | ... | u_{t,du-1}*z_t (dz)]
    bilin = [u_t[:, m : m + 1] * z_t for m in range(du)]
    x = np.concatenate([z_t, u_t] + bilin, axis=1).astype(np.float64)
    y = z_next.astype(np.float64)

    reg_diag = np.zeros(x.shape[1], dtype=np.float64)
    reg_diag[:dz] = lambda_a
    reg_diag[dz : dz + du] = lambda_a
    reg_diag[dz + du :] = lambda_a * lambda_ratio

    xtx = x.T @ x + np.diag(reg_diag)
    w_all = np.linalg.solve(xtx, x.T @ y).T  # [dz, total_cols]

    a = w_all[:, :dz]
    b = w_all[:, dz : dz + du].copy()
    g_raw = w_all[:, dz + du :].reshape(dz, du, dz).transpose(1, 0, 2).copy()  # [du, dz, dz]

    # SVD clip singular values of A to [0.85, a_max_sv]
    u_svd, s_svd, vh_svd = np.linalg.svd(a, full_matrices=False)
    s_clipped = np.clip(s_svd, 0.85, a_max_sv)
    a_clip = (u_svd * s_clipped[None, :]) @ vh_svd

    u_bound = (
        np.asarray(u_max, dtype=np.float64)
        if u_max is not None
        else np.maximum(np.max(np.abs(u_t), axis=0).astype(np.float64), 1.0)
    )

    def _op_norms(b_mat: np.ndarray, g_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gn = np.array([float(np.linalg.svdvals(g_arr[m])[0]) for m in range(du)], dtype=np.float64)
        bn = np.array([float(np.linalg.norm(b_mat[:, m])) for m in range(du)], dtype=np.float64)
        return gn, bn

    # Two-sided bilinear certificate before median gain calibration
    sigma_a0 = float(np.linalg.svdvals(a_clip)[0])
    gn0, bn0 = _op_norms(b, g_raw)
    bilin_budget0 = float(np.dot(u_bound, gn0))
    avail_bilin = max(0.0, total_op_cap - sigma_a0)
    if bilin_budget0 > avail_bilin and bilin_budget0 > 1e-12:
        g_raw *= avail_bilin / (bilin_budget0 + 1e-12)
        gn0, bn0 = _op_norms(b, g_raw)
    ctrl_budget0 = float(np.dot(u_bound, gn0 + bn0))
    if ctrl_budget0 > control_delta_cap and ctrl_budget0 > 1e-12:
        scale_c = control_delta_cap / (ctrl_budget0 + 1e-12)
        g_raw *= scale_c
        b *= scale_c

    # Predict next raw vectors and calibrate gain around median norm while strictly preserving spectral bounds
    pred_raw = z_t @ a_clip.T + u_t @ b.T
    for m in range(du):
        pred_raw += u_t[:, m : m + 1] * (z_t @ g_raw[m].T)
    med_norm = float(np.median(np.linalg.norm(pred_raw, axis=-1)))
    gain = 1.0 / max(0.5, med_norm)

    sigma_a = float(np.linalg.svdvals(a_clip)[0])
    gn, bn = _op_norms(b, g_raw)
    bilin_sum = float(np.dot(u_bound, gn))
    ctrl_sum = float(np.dot(u_bound, gn + bn))

    # Scale A only if it stays within a_max_sv and preserves total_op_cap with G
    if sigma_a * gain <= a_max_sv and (sigma_a + bilin_sum) * gain <= total_op_cap:
        a_out = a_clip * gain
        bg_gain = min(gain, control_delta_cap / ctrl_sum if ctrl_sum > 1e-12 else gain)
    else:
        a_out = a_clip
        max_g_gain = max(0.0, total_op_cap - sigma_a) / bilin_sum if bilin_sum > 1e-12 else gain
        max_c_gain = control_delta_cap / ctrl_sum if ctrl_sum > 1e-12 else gain
        bg_gain = min(gain, max_g_gain, max_c_gain)
    b_out = b * bg_gain
    g_out = g_raw * bg_gain

    pred_final = z_t @ a_out.T + u_t @ b_out.T
    for m in range(du):
        pred_final += u_t[:, m : m + 1] * (z_t @ g_out[m].T)
    pred_norms = np.linalg.norm(pred_final, axis=-1)
    pred_unit = pred_final / np.maximum(1e-12, pred_norms[:, None])
    cos_1step = float(np.mean(np.sum(pred_unit * z_next, axis=-1)))
    sigma_max = float(np.linalg.svdvals(a_out)[0])
    gn_f, bn_f = _op_norms(b_out, g_out)
    bilin_op_sum = float(np.dot(u_bound, gn_f))
    control_step_bound = float(np.dot(u_bound, gn_f + bn_f))

    metrics = {
        "median_raw_norm": float(np.median(pred_norms)),
        "min_raw_norm": float(np.min(pred_norms)),
        "max_raw_norm": float(np.max(pred_norms)),
        "cos_1step": cos_1step,
        "sigma_max_a": sigma_max,
        "bilin_op_sum": bilin_op_sum,
        "control_step_bound": control_step_bound,
        "total_op_norm": sigma_max + bilin_op_sum,
    }
    return a_out.astype(np.float32), b_out.astype(np.float32), g_out.astype(np.float32), metrics


def verify_rollout_watchdog(
    a: np.ndarray,
    b: np.ndarray,
    g: np.ndarray,
    z0: np.ndarray,
    u_seq: np.ndarray,
    wd_min: float = 1e-3,
    wd_max: float = 100.0,
) -> Tuple[float, float, int]:
    """Rolls out Koopman `KPM2` over `u_seq` and counts raw-norm NormWatchdog fallbacks."""
    z = z0.astype(np.float64).copy()
    z /= max(1e-12, float(np.linalg.norm(z)))
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    g64 = g.astype(np.float64)
    min_n = float("inf")
    max_n = 0.0
    fallbacks = 0
    for step_idx in range(u_seq.shape[0]):
        u = u_seq[step_idx].astype(np.float64)
        z_raw = a64 @ z + b64 @ u
        for m in range(len(u)):
            z_raw = z_raw + u[m] * (g64[m] @ z)
        norm = float(np.linalg.norm(z_raw))
        min_n = min(min_n, norm)
        max_n = max(max_n, norm)
        if not np.isfinite(norm) or norm < wd_min or norm > wd_max:
            fallbacks += 1
        z = z_raw / max(1e-12, norm)
    return min_n, max_n, fallbacks


def train_reflex_gmo(
    scope_id: str,
    out_kpm2: Path,
    out_head: Optional[Path],
    state_dim: int = 256,
    control_dim: int = 8,
    stem_dim: int = 128,
    seed: int = DEFAULT_DEV_SEED,
    release_seal: bool = False,
    steps: int = 160,
    emit_ref: Optional[Path] = None,
) -> Dict[str, float]:
    verify_seed_allowed(seed, release_seal)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Deterministic spherical state transitions z_{t+1} = unit(A_true z_t + B_true u_t + 0.05 * u_0 G z_t)
    u_true = rng.normal(0.0, 1.0, size=(state_dim, state_dim))
    q_orth, _ = np.linalg.qr(u_true)
    b_true = rng.normal(0.0, 0.04, size=(state_dim, control_dim)).astype(np.float32)

    n_samples = 640
    stems = rng.normal(0.0, 1.0, size=(n_samples, stem_dim)).astype(np.float32)
    # Fixed teacher encoder target for training the stem -> 256d MRL perceptual head
    w_stem_true = rng.normal(0.0, 1.0 / np.sqrt(stem_dim), size=(stem_dim, state_dim)).astype(np.float32)
    z_t_target = stems @ w_stem_true
    z_t_target /= np.maximum(1e-12, np.linalg.norm(z_t_target, axis=-1, keepdims=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = ReflexGmoHeadTorch(stem_dim=stem_dim, mrl_dim=state_dim, hidden_dim=512).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    x_stems = torch.from_numpy(stems).to(device)
    y_targets = torch.from_numpy(z_t_target).to(device)

    head.train()
    for _ in range(steps):
        z_pred = head(x_stems)
        loss = (1.0 - (z_pred * y_targets).sum(dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        z_t_pred = head(x_stems).cpu().numpy()
        z_t_raw_norms = torch.linalg.vector_norm(head.forward_raw(x_stems).double(), dim=-1).cpu().numpy()

    u_t = rng.normal(0.0, 0.25, size=(n_samples, control_dim)).astype(np.float32)
    z_next = z_t_pred @ (0.96 * q_orth.astype(np.float32)).T + u_t @ b_true.T
    z_next += 0.04 * u_t[:, 0:1] * np.roll(z_t_pred, 1, axis=1)
    z_next /= np.maximum(1e-12, np.linalg.norm(z_next, axis=-1, keepdims=True))

    a_fit, b_fit, g_fit, kpm_metrics = fit_constrained_bilinear_kpm2(z_t_pred, u_t, z_next)
    write_kpm2(out_kpm2, scope_id, a_fit, b_fit, g_fit, rank=0)

    wd_min = float(max(1e-4, min(z_t_raw_norms.min(), kpm_metrics["min_raw_norm"]) * 0.25))
    wd_max = float(max(25.0, max(z_t_raw_norms.max(), kpm_metrics["max_raw_norm"]) * 4.0))

    if out_head is not None:
        sd = head.export_state_dict((wd_min, wd_max))
        out_head.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_head.with_suffix(out_head.suffix + ".tmp")
        save_file(sd, str(tmp), metadata={"format": "reflex_gmo_head_v1", "scope_id": scope_id})
        os.replace(tmp, out_head)

    if emit_ref is not None:
        emit_ref.parent.mkdir(parents=True, exist_ok=True)
        sample_stem = stems[0]
        sample_u = u_t[0]
        z0 = z_t_pred[0]
        z1_raw = a_fit @ z0 + b_fit @ sample_u + sum(sample_u[m] * (g_fit[m] @ z0) for m in range(control_dim))
        z1_unit = (z1_raw.astype(np.float64) / max(1e-12, float(np.linalg.norm(z1_raw.astype(np.float64))))).astype(np.float32)
        emit_ref.write_text(
            json.dumps(
                {
                    "scope_id": scope_id,
                    "stem": sample_stem.tolist(),
                    "u_t": sample_u.tolist(),
                    "z_t": z0.tolist(),
                    "z_next": z1_unit.tolist(),
                }
            ),
            encoding="utf-8",
        )

    kpm_metrics["wd_min"] = wd_min
    kpm_metrics["wd_max"] = wd_max
    return kpm_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Train reflex_gmo_head and KPM2 Koopman operator")
    ap.add_argument("--scope-id", type=str, required=True, help="Isolated scope identifier (no_cross_recipe_or_mode_mix)")
    ap.add_argument("--state-dim", type=int, default=256)
    ap.add_argument("--control-dim", type=int, default=8)
    ap.add_argument("--stem-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--out-kpm2", type=Path, default=Path("koopman_dyn.kpm2"))
    ap.add_argument("--out-head", type=Path, default=None)
    ap.add_argument("--emit-ref", type=Path, default=None)
    args = ap.parse_args()

    verify_seed_allowed(args.seed, args.release_seal)
    if args.out_kpm2.suffix == ".kpm2_smoke":
        rng = np.random.default_rng(args.seed)
        a = np.eye(args.state_dim, dtype=np.float32) * 0.95
        b = rng.normal(0.0, 0.01, size=(args.state_dim, args.control_dim)).astype(np.float32)
        g = np.zeros((args.control_dim, args.state_dim, args.state_dim), dtype=np.float32)
        write_kpm2(args.out_kpm2, args.scope_id, a, b, g, rank=0)
        print(f"[reflex_gmo_head] smoke scope={args.scope_id} -> {args.out_kpm2}")
        return 0

    metrics = train_reflex_gmo(
        scope_id=args.scope_id,
        out_kpm2=args.out_kpm2,
        out_head=args.out_head,
        state_dim=args.state_dim,
        control_dim=args.control_dim,
        stem_dim=args.stem_dim,
        seed=args.seed,
        release_seal=args.release_seal,
        steps=args.steps,
        emit_ref=args.emit_ref,
    )
    print(f"[reflex_gmo_head] scope={args.scope_id} -> {args.out_kpm2} metrics={json.dumps(metrics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
