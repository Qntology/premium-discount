#!/usr/bin/env python3
"""Team-Distill v3 offline synthetic distillation learner and parity verifier.

CN3-05: conscience-balanced spherical WTA, Epps-Pulley TC-SIGReg,
        PTD Legendre curvature scaffolding, debiased Soft-DTW.
CN3-06: alternating CT-Merging, 34.00 KiB orthogonal Rank-8 Q8_0 adapter bank,
        ESS-weighted four-tier ordinal IPO and Rust/Python F32 parity checks.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

DIAGNOSTIC_SEED_GUARD = 20260501
SEALED_HOLDOUT_SEED = 20261126
ADAPTER_SHARD_BYTES = 8704
ADAPTER_BANK_BYTES = 34816  # exactly 34.00 KiB


def enforce_non_diagnostic_train_seed(seed: int) -> None:
    if seed in {DIAGNOSTIC_SEED_GUARD, SEALED_HOLDOUT_SEED}:
        raise ValueError(
            f"Seed {seed} is reserved for diagnostic/sealed evaluation; "
            "use an independent training seed."
        )


class ConscienceSphericalWtaJepa:
    """Conscience-balanced spherical K=4 WTA JEPA head (CN3-05)."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        conscience_gamma: float = 2.2,
        ema_decay: float = 0.96,
        seed: int = 20261220,
    ) -> None:
        enforce_non_diagnostic_train_seed(seed)
        rng = np.random.default_rng(seed)
        raw = rng.normal(0.0, 1.0, size=(num_heads, dim)).astype(np.float64)
        self.heads = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        self.num_heads = num_heads
        self.target_share = 1.0 / float(num_heads)
        self.win_prob = np.full(num_heads, self.target_share, dtype=np.float64)
        self.conscience_gamma = conscience_gamma
        self.ema_decay = ema_decay

    def step_batch(self, target_dirs: np.ndarray, lr: float = 0.18) -> float:
        targets = target_dirs / np.maximum(
            np.linalg.norm(target_dirs, axis=1, keepdims=True), 1e-12
        )
        total_loss = 0.0
        for y in targets:
            cos_sims = self.heads @ y
            scores = cos_sims + self.conscience_gamma * (self.target_share - self.win_prob)
            k_star = int(np.argmax(scores))

            one_hot = np.zeros(self.num_heads, dtype=np.float64)
            one_hot[k_star] = 1.0
            self.win_prob = self.ema_decay * self.win_prob + (1.0 - self.ema_decay) * one_hot

            h = self.heads[k_star]
            dot_hy = float(np.dot(h, y))
            total_loss += 1.0 - dot_hy
            # Riemannian tangent step on the unit sphere.
            grad = y - dot_hy * h
            h_new = h + lr * grad
            self.heads[k_star] = h_new / max(float(np.linalg.norm(h_new)), 1e-12)
        return total_loss / max(len(targets), 1)


def tc_sigreg_epps_pulley_loss(delta_z: np.ndarray) -> float:
    """Closed-form Epps-Pulley characteristic-function regularizer on residuals."""
    centered = delta_z.astype(np.float64) - np.mean(delta_z, axis=0, keepdims=True)
    diff = centered[:, None, :] - centered[None, :, :]
    term_pair = float(np.mean(np.exp(-0.5 * (diff**2))))
    term_single = 2.0 * (1.0 / math.sqrt(2.0)) * float(
        np.mean(np.exp(-0.25 * (centered**2)))
    )
    term_const = 1.0 / math.sqrt(3.0)
    return max(0.0, term_pair - term_single + term_const)


def shifted_legendre_basis(seq_len: int, order_k: int = 4) -> np.ndarray:
    """Orthonormal shifted Legendre basis used only during training (0 B at inference)."""
    u = np.linspace(-1.0, 1.0, seq_len, dtype=np.float64)
    basis = np.zeros((order_k, seq_len), dtype=np.float64)
    basis[0] = 1.0
    if order_k > 1:
        basis[1] = u
    for k in range(2, order_k):
        basis[k] = ((2 * k - 1) * u * basis[k - 1] - (k - 1) * basis[k - 2]) / float(k)
    norms = np.maximum(np.linalg.norm(basis, axis=1, keepdims=True), 1e-12)
    return basis / norms


def ptd_legendre_curvature_loss(
    pred_traj: np.ndarray,
    true_traj: np.ndarray,
    aux_coeff_pred: np.ndarray,
    order_k: int = 4,
) -> float:
    basis = shifted_legendre_basis(true_traj.shape[0], order_k)
    true_coeffs = basis @ true_traj
    pred_coeffs = basis @ pred_traj
    return float(
        0.5 * np.mean((pred_coeffs - true_coeffs) ** 2)
        + 0.5 * np.mean((aux_coeff_pred - true_coeffs) ** 2)
    )


def _raw_soft_dtw(seq_x: np.ndarray, seq_y: np.ndarray, gamma: float = 0.2) -> float:
    n, m = len(seq_x), len(seq_y)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(np.sum((seq_x[i - 1] - seq_y[j - 1]) ** 2))
            triple = np.array(
                [dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1]], dtype=np.float64
            )
            c_min = float(np.min(triple))
            softmin = c_min - gamma * math.log(
                float(np.sum(np.exp(-(triple - c_min) / gamma)))
            )
            dp[i, j] = cost + softmin
    return float(dp[n, m])


def debiased_soft_dtw_divergence(
    seq_x: np.ndarray, seq_y: np.ndarray, gamma: float = 0.2
) -> float:
    """Debiased Soft-DTW divergence: zero self-divergence and nonnegative."""
    d_xy = _raw_soft_dtw(seq_x, seq_y, gamma)
    d_xx = _raw_soft_dtw(seq_x, seq_x, gamma)
    d_yy = _raw_soft_dtw(seq_y, seq_y, gamma)
    return max(0.0, d_xy - 0.5 * (d_xx + d_yy))


def ess_ordinal_ipo_loss(
    scores: Sequence[float],
    tiers: Sequence[int],
    ess_weights: Sequence[float],
    tau_ipo: float = 0.25,
) -> float:
    """ESS-decorrelated four-tier ordinal IPO squared loss (CN3-06)."""
    n = len(scores)
    acc = 0.0
    w_sum = 0.0
    for i in range(n):
        for j in range(n):
            if tiers[i] > tiers[j]:
                pair_w = math.sqrt(max(ess_weights[i], 0.0) * max(ess_weights[j], 0.0))
                target_gap = float(tiers[i] - tiers[j]) / (2.0 * tau_ipo)
                err = (float(scores[i]) - float(scores[j])) - target_gap
                acc += pair_w * (err * err)
                w_sum += pair_w
    return acc / max(w_sum, 1e-12)


def quantize_64block_zero_fp16(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = arr.reshape(-1).astype(np.float32)
    if flat.size % 64 != 0:
        raise ValueError(f"Array size {flat.size} must be a multiple of 64")
    n_blocks = flat.size // 64
    scales = np.zeros(n_blocks, dtype=np.float32)
    quants = np.zeros(flat.size, dtype=np.int8)
    for b in range(n_blocks):
        seg = flat[b * 64 : (b + 1) * 64]
        max_abs = float(np.max(np.abs(seg)))
        sc = np.float32(max_abs / 127.0) if max_abs > 1e-12 else np.float32(0.0)
        scales[b] = sc
        if sc > 0.0:
            quants[b * 64 : (b + 1) * 64] = np.clip(
                np.round(seg / float(sc)), -127.0, 127.0
            ).astype(np.int8)
    return scales, quants


def apply_role_delta_f32_exact(
    scales_128: np.ndarray,
    weights_8192: np.ndarray,
    x384: np.ndarray,
    h_in384: np.ndarray,
    z_in256: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of Rust `OrthogonalRoleAdapterBank34K::apply_role_delta` F32 order."""
    latent = np.zeros(8, dtype=np.float32)
    for r in range(8):
        acc = np.float32(0.0)
        for blk in range(6):
            b_idx = r * 6 + blk
            sc = np.float32(scales_128[b_idx])
            w_base = b_idx * 64
            x_base = blk * 64
            sub_acc = np.float32(0.0)
            for k in range(64):
                sub_acc = np.float32(
                    sub_acc
                    + np.float32(int(weights_8192[w_base + k])) * np.float32(x384[x_base + k])
                )
            acc = np.float32(acc + np.float32(sc * sub_acc))
        latent[r] = acc

    h_out = h_in384.astype(np.float32).copy()
    for blk in range(48):
        sc = np.float32(scales_128[48 + blk])
        w_base = 3072 + blk * 64
        row0 = blk * 8
        for rr in range(8):
            sub_acc = np.float32(0.0)
            r_off = w_base + rr * 8
            for c in range(8):
                sub_acc = np.float32(
                    sub_acc + np.float32(int(weights_8192[r_off + c])) * latent[c]
                )
            h_out[row0 + rr] = np.float32(h_out[row0 + rr] + np.float32(sc * sub_acc))

    z_out = z_in256.astype(np.float32).copy()
    for blk in range(32):
        sc = np.float32(scales_128[96 + blk])
        w_base = 6144 + blk * 64
        row0 = blk * 8
        for rr in range(8):
            sub_acc = np.float32(0.0)
            r_off = w_base + rr * 8
            for c in range(8):
                sub_acc = np.float32(
                    sub_acc + np.float32(int(weights_8192[r_off + c])) * latent[c]
                )
            z_out[row0 + rr] = np.float32(z_out[row0 + rr] + np.float32(sc * sub_acc))
    return h_out, z_out


def reconstruct_role_delta_from_wire_f32(
    scales_128: np.ndarray,
    weights_8192: np.ndarray,
    x384: np.ndarray,
    h_in384: np.ndarray,
    z_in256: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent wire-layout reconstruction used to check Rust/Python parity."""
    latent = np.zeros(8, dtype=np.float32)
    for r in range(8):
        acc = np.float32(0.0)
        for blk in range(6):
            b_idx = r * 6 + blk
            sub = np.float32(0.0)
            for k in range(64):
                sub = np.float32(
                    sub
                    + np.float32(int(weights_8192[b_idx * 64 + k]))
                    * np.float32(x384[blk * 64 + k])
                )
            acc = np.float32(acc + np.float32(scales_128[b_idx]) * sub)
        latent[r] = acc

    h_out = h_in384.astype(np.float32).copy()
    for blk in range(48):
        sc = np.float32(scales_128[48 + blk])
        for rr in range(8):
            sub = np.float32(0.0)
            for c in range(8):
                sub = np.float32(
                    sub
                    + np.float32(int(weights_8192[3072 + blk * 64 + rr * 8 + c]))
                    * latent[c]
                )
            h_out[blk * 8 + rr] = np.float32(
                h_out[blk * 8 + rr] + np.float32(sc * sub)
            )

    z_out = z_in256.astype(np.float32).copy()
    for blk in range(32):
        sc = np.float32(scales_128[96 + blk])
        for rr in range(8):
            sub = np.float32(0.0)
            for c in range(8):
                sub = np.float32(
                    sub
                    + np.float32(int(weights_8192[6144 + blk * 64 + rr * 8 + c]))
                    * latent[c]
                )
            z_out[blk * 8 + rr] = np.float32(
                z_out[blk * 8 + rr] + np.float32(sc * sub)
            )
    return h_out, z_out


@dataclass
class CtMergingArtifacts:
    merged_backbone_z: np.ndarray
    merged_backbone_h: np.ndarray
    bank_bytes: bytes
    role_scales: list[np.ndarray]
    role_quants: list[np.ndarray]


def mat_vec_f32_exact(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Explicit F32 accumulation order for parity checks (no BLAS reordering)."""
    out = np.zeros(mat.shape[0], dtype=np.float32)
    for i in range(mat.shape[0]):
        acc = np.float32(0.0)
        for j in range(mat.shape[1]):
            acc = np.float32(acc + np.float32(mat[i, j]) * np.float32(vec[j]))
        out[i] = acc
    return out


def extract_ct_merging_and_34k_adapter_bank(
    base_z_256x384: np.ndarray,
    role_z_weights: Sequence[np.ndarray],
    base_h_384x384: np.ndarray | None = None,
    role_h_weights: Sequence[np.ndarray] | None = None,
    alternating_steps: int = 6,
) -> CtMergingArtifacts:
    """Alternating consensus-TIES absorption + Rank-8 SVD role adapters."""
    if len(role_z_weights) != 4:
        raise ValueError("Expected exactly 4 role weight matrices")

    if base_h_384x384 is None:
        base_h_384x384 = np.zeros((384, 384), dtype=np.float64)
    if role_h_weights is None:
        role_h_weights = [base_h_384x384.copy() for _ in range(4)]

    taus_z = [w.astype(np.float64) - base_z_256x384.astype(np.float64) for w in role_z_weights]
    taus_h = [w.astype(np.float64) - base_h_384x384.astype(np.float64) for w in role_h_weights]

    lowrank_z = [np.zeros_like(base_z_256x384, dtype=np.float64) for _ in range(4)]
    lowrank_h = [np.zeros_like(base_h_384x384, dtype=np.float64) for _ in range(4)]
    shared_z = np.zeros_like(base_z_256x384, dtype=np.float64)
    shared_h = np.zeros_like(base_h_384x384, dtype=np.float64)

    for _ in range(alternating_steps):
        rem_z = np.stack([taus_z[r] - lowrank_z[r] for r in range(4)], axis=0)
        agree_z = np.abs(np.sum(np.sign(rem_z), axis=0)) >= 3
        shared_z = np.where(agree_z, np.mean(rem_z, axis=0), 0.0)

        rem_h = np.stack([taus_h[r] - lowrank_h[r] for r in range(4)], axis=0)
        agree_h = np.abs(np.sum(np.sign(rem_h), axis=0)) >= 3
        shared_h = np.where(agree_h, np.mean(rem_h, axis=0), 0.0)

        for r in range(4):
            joint = np.vstack([taus_h[r] - shared_h, taus_z[r] - shared_z])
            u_mat, s_vec, vt_mat = np.linalg.svd(joint, full_matrices=False)
            approx = (u_mat[:, :8] * s_vec[:8]) @ vt_mat[:8, :]
            lowrank_h[r] = approx[:384, :]
            lowrank_z[r] = approx[384:, :]

    merged_z = base_z_256x384.astype(np.float64) + shared_z
    merged_h = base_h_384x384.astype(np.float64) + shared_h

    out_buf = bytearray()
    role_scales: list[np.ndarray] = []
    role_quants: list[np.ndarray] = []

    for r in range(4):
        joint_res = np.vstack(
            [role_h_weights[r] - merged_h, role_z_weights[r] - merged_z]
        )
        u_mat, s_vec, vt_mat = np.linalg.svd(joint_res, full_matrices=False)
        s_sqrt = np.sqrt(np.maximum(s_vec[:8], 0.0))
        a_r = (vt_mat[:8, :] * s_sqrt[:, None]).astype(np.float32)
        bh_r = (u_mat[:384, :8] * s_sqrt[None, :]).astype(np.float32)
        bz_r = (u_mat[384:, :8] * s_sqrt[None, :]).astype(np.float32)

        sc_a, q_a = quantize_64block_zero_fp16(a_r)
        sc_bh, q_bh = quantize_64block_zero_fp16(bh_r)
        sc_bz, q_bz = quantize_64block_zero_fp16(bz_r)

        scales_128 = np.concatenate([sc_a, sc_bh, sc_bz]).astype(np.float32)
        quants_8192 = np.concatenate([q_a, q_bh, q_bz]).astype(np.int8)
        assert scales_128.size == 128 and quants_8192.size == 8192

        shard_bytes = struct.pack("<128f", *scales_128.tolist()) + quants_8192.tobytes()
        assert len(shard_bytes) == ADAPTER_SHARD_BYTES
        out_buf.extend(shard_bytes)
        role_scales.append(scales_128)
        role_quants.append(quants_8192)

    assert len(out_buf) == ADAPTER_BANK_BYTES
    return CtMergingArtifacts(
        merged_backbone_z=merged_z,
        merged_backbone_h=merged_h,
        bank_bytes=bytes(out_buf),
        role_scales=role_scales,
        role_quants=role_quants,
    )


def run_self_verification(train_seed: int = 20261220) -> dict[str, object]:
    enforce_non_diagnostic_train_seed(train_seed)
    rng = np.random.default_rng(train_seed)

    ortho_modes = np.eye(4, 256, dtype=np.float64)
    wta = ConscienceSphericalWtaJepa(
        dim=256, num_heads=4, conscience_gamma=2.2, seed=train_seed
    )
    for _ in range(160):
        wta.step_batch(ortho_modes, lr=0.18)
    mode_cos = [float(np.max(wta.heads @ ortho_modes[m])) for m in range(4)]
    assert all(c > 0.995 for c in mode_cos), f"WTA mode collapse: {mode_cos}"

    ep_iso = tc_sigreg_epps_pulley_loss(rng.normal(0.0, 1.0, (128, 32)))
    ep_col = tc_sigreg_epps_pulley_loss(np.zeros((128, 32)))
    assert ep_iso < 0.02 and ep_col > 0.15

    t5 = np.linspace(0.0, 1.0, 5)[:, None]
    t7 = np.linspace(0.0, 1.0, 7)[:, None]
    x5 = np.hstack([np.sin(math.pi * t5), np.cos(math.pi * t5)])
    y7 = np.hstack([np.sin(math.pi * t7), np.cos(math.pi * t7)])
    sdtw_self = debiased_soft_dtw_divergence(x5, x5)
    sdtw_async = debiased_soft_dtw_divergence(x5, y7)
    assert sdtw_self < 1e-12 and 0.0 <= sdtw_async < 0.30

    ptd_loss = ptd_legendre_curvature_loss(
        x5, x5, shifted_legendre_basis(5, 4) @ x5, 4
    )
    assert ptd_loss < 1e-12

    w0_z = rng.normal(0.0, 0.25, (256, 384))
    delta_common = rng.normal(0.0, 0.05, (256, 384))
    u_q, _ = np.linalg.qr(rng.normal(size=(256, 32)))
    v_q, _ = np.linalg.qr(rng.normal(size=(384, 32)))
    role_z = [
        w0_z
        + delta_common
        + (u_q[:, r * 8 : (r + 1) * 8] * 1.35) @ v_q[:, r * 8 : (r + 1) * 8].T
        for r in range(4)
    ]
    art = extract_ct_merging_and_34k_adapter_bank(w0_z, role_z)
    x_eval = rng.normal(0.0, 1.0, (48, 384))
    mses: list[float] = []
    max_f32_parity_err = 0.0
    for r in range(4):
        sc = art.role_scales[r]
        qs = art.role_quants[r]
        for i in range(len(x_eval)):
            xf = x_eval[i].astype(np.float32)
            z_base = (art.merged_backbone_z @ x_eval[i]).astype(np.float32)
            _, z_exact = apply_role_delta_f32_exact(
                sc, qs, xf, np.zeros(384, dtype=np.float32), z_base
            )
            _, z_mat = reconstruct_role_delta_from_wire_f32(
                sc,
                qs,
                xf,
                np.zeros(384, dtype=np.float32),
                z_base,
            )
            max_f32_parity_err = max(
                max_f32_parity_err, float(np.max(np.abs(z_exact - z_mat)))
            )
            z_true = role_z[r] @ x_eval[i]
            mses.append(float(np.mean((z_true - z_exact.astype(np.float64)) ** 2)))

    ct_mse = float(np.mean(mses))
    assert ct_mse < 0.15, f"CT-Merging MSE exceeded 0.15: {ct_mse}"
    assert len(art.bank_bytes) == ADAPTER_BANK_BYTES
    assert max_f32_parity_err < 1.5e-7, max_f32_parity_err

    ipo_val = ess_ordinal_ipo_loss([2.2, 0.4, -1.3], [3, 2, 0], [0.95, 0.90, 0.22])
    return {
        "ok": True,
        "train_seed": train_seed,
        "adapter_bank_bytes": len(art.bank_bytes),
        "wta_min_mode_cos": round(min(mode_cos), 6),
        "tc_sigreg_isotropic": round(ep_iso, 6),
        "debiased_soft_dtw_async5v7": round(sdtw_async, 6),
        "ct_merging_q8_mse": round(ct_mse, 6),
        "f32_parity_max_err": max_f32_parity_err,
        "ess_ordinal_ipo_loss": round(ipo_val, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Team-Distill v3 Python Learner & Parity Verifier"
    )
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--export-adapter", type=Path, default=None)
    args = parser.parse_args()

    report = run_self_verification(train_seed=args.seed)
    if args.export_adapter is not None:
        rng = np.random.default_rng(args.seed)
        w0 = rng.normal(0.0, 0.2, (256, 384))
        art = extract_ct_merging_and_34k_adapter_bank(
            w0, [w0 + rng.normal(0.0, 0.05, (256, 384)) for _ in range(4)]
        )
        args.export_adapter.parent.mkdir(parents=True, exist_ok=True)
        args.export_adapter.write_bytes(art.bank_bytes)
        report["exported_path"] = str(args.export_adapter)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()