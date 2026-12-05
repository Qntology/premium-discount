"""Shared self-distillation trainer for `gemma_dense_patch_head` (Option B dense patch head).

Implements all Doc 3/4/5 requirements cleanly:
- Unit-RMS Q8_0 GDG2 decoding + GDR1 crop/hard-negative targets + GDT1 role-isolated phrase banks
- Masked Partial DWConv3x3 (`groups=in_dim`) preventing 5/9 checkerboard attenuation & closed-cell bleed
- Option B manifold isolation (`ctx_proj(g_raw.detach())`)
- Offline VHA (`h_q_phys=2, h_kv=2 -> h_v=4, hd=192`, KV-group-major) applied to BOTH `u_pool` and
  `v_patch` with thin QR-SVD Weyl clipping (`delta=0.15`), absorbed in FP64 into `heads.rs` keys
- 2-stage 5-term curriculum: global KD, provenance-masked Gram KD, Gumbel surprisal, crop/NegKind
  sibling margin, and single-pass `N=356` FlashMask-3 1-Way checkerboard consistency
- Post-merge `NormWatchdog` calibration (`watchdog_bounds`), zero-FP16 check, atomic safetensors export
- Rule 7 guard: rejects holdout seed 20261126 unless `--release-seal` is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from shard_io import Gdg2Record, Gdr1Record, Gdt1Entry, read_gdg2, read_gdr1, read_gdt1
from vha_flashmask import (
    DEFAULT_DEV_SEED,
    HOLDOUT_SEED,
    VhaReparamAdapter,
    assert_no_fp16_tensors,
    build_single_pass_consistency_4vec,
    fourvec_to_dense_bool_mask,
    verify_seed_allowed,
)


def masked_partial_dwconv3x3_torch(
    x_grid: torch.Tensor,
    mask_grid: torch.Tensor,
    dw_weight: torch.Tensor,
    dw_bias: torch.Tensor,
) -> torch.Tensor:
    """Differentiable GPU/CPU equivalent of `premium_discount_distill::math::masked_partial_dwconv3x3`.

    - `x_grid`: `[B, gh, gw, C]` F32
    - `mask_grid`: `[B, gh, gw]` F32 (`1.0` open, `0.0` closed)
    - `dw_weight`: `[9, C]`, `dw_bias`: `[C]`
    """
    b, gh, gw, c = x_grid.shape
    x_nchw = x_grid.permute(0, 3, 1, 2).contiguous()
    m_n1hw = mask_grid.unsqueeze(1).to(x_grid.dtype)
    w_conv = dw_weight.t().reshape(c, 1, 3, 3).contiguous()
    num = F.conv2d(x_nchw * m_n1hw, w_conv, bias=None, padding=1, groups=c)
    ones = torch.ones((1, 1, 3, 3), dtype=x_grid.dtype, device=x_grid.device)
    n_p = F.conv2d(m_n1hw, ones, bias=None, padding=1).clamp(min=1.0)
    out = num * (9.0 / n_p) + dw_bias.view(1, c, 1, 1)
    out = out * m_n1hw
    return out.permute(0, 2, 3, 1).contiguous()


def rms_norm_f32_torch(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.float()
    return y


class GemmaDensePatchHeadTorch(nn.Module):
    """Exact PyTorch mirror of `premium-discount-distill/src/heads.rs::GemmaDensePatchHead` + offline VHA."""

    def __init__(
        self,
        in_dim: int = 768,
        out_dim: int = 768,
        num_heads: int = 4,
        mlp_hidden: int = 2304,
        use_vha: bool = True,
        vha_delta: float = 0.15,
    ) -> None:
        super().__init__()
        if num_heads <= 0 or in_dim % num_heads != 0 or num_heads % 2 != 0:
            raise ValueError(f"in_dim={in_dim}, num_heads={num_heads} incompatible with h_kv=2 VHA")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.mlp_hidden = mlp_hidden
        self.use_vha = use_vha
        self.hd = in_dim // num_heads
        self.h_kv = 2
        self.h_q_phys = num_heads // self.h_kv

        self.tap_norm_w = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
        dw_init = torch.zeros(9, in_dim, dtype=torch.float32)
        dw_init[4, :] = 0.2
        self.dw_weight = nn.Parameter(dw_init)
        self.dw_bias = nn.Parameter(torch.zeros(in_dim, dtype=torch.float32))
        self.local_gate = nn.Parameter(torch.zeros(in_dim, dtype=torch.float32))

        if use_vha:
            kv_dim = self.h_kv * self.hd
            self.v_proj_phys = nn.Linear(in_dim, kv_dim, bias=True)
            self.k_proj_phys = nn.Linear(in_dim, kv_dim, bias=True)
            self.q_probe_phys = nn.Parameter(torch.randn(self.h_q_phys, self.hd) * (1.0 / math.sqrt(self.hd)))
            self.vha = VhaReparamAdapter(
                h_q_phys=self.h_q_phys,
                h_kv=self.h_kv,
                head_dim=self.hd,
                post_rank=max(1, self.h_q_phys // 2),
                delta=vha_delta,
            )
        else:
            self.v_proj = nn.Linear(in_dim, in_dim, bias=True)
            self.k_proj = nn.Linear(in_dim, in_dim, bias=True)
            self.q_probe = nn.Parameter(torch.randn(num_heads, self.hd) * (1.0 / math.sqrt(self.hd)))
            self.vha = None

        self.out_proj = nn.Linear(in_dim, out_dim, bias=True)
        self.ctx_proj = nn.Linear(out_dim, out_dim, bias=False)
        self.mlp_fc1 = nn.Linear(out_dim, mlp_hidden, bias=True)
        self.mlp_fc2 = nn.Linear(mlp_hidden, out_dim, bias=True)

        # Conservative initialization keeping early Euclidean norms well inside NormWatchdog bounds.
        nn.init.normal_(self.out_proj.weight, std=0.04)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.ctx_proj.weight, std=0.02)
        nn.init.normal_(self.mlp_fc1.weight, std=0.03)
        nn.init.zeros_(self.mlp_fc1.bias)
        nn.init.normal_(self.mlp_fc2.weight, std=0.02)
        nn.init.zeros_(self.mlp_fc2.bias)

    def _effective_kv_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expands GQA-2 physical KV weights `[h_kv * hd, in_dim]` -> `[num_heads * hd, in_dim]` (KV-group-major)."""
        kw = self.k_proj_phys.weight.reshape(self.h_kv, self.hd, self.in_dim)
        kb = self.k_proj_phys.bias.reshape(self.h_kv, self.hd)
        vw = self.v_proj_phys.weight.reshape(self.h_kv, self.hd, self.in_dim)
        vb = self.v_proj_phys.bias.reshape(self.h_kv, self.hd)
        kw_exp = kw.repeat_interleave(self.h_q_phys, dim=0).reshape(self.in_dim, self.in_dim)
        kb_exp = kb.repeat_interleave(self.h_q_phys, dim=0).reshape(self.in_dim)
        vw_exp = vw.repeat_interleave(self.h_q_phys, dim=0).reshape(self.in_dim, self.in_dim)
        vb_exp = vb.repeat_interleave(self.h_q_phys, dim=0).reshape(self.in_dim)
        return kw_exp, kb_exp, vw_exp, vb_exp

    def forward(
        self,
        h_tap: torch.Tensor,
        grid: Tuple[int, int],
        open_cells: Optional[Sequence[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluates `[gh * gw, in_dim]` with optional sparse `open_cells` matching `heads.rs::forward_masked`."""
        gh, gw = grid
        cells = gh * gw
        if h_tap.shape != (cells, self.in_dim):
            raise ValueError(f"expected ({cells}, {self.in_dim}), got {tuple(h_tap.shape)}")
        h_norm = rms_norm_f32_torch(h_tap, self.tap_norm_w)

        mask = torch.zeros((cells,), dtype=torch.float32, device=h_tap.device)
        if not open_cells:
            mask.fill_(1.0)
            open_idx = torch.arange(cells, dtype=torch.long, device=h_tap.device)
        else:
            open_idx = torch.tensor(list(open_cells), dtype=torch.long, device=h_tap.device)
            mask[open_idx] = 1.0

        dw = masked_partial_dwconv3x3_torch(
            h_norm.view(1, gh, gw, self.in_dim),
            mask.view(1, gh, gw),
            self.dw_weight,
            self.dw_bias,
        ).view(cells, self.in_dim)
        x_local = h_norm + dw * torch.sigmoid(self.local_gate)
        x_open = x_local.index_select(0, open_idx)
        m = x_open.shape[0]

        if self.use_vha and self.vha is not None:
            kw_exp, kb_exp, vw_exp, vb_exp = self._effective_kv_weights()
            v = F.linear(x_open, vw_exp, vb_exp)
            k = F.linear(x_open, kw_exp, kb_exp).view(m, self.num_heads, self.hd)
            q_virt = self.vha.expand_query_before_norm(self.q_probe_phys)  # [nh, hd]
        else:
            v = self.v_proj(x_open)
            k = self.k_proj(x_open).view(m, self.num_heads, self.hd)
            q_virt = self.q_probe

        k_t = k.transpose(0, 1)  # [nh, m, hd]
        v_h = v.view(m, self.num_heads, self.hd).transpose(0, 1)  # [nh, m, hd]
        scores = torch.matmul(q_virt.unsqueeze(1), k_t.transpose(1, 2)) / math.sqrt(float(self.hd))  # [nh, 1, m]
        attn = F.softmax(scores, dim=-1)
        u_pool_h = torch.matmul(attn, v_h).squeeze(1)  # [nh, hd]

        if self.use_vha and self.vha is not None:
            # Apply identical Postmix to BOTH u_pool and v_patch so shared out_proj stays algebraically exact.
            u_pool_mixed = self.vha.mix_heads(u_pool_h).reshape(1, self.in_dim)
            v_patch_h = v.view(m, self.num_heads, self.hd)
            v_patch_mixed = self.vha.mix_heads(v_patch_h).reshape(m, self.in_dim)
        else:
            u_pool_mixed = u_pool_h.reshape(1, self.in_dim)
            v_patch_mixed = v

        g_raw = self.out_proj(u_pool_mixed)  # [1, out_dim]
        v_patch = self.out_proj(v_patch_mixed)  # [m, out_dim]

        # Mandatory Option B unidirectional context isolation (`stop_grad(g_raw)`)
        ctx = self.ctx_proj(g_raw.detach())  # [1, out_dim]
        patch_in = v_patch + ctx
        mlp_h = F.gelu(self.mlp_fc1(patch_in), approximate="tanh")
        patch_raw = patch_in + self.mlp_fc2(mlp_h)

        pooled_unit = F.normalize(g_raw.squeeze(0).double(), p=2, dim=-1).float()
        patch_units = F.normalize(patch_raw.double(), p=2, dim=-1).float()
        probe_weights = attn.squeeze(1).mean(dim=0)

        return {
            "patch_raw": patch_raw,
            "g_raw": g_raw.squeeze(0),
            "patch_embeds": patch_units,
            "pooled_768": pooled_unit,
            "probe_weights": probe_weights,
            "open_indices": open_idx,
        }

    @torch.no_grad()
    def export_merged_state_dict(
        self,
        watchdog_bounds: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exports merged F32 checkpoint matching `heads.rs::GemmaDensePatchHead::from_vb` (zero F16)."""
        if self.use_vha and self.vha is not None:
            q_abs, _ = self.vha.merge_q_weight_out_in(
                self.q_probe_phys.unsqueeze(-1).reshape(self.h_q_phys * self.hd, 1),
                None,
            )
            q_probe_export = q_abs.reshape(self.num_heads, self.hd)
            kw_exp, kb_exp, vw_exp, vb_exp = self._effective_kv_weights()
            out_w_export = self.vha.absorb_o_weight_out_in(self.out_proj.weight)
        else:
            q_probe_export = self.q_probe.detach()
            kw_exp, kb_exp = self.k_proj.weight.detach(), self.k_proj.bias.detach()
            vw_exp, vb_exp = self.v_proj.weight.detach(), self.v_proj.bias.detach()
            out_w_export = self.out_proj.weight.detach()

        sd = {
            "tap_norm.weight": self.tap_norm_w.detach().cpu().float().contiguous(),
            "dw_conv.weight": self.dw_weight.detach().cpu().float().contiguous(),
            "dw_conv.bias": self.dw_bias.detach().cpu().float().contiguous(),
            "local_gate": self.local_gate.detach().cpu().float().contiguous(),
            "map.v_proj.weight": vw_exp.detach().cpu().float().contiguous(),
            "map.v_proj.bias": vb_exp.detach().cpu().float().contiguous(),
            "map.k_proj.weight": kw_exp.detach().cpu().float().contiguous(),
            "map.k_proj.bias": kb_exp.detach().cpu().float().contiguous(),
            "map.q_probe": q_probe_export.detach().cpu().float().contiguous(),
            "map.out_proj.weight": out_w_export.detach().cpu().float().contiguous(),
            "map.out_proj.bias": self.out_proj.bias.detach().cpu().float().contiguous(),
            "ctx_proj.weight": self.ctx_proj.weight.detach().cpu().float().contiguous(),
            "mlp.fc1.weight": self.mlp_fc1.weight.detach().cpu().float().contiguous(),
            "mlp.fc1.bias": self.mlp_fc1.bias.detach().cpu().float().contiguous(),
            "mlp.fc2.weight": self.mlp_fc2.weight.detach().cpu().float().contiguous(),
            "mlp.fc2.bias": self.mlp_fc2.bias.detach().cpu().float().contiguous(),
        }
        if watchdog_bounds is not None:
            sd["watchdog_bounds"] = torch.tensor(
                [float(watchdog_bounds[0]), float(watchdog_bounds[1])],
                dtype=torch.float32,
            )
        assert_no_fp16_tensors(sd)
        return sd


def _bbox_patch_indices(
    bbox_px: Tuple[int, int, int, int],
    orig_w: int,
    orig_h: int,
    gh: int,
    gw: int,
) -> List[int]:
    x0, y0, bw, bh = bbox_px
    ow = max(1, orig_w)
    oh = max(1, orig_h)
    x1 = min(ow, x0 + max(1, bw))
    y1 = min(oh, y0 + max(1, bh))
    c0 = max(0, min(gw - 1, int(x0 * gw // ow)))
    c1 = max(c0 + 1, min(gw, int((x1 * gw + ow - 1) // ow)))
    r0 = max(0, min(gh - 1, int(y0 * gh // oh)))
    r1 = max(r0 + 1, min(gh, int((y1 * gh + oh - 1) // oh)))
    return [r * gw + c for r in range(r0, r1) for c in range(c0, c1)]


def _compute_teacher_gram_and_prov(
    h_tap_t: torch.Tensor,
    verdict_arr: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes normalized patch feature Gram target and binary provenance mask `m_p^prov`."""
    # LegibilityVerdict: Blank=2 (`legibility_verdict != 2`) + raw amplitude fallback > 1e-4
    with torch.no_grad():
        norms = h_tap_t.pow(2).mean(dim=-1).sqrt()
        fg = (norms > 1e-4) & (torch.from_numpy(verdict_arr != 2).to(h_tap_t.device))
        if int(fg.sum().item()) == 0:
            fg = norms > 0
        if int(fg.sum().item()) == 0:
            fg = torch.ones_like(norms, dtype=torch.bool)
        z_t = F.normalize(h_tap_t, p=2, dim=-1, eps=1e-6)
        gram_t = z_t @ z_t.t()
    return gram_t, fg.float()


def train_gemma_dense(
    shards_dir: Path,
    out_path: Path,
    seed: int = DEFAULT_DEV_SEED,
    release_seal: bool = False,
    steps: int = 240,
    lr: float = 3e-4,
    use_vha: bool = True,
    emit_ref: Optional[Path] = None,
) -> Dict[str, float]:
    verify_seed_allowed(seed, release_seal)
    torch.manual_seed(seed)
    np.random.seed(seed)

    gdg2_paths = sorted(shards_dir.glob("*.gdg2"))
    gdr1_paths = sorted(shards_dir.glob("*.gdr1"))
    gdt1_paths = sorted(shards_dir.glob("*.gdt1"))
    if not gdg2_paths or not gdt1_paths:
        raise FileNotFoundError(f"missing GDG2 or GDT1 shards in {shards_dir}")

    gdg2_recs: List[Gdg2Record] = [read_gdg2(p) for p in gdg2_paths]
    gdr1_map: Dict[int, Gdr1Record] = {}
    for p in gdr1_paths:
        r = read_gdr1(p)
        gdr1_map[r.doc_id_hash] = r
    dim, gdt_entries = read_gdt1(gdt1_paths[0])

    # Pre-verify unit global/crop norms & zero-F16 integrity
    for rec in gdg2_recs:
        yg = rec.decode_y_global_f32()
        yn = float(np.linalg.norm(yg.astype(np.float64)))
        if not np.isfinite(yn) or abs(yn - 1.0) > 1e-4:
            raise ValueError(f"invalid GDG2 y_global norm {yn}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    phrase_mat = torch.from_numpy(np.stack([e.vec_f32 for e in gdt_entries], axis=0)).to(device)  # [K, 768]
    phrase_mat = F.normalize(phrase_mat, p=2, dim=-1, eps=1e-6)
    cohesion = float(np.mean([e.bank_cohesion_f32 for e in gdt_entries]))

    model = GemmaDensePatchHeadTorch(in_dim=dim, out_dim=dim, num_heads=4, mlp_hidden=2304, use_vha=use_vha).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    # Pre-decode shards once into host tensors cleanly
    cached_docs = []
    for rec in gdg2_recs:
        h_tap = torch.from_numpy(rec.decode_h_tap()).to(device)
        y_glob = torch.from_numpy(rec.decode_y_global_f32()).to(device)
        gram_t, fg_mask = _compute_teacher_gram_and_prov(h_tap, rec.legibility_verdict)
        crops = []
        if rec.doc_id_hash in gdr1_map:
            for c in gdr1_map[rec.doc_id_hash].crops:
                patch_ids = _bbox_patch_indices(c.bbox_px, rec.orig_w, rec.orig_h, rec.grid_h, rec.grid_w)
                yc = torch.from_numpy(c.decode_y_crop_f32()).to(device)
                crops.append((patch_ids, yc, int(c.pos_phrase_id), list(c.hard_neg_phrase_ids)))
        cached_docs.append((rec, h_tap, y_glob, gram_t, fg_mask, crops))

    # Build FlashMask-3 single-pass 1-Way checkerboard mask sanity reference (for stage-2 sparse consistency)
    tau0 = math.log(40.0)
    warmup_steps = max(1, int(0.30 * steps))
    last_loss = 0.0
    rng = np.random.default_rng(seed)

    model.train()
    for step in range(steps):
        doc_idx = int(rng.integers(0, len(cached_docs)))
        rec, h_tap, y_glob, gram_t, fg_mask, crops = cached_docs[doc_idx]
        gh, gw = rec.grid_h, rec.grid_w

        out_full = model(h_tap, (gh, gw), None)
        loss_global = 1.0 - (out_full["pooled_768"] * y_glob).sum()

        # Term 2: Foreground provenance-masked Gram distillation
        m_pair = torch.outer(fg_mask, fg_mask)
        pair_den = m_pair.sum().clamp(min=1.0)
        gram_s = out_full["patch_embeds"] @ out_full["patch_embeds"].t()
        loss_gram = (m_pair * (gram_s - gram_t).pow(2)).sum() / pair_den

        # Term 3: Foreground global MAP/target alignment weighted by probe attention on open foreground
        fg_sum = fg_mask.sum().clamp(min=1.0)
        fg_weights = (out_full["probe_weights"] * fg_mask) / ((out_full["probe_weights"] * fg_mask).sum().clamp(min=1e-6))
        fg_repr = F.normalize((fg_weights.unsqueeze(1) * out_full["patch_embeds"]).sum(dim=0), p=2, dim=-1)
        loss_fg = 1.0 - (fg_repr * y_glob).sum()

        loss = loss_global + 0.5 * loss_fg + 0.25 * loss_gram

        if step >= warmup_steps:
            # Term 4: Non-blank Gumbel surprisal over GDT1 bank + GDR1 crop/NegKind contrastive margin
            logits_fg = (out_full["patch_embeds"] @ phrase_mat.t()) * 8.5  # [N, K]
            if crops:
                crop_losses = []
                for patch_ids, yc, pos_id, neg_ids in crops:
                    c_mean = F.normalize(out_full["patch_embeds"][patch_ids].mean(dim=0), p=2, dim=-1)
                    l_crop = 1.0 - (c_mean * yc).sum()
                    if 0 <= pos_id < phrase_mat.shape[0]:
                        sim_pos = (c_mean * phrase_mat[pos_id]).sum()
                        valid_negs = [nid for nid in neg_ids if 0 <= nid < phrase_mat.shape[0] and nid != pos_id]
                        if valid_negs:
                            sim_negs = torch.mv(phrase_mat[valid_negs], c_mean)
                            margin_loss = F.relu(0.15 - (sim_pos - sim_negs)).mean()
                            l_crop = l_crop + 0.5 * margin_loss
                    crop_losses.append(l_crop)
                loss = loss + torch.stack(crop_losses).mean()
            else:
                # Self-consistent Gumbel log-sum-exp regularizer on foreground bank similarity
                fg_rows = logits_fg[fg_mask > 0.5]
                if fg_rows.numel() > 0:
                    k_eff = 1.0 + max(0, phrase_mat.shape[0] - 1) * max(0.10, 1.0 - cohesion)
                    pen = math.sqrt(2.0 * math.log(max(2.0, k_eff)))
                    surprisal = torch.logsumexp(fg_rows / math.sqrt(tau0), dim=-1).mean() - pen * 0.1
                    loss = loss + 0.05 * surprisal.abs()

            # Term 5: Single-pass Checkerboard sparse vs CanonicalFull patch consistency (1-Way)
            checker = [r * gw + c for r in range(gh) for c in range(gw) if (r + c) % 2 == 0]
            if len(checker) >= 2 and gh * gw >= 4:
                # Verify single-pass FlashMask-3 mask layout consistency when shape matches 216
                if gh * gw == 216:
                    lts, lte, uts, ute = build_single_pass_consistency_4vec(216, min(108, len(checker)), min(32, gh * gw - len(checker)))
                    assert fourvec_to_dense_bool_mask(lts, lte, uts, ute)[0, 0]
                out_sparse = model(h_tap, (gh, gw), checker)
                idx_t = out_sparse["open_indices"]
                loss_cons = F.mse_loss(out_sparse["patch_embeds"], out_full["patch_embeds"].index_select(0, idx_t).detach())
                loss = loss + 0.5 * loss_cons

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if model.vha is not None:
            model.vha.clip_postmix_spectrum_()
        sched.step()
        last_loss = float(loss.item())

    # Calibrate Euclidean NormWatchdog cleanly over unnormalized outputs before unit_64
    model.eval()
    raw_norms: List[float] = []
    with torch.no_grad():
        for rec, h_tap, _, _, _, _ in cached_docs:
            out_eval = model(h_tap, (rec.grid_h, rec.grid_w), None)
            raw_norms.append(float(torch.linalg.vector_norm(out_eval["g_raw"].double()).item()))
            p_norms = torch.linalg.vector_norm(out_eval["patch_raw"].double(), dim=-1)
            raw_norms.extend(float(v) for v in p_norms.tolist())

    min_raw = min(raw_norms) if raw_norms else 1e-2
    max_raw = max(raw_norms) if raw_norms else 10.0
    wd_min = max(1e-4, min(0.05, min_raw * 0.20))
    wd_max = max(25.0, max_raw * 4.0)

    merged_sd = model.export_merged_state_dict(watchdog_bounds=(wd_min, wd_max))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(merged_sd, str(tmp), metadata={"format": "gemma_dense_patch_head_v1", "space_id": "gemma2-distill-768-v1"})
    os.replace(tmp, out_path)

    # Verify algebraic equivalence between unmerged VHA model and merged state_dict BEFORE returning
    rec0, h_tap0, _, _, _, _ = cached_docs[0]
    with torch.no_grad():
        unmerged_out = model(h_tap0, (rec0.grid_h, rec0.grid_w), None)
    merged_model = GemmaDensePatchHeadTorch(in_dim=dim, out_dim=dim, num_heads=4, mlp_hidden=2304, use_vha=False).to(device)
    merged_model.eval()
    with torch.no_grad():
        merged_model.tap_norm_w.copy_(merged_sd["tap_norm.weight"].to(device))
        merged_model.dw_weight.copy_(merged_sd["dw_conv.weight"].to(device))
        merged_model.dw_bias.copy_(merged_sd["dw_conv.bias"].to(device))
        merged_model.local_gate.copy_(merged_sd["local_gate"].to(device))
        merged_model.v_proj.weight.copy_(merged_sd["map.v_proj.weight"].to(device))
        merged_model.v_proj.bias.copy_(merged_sd["map.v_proj.bias"].to(device))
        merged_model.k_proj.weight.copy_(merged_sd["map.k_proj.weight"].to(device))
        merged_model.k_proj.bias.copy_(merged_sd["map.k_proj.bias"].to(device))
        merged_model.q_probe.copy_(merged_sd["map.q_probe"].to(device))
        merged_model.out_proj.weight.copy_(merged_sd["map.out_proj.weight"].to(device))
        merged_model.out_proj.bias.copy_(merged_sd["map.out_proj.bias"].to(device))
        merged_model.ctx_proj.weight.copy_(merged_sd["ctx_proj.weight"].to(device))
        merged_model.mlp_fc1.weight.copy_(merged_sd["mlp.fc1.weight"].to(device))
        merged_model.mlp_fc1.bias.copy_(merged_sd["mlp.fc1.bias"].to(device))
        merged_model.mlp_fc2.weight.copy_(merged_sd["mlp.fc2.weight"].to(device))
        merged_model.mlp_fc2.bias.copy_(merged_sd["mlp.fc2.bias"].to(device))
        merged_out = merged_model(h_tap0, (rec0.grid_h, rec0.grid_w), None)

    cos_pool = float(F.cosine_similarity(unmerged_out["pooled_768"].unsqueeze(0), merged_out["pooled_768"].unsqueeze(0)).item())
    cos_patch = float(F.cosine_similarity(unmerged_out["patch_embeds"], merged_out["patch_embeds"]).min().item())
    err_pool = float((unmerged_out["pooled_768"] - merged_out["pooled_768"]).abs().max().item())
    err_patch = float((unmerged_out["patch_embeds"] - merged_out["patch_embeds"]).abs().max().item())
    if cos_pool < 0.99999 or cos_patch < 0.99999:
        raise RuntimeError(f"VHA absorption fidelity failed: cos_pool={cos_pool}, cos_patch={cos_patch}")

    if emit_ref is not None:
        emit_ref.parent.mkdir(parents=True, exist_ok=True)
        ref = {
            "grid": [rec0.grid_h, rec0.grid_w],
            "h_tap": h_tap0.cpu().numpy().tolist(),
            "pooled_768": merged_out["pooled_768"].cpu().numpy().tolist(),
            "patch_embeds": merged_out["patch_embeds"].cpu().numpy().tolist(),
        }
        emit_ref.write_text(json.dumps(ref), encoding="utf-8")

    return {
        "final_loss": last_loss,
        "cos_pool": cos_pool,
        "cos_patch_min": cos_patch,
        "err_pool": err_pool,
        "err_patch": err_patch,
        "wd_min": wd_min,
        "wd_max": wd_max,
        "param_count": float(sum(t.numel() for k, t in merged_sd.items() if k != "watchdog_bounds")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train gemma_dense_patch_head from GDG2/GDR1/GDT1 shards")
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-vha", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("gemma_dense_patch_head.safetensors"))
    ap.add_argument("--emit-ref", type=Path, default=None)
    args = ap.parse_args()

    stats = train_gemma_dense(
        shards_dir=args.shards_dir,
        out_path=args.out,
        seed=args.seed,
        release_seal=args.release_seal,
        steps=args.steps,
        lr=args.lr,
        use_vha=not args.no_vha,
        emit_ref=args.emit_ref,
    )
    print(f"[gemma_dense_patch_head] trained -> {args.out} stats={json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
