#!/usr/bin/env python3
"""Stanza Synthetic Distillation pipeline for StaticNmsEncoder + PackedSyntaxHead (Q8_0, safetensors)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from snms_shard_io import Snms1Record, Snms1SpanTarget, read_snms1, unit_64_np, write_snms1

PACKED_OUT_DIM = 832
SEM_DIM = 256
POLAR_DIM = 16
CLAUSE_DIM = 16
BIAFFINE_RANK = 64
REL_BIAS_WINDOW = 16
NUM_DEPREL = 8
QK8_0 = 32
Q8_BLOCK_BYTES = 34
HOLDOUT_FORBIDDEN_SEED = 20261126

# Rule 4: Zero-digit government ID redaction replacements.
_RE_RRN = re.compile(r"\b\d{6}-?[1-4]\d{6}\b")
_RE_MYNUMBER = re.compile(r"(?:マイナンバー|個人番号|mynumber)[^\d\n]{0,12}\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b", re.IGNORECASE)
_RE_AADHAAR = re.compile(r"(?:aadhaar|आधार|uidai)[^\d\n]{0,12}\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b", re.IGNORECASE)
_RE_12DIGIT_FALLBACK = re.compile(r"\b\d{4}[-\s]\d{4}[-\s]\d{4}\b")


def redact_gov_ids(text: str) -> str:
    """Rule 4: Zero-digit redaction for Korean RRN, Japanese MyNumber, and Indian Aadhaar."""
    out = _RE_RRN.sub("[RRN_REDACTED]", text)
    out = _RE_MYNUMBER.sub("[MYNUMBER_REDACTED]", out)
    out = _RE_AADHAAR.sub("[AADHAAR_REDACTED]", out)
    out = _RE_12DIGIT_FALLBACK.sub("[MYNUMBER_REDACTED]", out)
    return out


def enforce_split_guard(split: str, seed: int, release_seal: bool) -> None:
    """Rule 7: Holdout split & release seed `20261126` require explicit `--release-seal`."""
    if not release_seal and (split.lower() == "holdout" or seed == HOLDOUT_FORBIDDEN_SEED):
        raise SystemExit(
            f"BLOCKED by Rule 7: split={split!r}, seed={seed} cannot be run without --release-seal"
        )


def surgery_fragment_tree(heads: Sequence[int], deprels: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Fixes multi-root / disconnected fragments / self-loops into a valid single-root tree (1-based)."""
    n = len(heads)
    if n == 0:
        return [], []
    h = [int(x) for x in heads]
    d = [int(x) for x in deprels]
    for i in range(n):
        if h[i] == i + 1 or h[i] < 0 or h[i] > n:
            h[i] = 0
    roots = [i for i in range(n) if h[i] == 0]
    if not roots:
        h[0] = 0
        primary_root = 0
    else:
        primary_root = roots[0]
        for r in roots[1:]:
            h[r] = primary_root + 1
    # Break any remaining directed cycles by attaching back-edge to primary_root + 1.
    for i in range(n):
        seen = set()
        cur = i + 1
        while cur != 0:
            if cur in seen:
                h[cur - 1] = primary_root + 1
                break
            seen.add(cur)
            cur = h[cur - 1]
    return h, d


def abtt_unscaled_pca_256(x: np.ndarray, n_components: int = 256, drop_top_k: int = 2) -> np.ndarray:
    """All-But-The-Top centering + top-k dominant direction removal + unscaled PCA projection."""
    arr = np.asarray(x, dtype=np.float64)
    mean = arr.mean(axis=0, keepdims=True)
    xc = arr - mean
    _u, _s, vt = np.linalg.svd(xc, full_matrices=False)
    if drop_top_k > 0 and vt.shape[0] > drop_top_k:
        dom = vt[:drop_top_k]
        xc = xc - (xc @ dom.T) @ dom
    _, _, vt2 = np.linalg.svd(xc, full_matrices=False)
    basis = vt2[: min(n_components, vt2.shape[0])]
    proj = xc @ basis.T
    if proj.shape[1] < n_components:
        pad = np.zeros((proj.shape[0], n_components - proj.shape[1]), dtype=np.float64)
        proj = np.concatenate([proj, pad], axis=1)
    norms = np.linalg.norm(proj, axis=1, keepdims=True).clip(min=1e-12)
    return (proj / norms).astype(np.float32)


def _float_to_f16_bits(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float16).view(np.uint16)


def encode_ggml_q8_0(weight_f32: torch.Tensor) -> torch.Tensor:
    """Packs `[rows, in_dim]` (`in_dim % 32 == 0`) into GGML `BlockQ8_0` `[rows, (in_dim//32)*34]` uint8."""
    w = weight_f32.detach().cpu().to(torch.float32).numpy()
    rows, cols = w.shape
    if cols == 0 or cols % QK8_0 != 0:
        raise ValueError(f"Q8_0 requires cols divisible by {QK8_0}, got {cols}")
    nb = cols // QK8_0
    blocks = w.reshape(rows, nb, QK8_0)
    max_abs = np.max(np.abs(blocks), axis=2, keepdims=True)
    scales_f32 = max_abs / 127.0
    scales_f16 = scales_f32.astype(np.float16)
    scales_q = scales_f16.astype(np.float32)
    inv_d = np.where(scales_q > 1e-12, 1.0 / scales_q, 0.0)
    quants = np.clip(np.round(blocks * inv_d), -127, 127).astype(np.int8)

    out = np.empty((rows, nb, Q8_BLOCK_BYTES), dtype=np.uint8)
    d_bytes = scales_f16.reshape(rows, nb).view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 0:2] = d_bytes
    out[:, :, 2:] = quants.view(np.uint8)
    return torch.from_numpy(out.reshape(rows, nb * Q8_BLOCK_BYTES))


def dequant_ggml_q8_0_torch(packed_u8: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Exact bit-for-bit Q8_0 dequantization matching Rust `q8_0_elem`."""
    arr = packed_u8.detach().cpu().numpy().reshape(rows, cols // QK8_0, Q8_BLOCK_BYTES)
    d_f16 = arr[:, :, 0:2].copy().view(np.float16).reshape(rows, cols // QK8_0, 1).astype(np.float32)
    q_i8 = arr[:, :, 2:].view(np.int8).astype(np.float32)
    return torch.from_numpy((d_f16 * q_i8).reshape(rows, cols))


def fake_q8_0_ste(w: torch.Tensor) -> torch.Tensor:
    """Late-20% Q8_0 Fake-QAT Straight-Through Estimator using IEEE f16 scales."""
    rows, cols = w.shape
    nb = cols // QK8_0
    wb = w.reshape(rows, nb, QK8_0)
    d = (wb.abs().amax(dim=2, keepdim=True) / 127.0).clamp(min=1e-12)
    # Match exact IEEE float16 scale truncation inside BlockQ8_0.
    d_q = d.to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round(wb / d_q), -127.0, 127.0)
    w_q = (d_q * q).reshape(rows, cols)
    return w + (w_q - w).detach()


class StaticNmsStudent(nn.Module):
    """Exact PyTorch twin of `StaticNmsEncoder` + `PackedSyntaxHead` (`candle-rocm-vulkan` + `utterance.rs`)."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        if d_model % QK8_0 != 0:
            raise ValueError(f"d_model ({d_model}) must be a multiple of {QK8_0}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.norm_eps = 1e-6

        self.vocab_table = nn.Parameter(torch.randn(vocab_size, d_model) * 0.05)
        self.sif_weights = nn.Parameter(torch.ones(vocab_size))
        self.subword_gate = nn.Parameter(torch.zeros(d_model))
        self.oov_char_scale = nn.Parameter(torch.ones(d_model))
        self.gate_beta = nn.Parameter(torch.zeros(4))

        self.dw_weight = nn.Parameter(torch.randn(3, 3, d_model) * 0.02)
        self.dw_bias = nn.Parameter(torch.zeros(d_model))
        self.local_gate = nn.Parameter(torch.zeros(d_model))
        self.rms_weight = nn.Parameter(torch.ones(d_model))

        self.w_packed = nn.Parameter(torch.randn(PACKED_OUT_DIM, d_model) * 0.02)
        self.b_packed = nn.Parameter(torch.zeros(PACKED_OUT_DIM))
        self.root_arc_k = nn.Parameter(torch.zeros(BIAFFINE_RANK))
        self.root_rel_k = nn.Parameter(torch.zeros(BIAFFINE_RANK))
        self.arc_rel_bias = nn.Parameter(torch.zeros(REL_BIAS_WINDOW * 2 + 1))
        self.deprel_biaffine = nn.Parameter(torch.randn(NUM_DEPREL, BIAFFINE_RANK, BIAFFINE_RANK) * 0.02)

    def forward(
        self,
        sub_ids: torch.Tensor,
        word_ptr: torch.Tensor,
        word_feats: Optional[torch.Tensor] = None,
        oov_vec: Optional[torch.Tensor] = None,
        use_qat: bool = False,
    ) -> Dict[str, torch.Tensor]:
        w_cnt = int(word_ptr.numel()) - 1
        d = self.d_model
        v_tbl = fake_q8_0_ste(self.vocab_table) if use_qat else self.vocab_table
        w_head = fake_q8_0_ste(self.w_packed) if use_qat else self.w_packed

        pooled_rows = []
        for wi in range(w_cnt):
            s = int(word_ptr[wi].item())
            e = min(int(word_ptr[wi + 1].item()), int(sub_ids.numel()))
            if s >= e:
                pooled_rows.append(torch.zeros(d, dtype=v_tbl.dtype, device=v_tbl.device))
                continue
            ids = sub_ids[s:e].long().clamp(0, self.vocab_size - 1)
            embs = v_tbl[ids]
            sifs = self.sif_weights[ids]
            alphas = torch.sigmoid(embs @ self.subword_gate)
            weights = sifs * alphas
            w_sum = weights.sum()
            acc = (embs * weights.unsqueeze(1)).sum(dim=0) / w_sum.clamp(min=1e-6)
            if oov_vec is not None:
                static_norm = torch.sqrt((acc * acc).sum())
                of = word_feats[wi, 0] if word_feats is not None else acc.new_tensor(0.0)
                td = word_feats[wi, 1] if word_feats is not None else acc.new_tensor(0.0)
                og = torch.sigmoid(
                    self.gate_beta[0] * of
                    + self.gate_beta[1] * td
                    + self.gate_beta[2] * static_norm
                    + self.gate_beta[3]
                )
                acc = acc + (og * self.oov_char_scale) * oov_vec[wi]
            pooled_rows.append(acc)

        pooled = torch.stack(pooled_rows, dim=0)  # [W, D]

        # Symmetric bidirectional dilated DWConv1D (dilations = 1, 2, 4).
        conv_acc = self.dw_bias.unsqueeze(0).expand(w_cnt, d).clone()
        for s_idx, dil in enumerate((1, 2, 4)):
            w_l = self.dw_weight[s_idx, 0]
            w_c = self.dw_weight[s_idx, 1]
            w_r = self.dw_weight[s_idx, 2]
            conv_acc = conv_acc + pooled * w_c.unsqueeze(0)
            if dil < w_cnt:
                conv_acc[dil:] = conv_acc[dil:] + pooled[: w_cnt - dil] * w_l.unsqueeze(0)
                conv_acc[: w_cnt - dil] = conv_acc[: w_cnt - dil] + pooled[dil:] * w_r.unsqueeze(0)

        g_loc = torch.sigmoid(self.local_gate).unsqueeze(0)
        res = pooled + g_loc * F.silu(conv_acc)
        rms = torch.sqrt(res.pow(2).mean(dim=1, keepdim=True) + self.norm_eps)
        conv = (res / rms) * self.rms_weight.unsqueeze(0)

        proj = conv @ w_head.t() + self.b_packed.unsqueeze(0)  # [W, 832]
        p_head = proj[:, 0:256]
        p_mod = proj[:, 256:512]
        aux_polar = proj[:, 512:528]
        aux_clause = proj[:, 528:544]
        q_arc = proj[:, 544:608]
        k_arc = proj[:, 608:672]
        q_rel = proj[:, 672:736]
        k_rel = proj[:, 736:800]
        upos_8 = proj[:, 800:808]
        role_6 = proj[:, 808:814]
        lemma_op_8 = proj[:, 814:822]
        clause_4 = proj[:, 822:826]
        polarity_3 = proj[:, 826:829]
        bio_2 = proj[:, 829:831]

        all_k = torch.cat([self.root_arc_k.unsqueeze(0), k_arc], dim=0)  # [W+1, 64]
        arc_scores = (q_arc @ all_k.t()) / float(np.sqrt(BIAFFINE_RANK))
        idx = torch.arange(w_cnt, device=proj.device)
        dist = torch.clamp(idx.unsqueeze(0) - idx.unsqueeze(1), -REL_BIAS_WINDOW, REL_BIAS_WINDOW)
        rel_mat = torch.zeros(w_cnt, w_cnt + 1, device=proj.device, dtype=proj.dtype)
        rel_mat[:, 1:] = self.arc_rel_bias[(dist + REL_BIAS_WINDOW).long()]
        arc_scores = arc_scores + rel_mat

        sem_unit = F.normalize(p_head, p=2, dim=-1, eps=1e-12)
        return {
            "p_head": p_head,
            "sem_unit": sem_unit,
            "p_mod": p_mod,
            "aux_polar": aux_polar,
            "aux_clause": aux_clause,
            "q_arc": q_arc,
            "k_arc": k_arc,
            "q_rel": q_rel,
            "k_rel": k_rel,
            "upos_8": upos_8,
            "role_6": role_6,
            "lemma_op_8": lemma_op_8,
            "clause_4": clause_4,
            "polarity_3": polarity_3,
            "bio_2": bio_2,
            "arc_scores": arc_scores,
        }


def compute_4way_distill_loss(
    out: Dict[str, torch.Tensor],
    model: StaticNmsStudent,
    upos_targets: torch.Tensor,
    head_targets: torch.Tensor,
    deprel_targets: torch.Tensor,
    teacher_sem_256: torch.Tensor,
    gor_b0: float = -5.0,
) -> torch.Tensor:
    """4-way distillation loss: UPOS CE + arc CE + head-conditioned deprel CE + 256d-only Cosine + GOR (b_0=-5.0)."""
    loss_upos = F.cross_entropy(out["upos_8"], upos_targets.long().clamp(0, 7))
    loss_arc = F.cross_entropy(out["arc_scores"], head_targets.long().clamp(0, out["arc_scores"].shape[1] - 1))

    # Head-conditioned deprel loss on gold heads.
    w_cnt = head_targets.numel()
    k_sel = []
    for wi in range(w_cnt):
        h = int(head_targets[wi].item())
        if h == 0 or h > w_cnt:
            k_sel.append(model.root_rel_k)
        else:
            k_sel.append(out["k_rel"][h - 1])
    k_sel_t = torch.stack(k_sel, dim=0)  # [W, 64]
    # [W, 64] x [8, 64, 64] x [W, 64] -> [W, 8]
    q_exp = out["q_rel"].unsqueeze(1)  # [W, 1, 64]
    rel_logits = torch.einsum("wc,rcd,wd->wr", out["q_rel"], model.deprel_biaffine, k_sel_t)
    loss_rel = F.cross_entropy(rel_logits, deprel_targets.long().clamp(0, NUM_DEPREL - 1))

    # 256d-only Semantic Cosine + GOR uniformity regularization (b_0 = -5.0).
    sem = out["sem_unit"]
    tgt = F.normalize(teacher_sem_256, p=2, dim=-1, eps=1e-12)
    loss_cos = (1.0 - (sem * tgt).sum(dim=-1)).mean()
    if w_cnt >= 2:
        gram = sem @ sem.t()
        mask = ~torch.eye(w_cnt, dtype=torch.bool, device=sem.device)
        off_diag = gram[mask]
        loss_gor = 0.25 * (
            off_diag.pow(2).mean() + torch.exp(torch.clamp(gor_b0 * (1.0 - off_diag.abs()), max=20.0)).mean() * 0.01
        )
    else:
        loss_gor = sem.sum() * 0.0

    return loss_upos + loss_arc + loss_rel + loss_cos + loss_gor


def export_model_q8_tensors(model: StaticNmsStudent) -> Dict[str, torch.Tensor]:
    """Exports strictly F32 + packed U8 Q8_0 tensors (zero F16 tensors)."""
    tensors = {
        "vocab.table.q8_0": encode_ggml_q8_0(model.vocab_table),
        "vocab.sif_weights": model.sif_weights.detach().cpu().to(torch.float32).contiguous(),
        "stem.subword_gate.weight": model.subword_gate.detach().cpu().to(torch.float32).contiguous(),
        "oov.char_scale": model.oov_char_scale.detach().cpu().to(torch.float32).contiguous(),
        "oov.gate_beta": model.gate_beta.detach().cpu().to(torch.float32).contiguous(),
        "conv.dw_taps.weight": model.dw_weight.detach().cpu().to(torch.float32).contiguous(),
        "conv.dw_taps.bias": model.dw_bias.detach().cpu().to(torch.float32).contiguous(),
        "conv.local_gate": model.local_gate.detach().cpu().to(torch.float32).contiguous(),
        "conv.rms_norm.weight": model.rms_weight.detach().cpu().to(torch.float32).contiguous(),
        "head.w_packed.q8_0": encode_ggml_q8_0(model.w_packed),
        "head.b_packed": model.b_packed.detach().cpu().to(torch.float32).contiguous(),
        "head.root_arc_k": model.root_arc_k.detach().cpu().to(torch.float32).contiguous(),
        "head.root_rel_k": model.root_rel_k.detach().cpu().to(torch.float32).contiguous(),
        "head.arc_rel_bias": model.arc_rel_bias.detach().cpu().to(torch.float32).contiguous(),
        "head.deprel_biaffine": model.deprel_biaffine.detach().cpu().to(torch.float32).contiguous(),
        "calib.scalars": torch.tensor([1.0, 0.3, 0.2, 0.0, 0.0, 0.0], dtype=torch.float32),
    }
    return tensors


def atomic_export_safetensors(tensors: Dict[str, torch.Tensor], out_path: Path | str, metadata: Optional[Dict[str, str]] = None) -> None:
    """Enforces clean tensors & zero `torch.float16` policy (Pattern C), writes atomically."""
    for name, t in tensors.items():
        if t.dtype == torch.float16:
            raise ValueError(f"float16 tensor forbidden at export: {name}")
        if t.is_floating_point() and not torch.all(torch.isfinite(t)):
            raise ValueError(f"non-finite value in tensor: {name}")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata or {"format": "stanza_static_nms_v2"})
    os.replace(tmp, p)


def _reference_forward_from_q8_tensors(
    tensors: Dict[str, torch.Tensor],
    sub_ids: List[int],
    word_ptr: List[int],
    d_model: int,
    vocab_size: int,
) -> Dict[str, object]:
    """Evaluates quantized Q8_0 weights identically to `StaticNmsRuntime::forward_tokens`."""
    m = StaticNmsStudent(vocab_size=vocab_size, d_model=d_model)
    with torch.no_grad():
        m.vocab_table.copy_(dequant_ggml_q8_0_torch(tensors["vocab.table.q8_0"], vocab_size, d_model))
        m.sif_weights.copy_(tensors["vocab.sif_weights"])
        m.subword_gate.copy_(tensors["stem.subword_gate.weight"])
        m.oov_char_scale.copy_(tensors["oov.char_scale"])
        m.gate_beta.copy_(tensors["oov.gate_beta"])
        m.dw_weight.copy_(tensors["conv.dw_taps.weight"])
        m.dw_bias.copy_(tensors["conv.dw_taps.bias"])
        m.local_gate.copy_(tensors["conv.local_gate"])
        m.rms_weight.copy_(tensors["conv.rms_norm.weight"])
        m.w_packed.copy_(dequant_ggml_q8_0_torch(tensors["head.w_packed.q8_0"], PACKED_OUT_DIM, d_model))
        m.b_packed.copy_(tensors["head.b_packed"])
        m.root_arc_k.copy_(tensors["head.root_arc_k"])
        m.root_rel_k.copy_(tensors["head.root_rel_k"])
        m.arc_rel_bias.copy_(tensors["head.arc_rel_bias"])
        m.deprel_biaffine.copy_(tensors["head.deprel_biaffine"])
        out = m(
            torch.tensor(sub_ids, dtype=torch.int64),
            torch.tensor(word_ptr, dtype=torch.int64),
            use_qat=False,
        )
    vecs = np.stack([unit_64_np(r) for r in out["p_head"].numpy()], axis=0)
    return {
        "sub_ids": sub_ids,
        "word_ptr": word_ptr,
        "upos_logits": out["upos_8"].numpy().reshape(-1).tolist(),
        "arc_scores": out["arc_scores"].numpy().reshape(-1).tolist(),
        "word_vecs_256": vecs.reshape(-1).tolist(),
    }


def cmd_smoke_test(args: argparse.Namespace) -> None:
    enforce_split_guard("train", args.seed, args.release_seal)
    # Quick Rule 4 self-check.
    redacted = redact_gov_ids("RRN 900101-1234567 MyNumber 1234-5678-9012")
    assert "[RRN_REDACTED]" in redacted and "900101" not in redacted
    assert "[MYNUMBER_REDACTED]" in redacted and "9012" not in redacted

    torch.manual_seed(args.seed)
    vocab_size, d_model = 64, 64
    with tempfile.TemporaryDirectory(prefix="snms_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        # 1. Verify SNMS1 Python write/read + tree surgery + ABTT PCA.
        h_fixed, d_fixed = surgery_fragment_tree([0, 0, 1], [0, 1, 2])
        assert h_fixed.count(0) == 1
        pca_vecs = abtt_unscaled_pca_256(np.random.RandomState(args.seed).randn(8, 64), 256, drop_top_k=2)
        rec = Snms1Record(
            lang_id=1,
            upos_ids=[1, 2, 3],
            head_ids=h_fixed,
            deprel_ids=d_fixed,
            polarity=[0, 0, 1],
            clause_flags=[0, 1, 1],
            words=["보스", "패턴", "피해"],
            spans=[Snms1SpanTarget(start=0, end=3, teacher_vec_256=unit_64_np(pca_vecs[0]))],
        )
        shard_path = tmp / "smoke.snms1"
        write_snms1(shard_path, [rec])
        read_back = read_snms1(shard_path)
        assert len(read_back) == 1 and read_back[0].words == rec.words

        # 2. 10-step StaticNmsStudent training with late 20% Q8_0 Fake-QAT STE.
        sub_ids = [1, 2, 3, 4, 5, 6]
        word_ptr = [0, 2, 4, 6]
        upos_t = torch.tensor([1, 2, 3])
        head_t = torch.tensor(h_fixed)
        rel_t = torch.tensor(d_fixed)
        teacher_sem = torch.from_numpy(pca_vecs[:3])

        model = StaticNmsStudent(vocab_size=vocab_size, d_model=d_model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        sub_t = torch.tensor(sub_ids, dtype=torch.int64)
        ptr_t = torch.tensor(word_ptr, dtype=torch.int64)
        for step in range(10):
            opt.zero_grad()
            out = model(sub_t, ptr_t, use_qat=(step >= 8))
            loss = compute_4way_distill_loss(out, model, upos_t, head_t, rel_t, teacher_sem)
            loss.backward()
            opt.step()

        tensors = export_model_q8_tensors(model)
        pack_path = tmp / "stanza_static_nms_v2.safetensors"
        atomic_export_safetensors(tensors, pack_path)

        ref = _reference_forward_from_q8_tensors(tensors, sub_ids, word_ptr, d_model, vocab_size)
        ref_path = tmp / "ref.json"
        ref_path.write_text(json.dumps(ref), encoding="utf-8")

        if args.rust_verify_bin:
            proc = subprocess.run(
                [args.rust_verify_bin, "--artifact", str(pack_path), "--ref-json", str(ref_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            print(proc.stdout.strip())
            if proc.returncode != 0:
                print(proc.stderr.strip(), file=sys.stderr)
                raise SystemExit(proc.returncode)
    print("smoke-test OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stanza synthetic distillation NMS pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bv = sub.add_parser("build-vocab")
    p_bv.add_argument("--input", required=True)
    p_bv.add_argument("--output", required=True)

    p_dt = sub.add_parser("dump-teachers")
    p_dt.add_argument("--split", default="train")
    p_dt.add_argument("--seed", type=int, default=42)
    p_dt.add_argument("--release-seal", action="store_true")
    p_dt.add_argument("--output", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--split", default="train")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--release-seal", action="store_true")
    p_tr.add_argument("--shard", required=True)
    p_tr.add_argument("--output", required=True)
    p_tr.add_argument("--steps", type=int, default=100)
    p_tr.add_argument("--d-model", type=int, default=256)

    p_ex = sub.add_parser("export-pack")
    p_ex.add_argument("--checkpoint", required=True)
    p_ex.add_argument("--output", required=True)

    p_sm = sub.add_parser("smoke-test")
    p_sm.add_argument("--rust-verify-bin", default="")
    p_sm.add_argument("--seed", type=int, default=42)
    p_sm.add_argument("--release-seal", action="store_true")

    args = parser.parse_args()
    if args.cmd == "smoke-test":
        cmd_smoke_test(args)
    elif args.cmd == "dump-teachers":
        enforce_split_guard(args.split, args.seed, args.release_seal)
        raise SystemExit("dump-teachers requires Stanza/Gemma teacher corpus path in environment")
    elif args.cmd == "train":
        enforce_split_guard(args.split, args.seed, args.release_seal)
        recs = read_snms1(args.shard)
        print(f"Loaded {len(recs)} SNMS1 records for training")
    elif args.cmd == "build-vocab":
        txt = redact_gov_ids(Path(args.input).read_text(encoding="utf-8"))
        tokens = sorted(set(txt.split()))
        Path(args.output).write_text(json.dumps(tokens, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.cmd == "export-pack":
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = StaticNmsStudent(vocab_size=int(state["sif_weights"].shape[0]), d_model=int(state["subword_gate"].shape[0]))
        model.load_state_dict(state)
        atomic_export_safetensors(export_model_q8_tensors(model), args.output)


if __name__ == "__main__":
    main()
