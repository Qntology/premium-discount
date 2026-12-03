"""Shared Little-Endian 32-byte aligned binary shard I/O for offline self-distillation.

Matches `premium-discount-distill/src/shards.rs` bit-for-bit (`GDG2`, `GDR1`, `GDT1`, `KPM2`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

SHARD_VERSION = 2
SECTION_ALIGN = 32
TAP_DIM = 768
TAP_Q8_BLOCKS = 24
TAP_Q8_BYTES = 816


def _pad32_len(n: int) -> int:
    return (SECTION_ALIGN - (n % SECTION_ALIGN)) % SECTION_ALIGN


def _read_aligned(f, n_bytes: int) -> bytes:
    data = f.read(n_bytes)
    if len(data) != n_bytes:
        raise EOFError(f"expected {n_bytes} bytes, got {len(data)}")
    pad = _pad32_len(n_bytes)
    if pad:
        f.read(pad)
    return data


def _write_aligned(f, data: bytes) -> None:
    f.write(data)
    pad = _pad32_len(len(data))
    if pad:
        f.write(b"\x00" * pad)


def decode_unit_rms_q8_0(raw_rms_f32: np.ndarray, u_tap_q8_0: bytes) -> np.ndarray:
    """Reconstructs `h_tap [N, 768]` in float32 from `raw_rms_f32 [N]` + 24xQ8_0 blocks."""
    n = len(raw_rms_f32)
    raw = np.frombuffer(u_tap_q8_0, dtype=np.uint8).reshape(n, TAP_Q8_BLOCKS, 34)
    scales_f16 = raw[:, :, :2].copy().view(np.float16).astype(np.float32).squeeze(-1)  # [N, 24]
    quants_i8 = raw[:, :, 2:].view(np.int8).astype(np.float32)  # [N, 24, 32]
    scaled = quants_i8 * (scales_f16[:, :, None] * raw_rms_f32[:, None, None])
    return scaled.reshape(n, TAP_DIM)


def bf16_u16_to_f32(u16_arr: np.ndarray) -> np.ndarray:
    u32 = u16_arr.astype(np.uint32) << 16
    return u32.view(np.float32)


def l2_normalize_f64(vec: np.ndarray) -> np.ndarray:
    """F64-norm L2 unit normalization compensating bf16 storage rounding drift."""
    v64 = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(v64, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, norm, 1.0)
    return np.where(norm > 1e-12, v64 / safe, v64).astype(np.float32)


def bf16_u16_to_unit_f32(u16_arr: np.ndarray) -> np.ndarray:
    return l2_normalize_f64(bf16_u16_to_f32(u16_arr))


@dataclass
class Gdg2Record:
    doc_id_hash: int
    vision_plan_hash: int
    domain_tag: int
    tap_dtype: int
    orig_w: int
    orig_h: int
    grid_h: int
    grid_w: int
    raw_rms_f32: np.ndarray
    u_tap_q8_0: bytes
    legibility_verdict: np.ndarray
    y_global_768_bf16: np.ndarray

    def decode_h_tap(self) -> np.ndarray:
        return decode_unit_rms_q8_0(self.raw_rms_f32, self.u_tap_q8_0)

    def decode_y_global_f32(self) -> np.ndarray:
        return bf16_u16_to_unit_f32(self.y_global_768_bf16)


def read_gdg2(path: Path) -> Gdg2Record:
    with open(path, "rb") as f:
        hdr = f.read(64)
        if hdr[:4] != b"GDG2":
            raise ValueError(f"invalid GDG2 magic in {path}")
        ver, doc_id_hash, vision_plan_hash, domain_tag, tap_dtype, grid_h, grid_w, orig_w, orig_h, n = struct.unpack(
            "<IQQBBHHIII", hdr[4:42]
        )
        if ver != SHARD_VERSION:
            raise ValueError(f"unsupported GDG2 version {ver}")
        rms = np.frombuffer(_read_aligned(f, n * 4), dtype="<f4").copy()
        u_q8 = _read_aligned(f, n * TAP_Q8_BYTES)
        verdict = np.frombuffer(_read_aligned(f, n), dtype=np.uint8).copy()
        y_bf16 = np.frombuffer(_read_aligned(f, TAP_DIM * 2), dtype="<u2").copy()
    return Gdg2Record(
        doc_id_hash=doc_id_hash,
        vision_plan_hash=vision_plan_hash,
        domain_tag=domain_tag,
        tap_dtype=tap_dtype,
        orig_w=orig_w,
        orig_h=orig_h,
        grid_h=grid_h,
        grid_w=grid_w,
        raw_rms_f32=rms,
        u_tap_q8_0=u_q8,
        legibility_verdict=verdict,
        y_global_768_bf16=y_bf16,
    )


@dataclass
class Gdr1Crop:
    bbox_px: Tuple[int, int, int, int]
    role_kind: int
    y_crop_768_bf16: np.ndarray
    pos_phrase_id: int
    hard_neg_phrase_ids: Tuple[int, int, int, int]
    neg_kinds: Tuple[int, int, int, int]

    def decode_y_crop_f32(self) -> np.ndarray:
        return bf16_u16_to_unit_f32(self.y_crop_768_bf16)


@dataclass
class Gdr1Record:
    doc_id_hash: int
    crops: List[Gdr1Crop]


def read_gdr1(path: Path) -> Gdr1Record:
    per_crop = 16 + 4 + TAP_DIM * 2 + 4 + 16 + 4
    with open(path, "rb") as f:
        hdr = f.read(32)
        if hdr[:4] != b"GDR1":
            raise ValueError(f"invalid GDR1 magic in {path}")
        ver, doc_id_hash, count = struct.unpack("<IQH", hdr[4:18])
        if ver != SHARD_VERSION:
            raise ValueError(f"unsupported GDR1 version {ver}")
        body = _read_aligned(f, count * per_crop)
    crops: List[Gdr1Crop] = []
    for i in range(count):
        chunk = body[i * per_crop : (i + 1) * per_crop]
        bbox = struct.unpack("<IIII", chunk[:16])
        role_kind = chunk[16]
        off = 20
        y_crop = np.frombuffer(chunk[off : off + TAP_DIM * 2], dtype="<u2").copy()
        off += TAP_DIM * 2
        pos_id = struct.unpack("<I", chunk[off : off + 4])[0]
        off += 4
        neg_ids = struct.unpack("<IIII", chunk[off : off + 16])
        off += 16
        neg_kinds = struct.unpack("<BBBB", chunk[off : off + 4])
        crops.append(Gdr1Crop(bbox, role_kind, y_crop, pos_id, neg_ids, neg_kinds))
    return Gdr1Record(doc_id_hash=doc_id_hash, crops=crops)


@dataclass
class Gdt1Entry:
    role_id: int
    mode_group: int
    bank_cohesion_f32: float
    key_hash: int
    vec_f32: np.ndarray


def read_gdt1(path: Path) -> Tuple[int, List[Gdt1Entry]]:
    with open(path, "rb") as f:
        hdr = f.read(32)
        if hdr[:4] != b"GDT1":
            raise ValueError(f"invalid GDT1 magic in {path}")
        ver, count, dim = struct.unpack("<IIH", hdr[4:14])
        if ver != SHARD_VERSION:
            raise ValueError(f"unsupported GDT1 version {ver}")
        per_entry = 16 + dim * 4
        body = _read_aligned(f, count * per_entry)
    entries: List[Gdt1Entry] = []
    for i in range(count):
        chunk = body[i * per_entry : (i + 1) * per_entry]
        role_id, mode_group, _, coh, key_hash = struct.unpack("<BBHfQ", chunk[:16])
        vec = np.frombuffer(chunk[16:], dtype="<f4").copy()
        entries.append(Gdt1Entry(role_id, mode_group, coh, key_hash, vec))
    return dim, entries


def write_kpm2(
    path: Path,
    scope_id: str,
    a: np.ndarray,
    b: np.ndarray,
    g_tensor: np.ndarray,
    rank: int = 0,
) -> None:
    dz, du = b.shape
    scope_bytes = scope_id.encode("utf-8")
    hdr = bytearray(32)
    struct.pack_into("<4sIIIII", hdr, 0, b"KPM2", SHARD_VERSION, dz, du, rank, len(scope_bytes))
    with open(path, "wb") as f:
        f.write(hdr)
        _write_aligned(f, scope_bytes)
        _write_aligned(f, np.asarray(a, dtype="<f4").tobytes())
        _write_aligned(f, np.asarray(b, dtype="<f4").tobytes())
        _write_aligned(f, np.asarray(g_tensor, dtype="<f4").tobytes())
