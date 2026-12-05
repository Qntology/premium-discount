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


def encode_unit_rms_q8_0(vec: np.ndarray) -> Tuple[np.ndarray, bytes]:
    """Encodes `[N, 768]` F32 hidden taps into `raw_rms_f32 [N]` + 24xQ8_0 blocks (zero FP16 overflow)."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, dim = arr.shape
    if dim != TAP_DIM:
        raise ValueError(f"expected dim {TAP_DIM}, got {dim}")
    rms = np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=-1)).astype(np.float32)
    safe_rms = np.where(rms > 1e-12, rms, 1.0)[:, None]
    unit = (arr / safe_rms).reshape(n, TAP_Q8_BLOCKS, 32)
    amax = np.max(np.abs(unit), axis=-1)  # [N, 24]
    scales = (amax / 127.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv_d = np.where(scales_f32 > 0.0, 1.0 / np.where(scales_f32 > 0.0, scales_f32, 1.0), 0.0)[:, :, None]
    quants = np.clip(np.rint(unit * inv_d), -127.0, 127.0).astype(np.int8)
    raw = bytearray(n * TAP_Q8_BYTES)
    mv = memoryview(raw)
    scales_u8 = np.ascontiguousarray(scales.view(np.uint8)).reshape(n, TAP_Q8_BLOCKS, 2)
    quants_u8 = np.ascontiguousarray(quants.view(np.uint8)).reshape(n, TAP_Q8_BLOCKS, 32)
    joined = np.concatenate([scales_u8, quants_u8], axis=-1).reshape(-1)
    mv[:] = joined.tobytes()
    return rms, bytes(raw)


def f32_to_bf16_u16(vec: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even F32 -> IEEE BF16 uint16 bit representation."""
    arr = np.ascontiguousarray(vec, dtype=np.float32)
    u32 = arr.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")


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
    a_arr = np.asarray(a, dtype="<f4")
    b_arr = np.asarray(b, dtype="<f4")
    g_arr = np.asarray(g_tensor, dtype="<f4")
    dz, du = b_arr.shape
    if a_arr.shape != (dz, dz):
        raise ValueError(f"KPM2 a shape {a_arr.shape} != ({dz}, {dz})")
    expected_g = (du, dz, dz) if rank == 0 else (du, 2, dz, rank)
    if g_arr.shape != expected_g and g_arr.size != int(np.prod(expected_g)):
        raise ValueError(f"KPM2 g shape {g_arr.shape} != {expected_g}")
    scope_bytes = scope_id.encode("utf-8")
    hdr = bytearray(32)
    struct.pack_into("<4sIIIII", hdr, 0, b"KPM2", SHARD_VERSION, dz, du, rank, len(scope_bytes))
    with open(path, "wb") as f:
        f.write(hdr)
        _write_aligned(f, scope_bytes)
        _write_aligned(f, a_arr.tobytes())
        _write_aligned(f, b_arr.tobytes())
        _write_aligned(f, g_arr.tobytes())


def read_kpm2(path: Path) -> Tuple[str, int, np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        hdr = f.read(32)
        if hdr[:4] != b"KPM2":
            raise ValueError(f"invalid KPM2 magic in {path}")
        ver, dz, du, rank, scope_len = struct.unpack("<IIIII", hdr[4:24])
        if ver != SHARD_VERSION:
            raise ValueError(f"unsupported KPM2 version {ver}")
        scope_id = _read_aligned(f, scope_len).decode("utf-8")
        a = np.frombuffer(_read_aligned(f, dz * dz * 4), dtype="<f4").reshape(dz, dz).copy()
        b = np.frombuffer(_read_aligned(f, dz * du * 4), dtype="<f4").reshape(dz, du).copy()
        g_cnt = du * dz * dz if rank == 0 else du * 2 * dz * rank
        g_shape = (du, dz, dz) if rank == 0 else (du, 2, dz, rank)
        g = np.frombuffer(_read_aligned(f, g_cnt * 4), dtype="<f4").reshape(g_shape).copy()
    return scope_id, rank, a, b, g


def write_gdg2(path: Path, rec: Gdg2Record) -> None:
    n = len(rec.raw_rms_f32)
    hdr = bytearray(64)
    struct.pack_into(
        "<4sIQQBBHHIII",
        hdr,
        0,
        b"GDG2",
        SHARD_VERSION,
        rec.doc_id_hash,
        rec.vision_plan_hash,
        rec.domain_tag,
        rec.tap_dtype,
        rec.grid_h,
        rec.grid_w,
        rec.orig_w,
        rec.orig_h,
        n,
    )
    with open(path, "wb") as f:
        f.write(hdr)
        _write_aligned(f, np.asarray(rec.raw_rms_f32, dtype="<f4").tobytes())
        _write_aligned(f, rec.u_tap_q8_0)
        _write_aligned(f, np.asarray(rec.legibility_verdict, dtype=np.uint8).tobytes())
        _write_aligned(f, np.asarray(rec.y_global_768_bf16, dtype="<u2").tobytes())


def write_gdr1(path: Path, rec: Gdr1Record) -> None:
    hdr = bytearray(32)
    struct.pack_into("<4sIQH", hdr, 0, b"GDR1", SHARD_VERSION, rec.doc_id_hash, len(rec.crops))
    body = bytearray()
    for c in rec.crops:
        body.extend(struct.pack("<IIIIB3x", *c.bbox_px, c.role_kind))
        body.extend(np.asarray(c.y_crop_768_bf16, dtype="<u2").tobytes())
        body.extend(struct.pack("<I", c.pos_phrase_id))
        body.extend(struct.pack("<IIII", *c.hard_neg_phrase_ids))
        body.extend(struct.pack("<BBBB", *c.neg_kinds))
    with open(path, "wb") as f:
        f.write(hdr)
        _write_aligned(f, bytes(body))


def write_gdt1(path: Path, dim: int, entries: List[Gdt1Entry]) -> None:
    hdr = bytearray(32)
    struct.pack_into("<4sIIH", hdr, 0, b"GDT1", SHARD_VERSION, len(entries), dim)
    body = bytearray()
    for e in entries:
        body.extend(struct.pack("<BBHfQ", e.role_id, e.mode_group, 0, float(e.bank_cohesion_f32), e.key_hash))
        body.extend(np.asarray(e.vec_f32, dtype="<f4").tobytes())
    with open(path, "wb") as f:
        f.write(hdr)
        _write_aligned(f, bytes(body))
