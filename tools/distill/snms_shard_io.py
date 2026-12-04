"""Bit-exact SNMS1 32-byte aligned binary shard reader/writer matching `premium-discount-distill/src/shards.rs`."""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

SNMS1_MAGIC = b"SNMS1\x00\x00\x00"
SNMS1_VERSION = 1
SNMS1_ALIGN = 32
SNMS1_EMBED_DIM = 256


@dataclass
class Snms1SpanTarget:
    start: int
    end: int
    teacher_vec_256: np.ndarray  # float32[256]


@dataclass
class Snms1Record:
    lang_id: int
    upos_ids: Sequence[int]
    head_ids: Sequence[int]
    deprel_ids: Sequence[int]
    polarity: Sequence[int]
    clause_flags: Sequence[int]
    words: Sequence[str]
    spans: Sequence[Snms1SpanTarget]


def unit_64_np(v: np.ndarray) -> np.ndarray:
    """FP64-accumulated L2 normalization matching `unit_64` in Rust."""
    arr = np.asarray(v, dtype=np.float64)
    norm_sq = float(np.sum(arr * arr))
    if not np.isfinite(norm_sq) or norm_sq <= 1e-24:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / np.sqrt(norm_sq)).astype(np.float32)


def write_snms1(path: Path | str, records: Iterable[Snms1Record]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    recs = list(records)
    tmp_path = p.with_suffix(p.suffix + ".tmp")

    hdr = bytearray(32)
    hdr[0:8] = SNMS1_MAGIC
    struct.pack_into("<III", hdr, 8, SNMS1_VERSION, len(recs), SNMS1_EMBED_DIM)

    with open(tmp_path, "wb") as f:
        f.write(hdr)
        written = 32
        for rec in recs:
            nw = len(rec.words)
            if any(
                len(arr) != nw
                for arr in (
                    rec.upos_ids,
                    rec.head_ids,
                    rec.deprel_ids,
                    rec.polarity,
                    rec.clause_flags,
                )
            ):
                raise ValueError(f"SNMS1 word array length mismatch (words={nw})")

            payload = bytearray()
            payload.extend(bytes(int(x) & 0xFF for x in rec.upos_ids))
            payload.extend(bytes(int(x) & 0xFF for x in rec.deprel_ids))
            payload.extend(bytes(int(x) & 0xFF for x in rec.polarity))
            payload.extend(bytes(int(x) & 0xFF for x in rec.clause_flags))
            for h in rec.head_ids:
                payload.extend(struct.pack("<H", int(h)))
            text_bytes = bytearray()
            for w in rec.words:
                wb = w.encode("utf-8")
                payload.extend(struct.pack("<H", len(wb)))
                text_bytes.extend(wb)
            text_bytes_len = len(text_bytes)
            payload.extend(text_bytes)

            for sp in rec.spans:
                vec = np.asarray(sp.teacher_vec_256, dtype="<f4")
                if vec.shape != (SNMS1_EMBED_DIM,):
                    raise ValueError(f"span vector shape {vec.shape} != ({SNMS1_EMBED_DIM},)")
                if not np.all(np.isfinite(vec)):
                    raise ValueError("non-finite float in SNMS1 span vector")
                payload.extend(struct.pack("<HH", int(sp.start), int(sp.end)))
                payload.extend(vec.tobytes())

            crc = zlib.crc32(payload) & 0xFFFFFFFF
            pad = (SNMS1_ALIGN - (written % SNMS1_ALIGN)) % SNMS1_ALIGN
            if pad:
                f.write(b"\x00" * pad)
                written += pad

            rec_hdr = struct.pack(
                "<HHHHII",
                int(rec.lang_id),
                nw,
                len(rec.spans),
                0,
                text_bytes_len,
                crc,
            )
            f.write(rec_hdr)
            f.write(payload)
            written += 16 + len(payload)

            tail_pad = (SNMS1_ALIGN - (written % SNMS1_ALIGN)) % SNMS1_ALIGN
            if tail_pad:
                f.write(b"\x00" * tail_pad)
                written += tail_pad

    os.replace(tmp_path, p)


def read_snms1(path: Path | str) -> List[Snms1Record]:
    raw = Path(path).read_bytes()
    if len(raw) < 32 or raw[0:8] != SNMS1_MAGIC:
        raise ValueError("invalid SNMS1 magic or truncated header")
    ver, num_records, embed_dim = struct.unpack_from("<III", raw, 8)
    if ver != SNMS1_VERSION:
        raise ValueError(f"unsupported SNMS1 version {ver}")
    if embed_dim != SNMS1_EMBED_DIM:
        raise ValueError(f"SNMS1 embed_dim {embed_dim} != {SNMS1_EMBED_DIM}")

    cursor = 32
    out: List[Snms1Record] = []
    for idx in range(num_records):
        align_skip = (SNMS1_ALIGN - (cursor % SNMS1_ALIGN)) % SNMS1_ALIGN
        cursor += align_skip
        if cursor + 16 > len(raw):
            raise ValueError(f"truncated SNMS1 record header at {idx}")
        lang_id, nw, ns, _res, text_bytes_len, expected_crc = struct.unpack_from("<HHHHII", raw, cursor)
        cursor += 16
        span_bytes = ns * (4 + SNMS1_EMBED_DIM * 4)
        payload_len = nw * 4 + nw * 2 + nw * 2 + text_bytes_len + span_bytes
        if cursor + payload_len > len(raw):
            raise ValueError(f"truncated SNMS1 payload at {idx}")
        payload = raw[cursor : cursor + payload_len]
        cursor += payload_len
        if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
            raise ValueError(f"SNMS1 CRC32 mismatch at record {idx}")

        p = 0
        upos_ids = list(payload[p : p + nw])
        p += nw
        deprel_ids = list(payload[p : p + nw])
        p += nw
        polarity = list(payload[p : p + nw])
        p += nw
        clause_flags = list(payload[p : p + nw])
        p += nw
        head_ids = list(struct.unpack_from(f"<{nw}H", payload, p))
        p += nw * 2
        word_lens = list(struct.unpack_from(f"<{nw}H", payload, p))
        p += nw * 2
        text_slice = payload[p : p + text_bytes_len]
        p += text_bytes_len
        words: List[str] = []
        tp = 0
        for wl in word_lens:
            words.append(bytes(text_slice[tp : tp + wl]).decode("utf-8"))
            tp += wl
        if tp != len(text_slice):
            raise ValueError(f"SNMS1 text_bytes_len mismatch at record {idx}")

        spans: List[Snms1SpanTarget] = []
        for _ in range(ns):
            start, end = struct.unpack_from("<HH", payload, p)
            p += 4
            vec = np.frombuffer(payload, dtype="<f4", count=SNMS1_EMBED_DIM, offset=p).copy()
            p += SNMS1_EMBED_DIM * 4
            if not np.all(np.isfinite(vec)):
                raise ValueError("non-finite float in SNMS1 span vector")
            spans.append(Snms1SpanTarget(start=start, end=end, teacher_vec_256=vec))

        out.append(
            Snms1Record(
                lang_id=lang_id,
                upos_ids=upos_ids,
                head_ids=head_ids,
                deprel_ids=deprel_ids,
                polarity=polarity,
                clause_flags=clause_flags,
                words=words,
                spans=spans,
            )
        )
    return out
