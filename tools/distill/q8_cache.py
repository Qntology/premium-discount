"""Q8_0 cache writer matching `premium_discount_distill::q8_cache` (Q8M1)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch


def quantize_tensor(name: str, tensor: torch.Tensor) -> Dict:
    arr = tensor.detach().cpu().float().numpy().reshape(-1)
    blocks = (arr.size + 31) // 32
    scales = np.zeros(blocks, dtype=np.float16)
    data = np.zeros(blocks * 32, dtype=np.int8)
    for b in range(blocks):
        chunk = arr[b * 32 : min((b + 1) * 32, arr.size)]
        amax = float(np.max(np.abs(chunk))) if chunk.size else 0.0
        scale = np.float16(amax / 127.0 if amax > 0 else 0.0)
        scales[b] = scale
        sf = float(scale.astype(np.float32))
        if sf > 0:
            data[b * 32 : b * 32 + chunk.size] = np.clip(np.rint(chunk / sf), -127, 127).astype(np.int8)
    return {"name": name, "shape": list(tensor.shape), "scales": scales, "data": data}


def write_q8_cache(path: Path, tensors: Iterable[Dict]) -> None:
    tensors = list(tensors)
    with path.open("wb") as f:
        f.write(b"Q8M1")
        f.write(struct.pack("<II", 1, len(tensors)))
        for t in tensors:
            name = t["name"].encode("utf-8")
            shape = list(t["shape"])
            f.write(struct.pack("<H", len(name)))
            f.write(name)
            f.write(struct.pack("<B", len(shape)))
            for dim in shape:
                f.write(struct.pack("<I", int(dim)))
            scales = np.asarray(t["scales"], dtype=np.float16)
            data = np.asarray(t["data"], dtype=np.int8)
            f.write(struct.pack("<Q", len(scales)))
            f.write(scales.astype("<f2").tobytes())
            f.write(data.tobytes())


def export_state_dict_q8(path: Path, state_dict: Dict[str, torch.Tensor]) -> None:
    write_q8_cache(path, [quantize_tensor(name, tensor) for name, tensor in state_dict.items()])