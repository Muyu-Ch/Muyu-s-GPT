"""Build a compact, disk-backed character corpus without loading all text into RAM."""

import json
from pathlib import Path

import numpy as np
import torch


def load_corpus(path: Path, cache_dir: Path):
    path = Path(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = cache_dir / "tokens.bin"
    metadata_path = cache_dir / "tokens.json"
    source = {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}

    if metadata_path.exists() and tokens_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["source"] == source and tokens_path.stat().st_size == metadata["length"] * metadata["itemsize"]:
            return np.memmap(tokens_path, mode="r", dtype=metadata["dtype"]), metadata["chars"]

    chars = set()
    length = 0
    with path.open("r", encoding="utf-8") as f:
        while chunk := f.read(1_000_000):
            chars.update(chunk)
            length += len(chunk)
    alphabet = sorted(chars)
    if length < 2 or len(alphabet) > 65536:
        raise ValueError("Corpus must contain at least two characters and at most 65536 distinct characters")
    dtype = np.uint8 if len(alphabet) <= 256 else np.uint16
    lookup = {ch: i for i, ch in enumerate(alphabet)}
    tokens = np.memmap(tokens_path, mode="w+", dtype=dtype, shape=(length,))
    offset = 0
    with path.open("r", encoding="utf-8") as f:
        while chunk := f.read(1_000_000):
            values = np.fromiter((lookup[ch] for ch in chunk), dtype=dtype, count=len(chunk))
            tokens[offset : offset + len(chunk)] = values
            offset += len(chunk)
    tokens.flush()
    metadata_path.write_text(json.dumps({"source": source, "length": length, "itemsize": np.dtype(dtype).itemsize,
                                         "dtype": np.dtype(dtype).name, "chars": alphabet}, ensure_ascii=False), encoding="utf-8")
    return np.memmap(tokens_path, mode="r", dtype=dtype), alphabet


def sample_batch(data, block_size: int, batch_size: int, device):
    # Keep the original random-window, next-character training samples.
    ix = torch.randint(len(data) - block_size, (batch_size,))
    starts = ix.tolist()
    x = torch.stack([torch.from_numpy(np.array(data[i : i + block_size], dtype=np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(np.array(data[i + 1 : i + block_size + 1], dtype=np.int64)) for i in starts])
    return x.to(device), y.to(device)
