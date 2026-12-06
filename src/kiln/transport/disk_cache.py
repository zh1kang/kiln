"""mmap-backed .kiln shard cache for offline multi-epoch distillation at zero teacher cost."""

from __future__ import annotations

import mmap
import os
import struct
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch

from kiln.format.header import HEADER_BYTES, KilnSlabHeader
from kiln.format.slab import KilnSparseBatch

_INDEX_ENTRY = struct.Struct("<QQQ")  # (batch_id, byte_offset, byte_length)


class DiskSlabWriter:
    """Append-only binary writer storing raw KilnSparseBatch slabs + offset index."""

    def __init__(self, cache_dir: str | Path, shard_name: str = "shard_000") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.data_path = self.cache_dir / f"{shard_name}.kiln"
        self.index_path = self.cache_dir / f"{shard_name}.idx"
        self._data_f = open(self.data_path, "wb")
        self._idx_f = open(self.index_path, "wb")
        self._offset = 0
        self.count = 0

    def write(self, batch: KilnSparseBatch) -> int:
        raw = batch.valid_slab_bytes().detach().cpu().numpy().tobytes()
        nbytes = len(raw)
        self._data_f.write(raw)
        self._idx_f.write(_INDEX_ENTRY.pack(batch.header.batch_id, self._offset, nbytes))
        self._offset += nbytes
        self.count += 1
        return nbytes

    def close(self) -> None:
        self._data_f.flush()
        self._idx_f.flush()
        self._data_f.close()
        self._idx_f.close()

    def __enter__(self) -> "DiskSlabWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class DiskSlabReader:
    """Zero-copy mmap reader for offline cached .kiln shards."""

    def __init__(
        self,
        cache_dir: str | Path,
        shard_name: str = "shard_000",
        device: torch.device | str = "cpu",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.data_path = self.cache_dir / f"{shard_name}.kiln"
        self.index_path = self.cache_dir / f"{shard_name}.idx"
        self.device = torch.device(device)

        self._entries: list[tuple[int, int, int]] = []
        self._by_batch_id: dict[int, int] = {}
        raw_idx = self.index_path.read_bytes()
        for pos in range(0, len(raw_idx), _INDEX_ENTRY.size):
            bid, off, length = _INDEX_ENTRY.unpack_from(raw_idx, pos)
            self._by_batch_id[bid] = len(self._entries)
            self._entries.append((bid, off, length))

        self._fd = open(self.data_path, "rb")
        file_size = os.path.getsize(self.data_path)
        self._mm: Optional[mmap.mmap] = (
            mmap.mmap(self._fd.fileno(), 0, access=mmap.ACCESS_READ) if file_size > 0 else None
        )

    def __len__(self) -> int:
        return len(self._entries)

    def read_at(self, index: int) -> KilnSparseBatch:
        if self._mm is None:
            raise IndexError("Empty DiskSlabReader.")
        _, off, length = self._entries[index]
        view = memoryview(self._mm)[off : off + length]
        header = KilnSlabHeader.unpack(view[:HEADER_BYTES])
        arr = np.frombuffer(view, dtype=np.uint8).copy()
        slab = torch.from_numpy(arr).to(self.device, non_blocking=self.device.type == "cuda")
        return KilnSparseBatch.from_slab(slab, header=header)

    def read_batch_id(self, batch_id: int) -> KilnSparseBatch:
        return self.read_at(self._by_batch_id[batch_id])

    def __iter__(self) -> Iterator[KilnSparseBatch]:
        for i in range(len(self)):
            yield self.read_at(i)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        self._fd.close()

    def __enter__(self) -> "DiskSlabReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
