"""Random access to equal-length UTF-8 byte spans, with a shared sampling index."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from streaming import LocalDataset, MDSWriter

import vortex as vx

SPAN = 128
GROUP = 128
TOKENS = 1024


def prepare(source: str, root: Path, rows: int):
    """Use one span per document and keep the first 16 per stratum for validation."""
    root.mkdir(parents=True, exist_ok=False)
    spans = np.empty((rows, SPAN), dtype=np.uint8)
    quality = np.empty(rows)
    strata = np.empty(rows, dtype=np.uint8)
    validation = [[], []]
    n = 0
    columns = ["text", "language_score", "token_count"]
    if source.endswith(".parquet"):
        batches = pq.ParquetFile(source).iter_batches(batch_size=4096, columns=columns)
    else:
        batches = vx.open(source).to_arrow(columns, batch_size=4096, concurrency=1)
    for batch in batches:
        for text, score, count in zip(*(col.to_pylist() for col in batch.columns)):
            if not text or score is None or count is None:
                continue
            prefix = text[:SPAN].encode()[:SPAN]
            if len(prefix) < SPAN:
                continue
            group = int(count >= 400)
            span = np.frombuffer(prefix, dtype=np.uint8)
            if len(validation[group]) < 16:
                validation[group].append(span)
                continue
            spans[n], quality[n], strata[n] = span, score, group
            n += 1
            if n == rows:
                break
        if n == rows:
            break
    if n < rows or any(len(v) < 16 for v in validation):
        raise ValueError("Insufficient eligible documents for training and validation")

    np.savez(root / "index.npz", quality=quality, strata=strata, validation=validation)
    np.save(root / "tokens.npy", spans)
    table = pa.table({"tokens": pa.FixedSizeListArray.from_arrays(pa.array(spans.ravel()), SPAN)})
    vx.io.write(table, str(root / "tokens.vortex"))
    lancedb.connect(str(root / "db")).create_table("tokens", data=table)
    # Fixed-size binary avoids Parquet's nested list levels and widening uint8 to int32.
    binary = pa.Array.from_buffers(pa.binary(SPAN), n, [None, pa.py_buffer(spans)])
    for codec in ("zstd", "none"):
        pq.write_table(
            pa.table({"tokens": binary}),
            root / f"{codec}.parquet",
            row_group_size=GROUP,
            compression=codec,
            use_dictionary=False,
            write_statistics=False,
        )
    with MDSWriter(out=str(root / "mds"), columns={"tokens": "bytes"}) as writer:
        for row in spans:
            writer.write({"tokens": row.tobytes()})


def list_values(table):
    return table.column("tokens").combine_chunks().values.to_numpy().reshape(-1, SPAN)


class VortexLoader:
    def __init__(self, path):
        self.file = vx.open(str(path), memory_map=True)

    def __call__(self, ids):
        # Indexed scans require strictly increasing indices. Restore draw order and duplicates.
        unique, inverse = np.unique(ids, return_inverse=True)
        indices = vx.array(pa.array(unique, type=pa.uint64()))
        return list_values(self.file.to_arrow(["tokens"], indices=indices).read_all())[inverse]


class VortexSplitLoader:
    """Gather small batches from token splits using mapped views or the native segment cache."""

    def __init__(self, path, cache_mib=8, *, segment_cache=False):
        if segment_cache:
            # Each run owns a fresh cache and opens just this immutable file.
            self.cache = vx.SegmentCache(cache_mib << 20)
            self.file = vx.open(str(path), memory_map=False, segment_cache=self.cache, cache_key="tokens")
        else:
            self.file = vx.open(str(path), memory_map=True)
        self.splits = self.file.splits()
        self.ends = np.array([end for _, end in self.splits])
        scan = self.file.to_repeated_scan(vx.expr.column("tokens"))
        largest = max(end - start for start, end in self.splits) * SPAN

        def read(bounds):
            # The prepared corpus has non-null, fixed-size lists of uint8.
            column = scan.execute(row_range=bounds).read_all().to_arrow_array()
            values = column.values.to_numpy()
            start = column.offset * SPAN
            return values[start : start + len(column) * SPAN].reshape(-1, SPAN)

        # Avoid retaining views that would pin segments after eviction.
        self.read = read if segment_cache else lru_cache(maxsize=(cache_mib << 20) // largest)(read)

    def __call__(self, ids):
        result = np.empty((len(ids), SPAN), dtype=np.uint8)
        parts = self.ends.searchsorted(ids, side="right").tolist()
        for row, (part, index) in enumerate(zip(parts, ids.tolist())):
            bounds = self.splits[part]
            result[row] = self.read(bounds)[index - bounds[0]]
        return result


class ParquetLoader:
    def __init__(self, path, cache_mib=8):
        self.file = pq.ParquetFile(path, memory_map=True)
        self.read = lru_cache(maxsize=(cache_mib << 20) // (GROUP * SPAN))(self._read)

    def _read(self, group):
        data = self.file.read_row_group(group, columns=["tokens"], use_threads=False)
        return np.frombuffer(data.column(0).chunk(0).buffers()[1], np.uint8).reshape(-1, SPAN)

    def __call__(self, ids):
        # Group the reads so that even a window larger than the cache decodes each group once.
        order = ids.argsort()
        result = np.empty((len(ids), SPAN), dtype=np.uint8)
        last = -1
        for i in order:
            group, offset = divmod(int(ids[i]), GROUP)
            if group != last:
                page = self.read(group)
                last = group
            result[i] = page[offset]
        return result


def open_loader(root, name, cache_mib=8):
    if name in ("vortex-splits", "vortex-segments"):
        return VortexSplitLoader(root / "tokens.vortex", cache_mib, segment_cache=name == "vortex-segments")
    if name == "vortex":
        return VortexLoader(root / "tokens.vortex")
    if name in ("parquet", "prepacked"):
        return ParquetLoader(root / "zstd.parquet", cache_mib)
    if name == "plain":
        return ParquetLoader(root / "none.parquet", cache_mib)
    if name == "lancedb":
        table = lancedb.connect(str(root / "db")).open_table("tokens")
        return lambda ids: list_values(table.take_offsets(ids.tolist(), preserve_order=True).to_arrow())
    if name == "mds":
        data = LocalDataset(local=str(root / "mds"))
        return lambda ids: np.frombuffer(b"".join(data[int(i)]["tokens"] for i in ids), np.uint8).reshape(-1, SPAN)
    if name == "mmap":
        return np.load(root / "tokens.npy", mmap_mode="r").__getitem__
    raise ValueError(name)


@dataclass
class Packed:
    rows: np.ndarray
    context: int

    def to_torch(self):
        return torch.from_numpy(self.rows.astype(np.int64)).view(-1, TOKENS // self.context, self.context)


@dataclass
class Sample:
    read: Callable[[np.ndarray], np.ndarray]
    ids: np.ndarray

    def pack(self, context_length):
        if context_length < SPAN or TOKENS % context_length:
            raise ValueError("Context must divide the token budget and fit a span")
        return Packed(self.read(self.ids), context_length)


class CurriculumDataset:
    def __init__(self, read, quality, strata, seed):
        self.read = read
        self.quality = quality
        self.strata = strata
        self.rng = np.random.default_rng(seed)
        self.threshold = None

    def filter(self, threshold):
        if threshold != self.threshold:
            valid = self.quality >= threshold
            pools = [np.flatnonzero(valid & (self.strata == i)) for i in range(2)]
            if any(len(pool) == 0 for pool in pools):
                raise ValueError("Quality threshold leaves an empty sampling pool")
            self.pools = pools
            self.threshold = threshold
        return self

    def sample(self, weights, steps=1):
        """Draw a stratum by weight, then a document uniformly with replacement."""
        # Draw pairs so the same seed gives the same stream for any fetch window.
        draws = self.rng.random((steps * (TOKENS // SPAN), 2))
        first, second = weights
        if min(first, second) < 0 or not 0 < first + second < float("inf"):
            raise ValueError("Expected two finite non-negative weights with a positive sum")
        groups = draws[:, 0] >= first / (first + second)
        ids = np.empty(len(groups), dtype=np.int64)
        for group, pool in enumerate(self.pools):
            mask = groups == group
            ids[mask] = pool[(draws[mask, 1] * len(pool)).astype(np.int64)]
        return Sample(self.read, ids)
