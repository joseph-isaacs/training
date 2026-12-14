# Changing the training mixture every 100 steps

## One step at a time with a prepared scan

For eight random spans per step, use `VortexSplitLoader`. It prepares the
token projection once. When the sampler requests a row, the loader finds
the corresponding split and opens a NumPy view of its values on first
use. It copies just the requested rows into the output in draw order,
including duplicates. This avoids sorting IDs, converting an index array
through Python and Arrow, and planning an indexed scan on every step.
The sampling policy still changes every 100 steps. No future batch is
requested.

| Cache per loader | Vortex split views | Plain Parquet | Zstd Parquet |
|---|---:|---:|---:|
| 8 MiB | 266.7 | 348.1 | 452.1 |
| 32 MiB | 100.6 | 314.7 | 425.1 |

With 8 MiB of cache, Vortex loaded one step **1.31× faster than plain
Parquet** and **1.70× faster than Zstd Parquet**. Median training
throughput was similar at 48,921, 48,618 and 47,978 input tokens/s
respectively on the M3 Max.

Numbers are median **input microseconds per step** across three shuffled
trials of 300 optimizer steps, including cache misses. The benchmark
excludes initial file open and scan preparation for this loader.
All 18 trials matched the original input hash and validation losses.
[Raw one-step measurements](small-read-results.jsonl)

Each Vortex split here contains 8,192 rows (1 MiB of uncompressed
uint8 values). A cache hit reuses the view over the mapped data.
Each Parquet group contains 128 rows (16 KiB decoded). With an 8 MiB
budget, the two LRU caches hold eight split views and 512 decoded row
groups respectively. The 32 MiB comparison lets each cache hold the
whole token payload, with just 32 distinct Vortex splits versus 2,048
Parquet groups to visit. These budgets cover logical token bytes,
excluding Python objects, file metadata and the OS page cache.

This is a comparison of two local loaders with different layouts.
With compressed Vortex values, a miss could require decoding an entire
split. For larger windows the original indexed scan can fetch the
requested rows in one call.

After preparing the dataset with the commands below, reproduce the
one-step comparison with

```bash
python curriculum.py ./corpus --small-reads --cache-mib 8 --repeats 3 --output small-8.jsonl
python curriculum.py ./corpus --small-reads --cache-mib 32 --repeats 3 --output small-32.jsonl
```

### Native segment cache versus mapped views

We also ran the same prepared scan with `memory_map=False` and a fresh
`vx.SegmentCache` per trial. This disables the Python view cache so that
views cannot keep evicted segments alive. Each request still builds a
NumPy view from the split, even when the native segment is cached.

| Cache budget | Native segment cache, µs/step | Final segment entries | mmap with cached views, µs/step |
|---|---:|---:|---:|
| 8 MiB | 843.3 | 7 | 266.7 |
| 32 MiB | 316.7 | 31 | 100.6 |
| 33 MiB | 287.5 | 33 | — |

At 33 MiB, the cache held 33,560,560 bytes, just 6,128 bytes over 32 MiB.
The entries include metadata. Entry counts measure final occupancy. A separate mmap control without cached views took 281.7 µs/step.
The native cache and mmap both benefit from a warm OS page cache.

[Native segment and mmap control trials](segment-cache-results.jsonl)
use the same input tensor hashes and validation losses as the original
benchmark. Reproduce the native trials and the zero-view-cache control
with the following commands. The last command also runs Parquet.

```bash
for size in 8 32 33; do
  python curriculum.py ./corpus --segment-cache --cache-mib "$size" --repeats 3 --output "segments-$size.jsonl"
done
python curriculum.py ./corpus --small-reads --cache-mib 0 --repeats 3 --output no-views.jsonl
```

## Original indexed scan

**The fetch window changed the winner.** For one step at a time, plain
Parquet took 355 µs versus 525 µs for Vortex. With one fetch per 100-step
policy, Vortex took 14.5 µs per step, **10.2× faster** than plain Parquet
and **18.2× faster** than Zstd Parquet for input loading. This comparison
includes the Python loaders and their different physical representations.

![Time to load inputs with one-step and 100-step windows](curriculum.svg)

**Training throughput was similar.** The 100-step Vortex runs ranged from
46.9k to 50.5k tokens/s, overlapping both Parquet variants. The median
advantage over plain Parquet was 0.6%. Compute dominated this small CPU
training run.

| Backend | Load µs/step, fetch 1 | Load µs/step, fetch 100 | Train tokens/s, fetch 1 | Train tokens/s, fetch 100 |
|---|---:|---:|---:|---:|
| Vortex | 524.7 | 14.5 | 47,505 | 48,766 |
| Parquet plain | 355.0 | 148.3 | 48,078 | 48,486 |
| Parquet Zstd | 458.5 | 264.6 | 47,863 | 47,539 |
| Prepacked Parquet including rebuild | — | 270.6 | — | 48,575 |
| LanceDB | 1,037.3 | 94.3 | 47,284 | 50,138 |
| MosaicML MDS | 305.3 | 131.5 | 48,829 | 49,853 |
| Dense mmap | 92.9 | 8.9 | 49,037 | 50,602 |

Reading and tensorizing an already packed Parquet window took **5.25 µs**
per step. The full cost above includes selecting and repacking when the
policy changes. Different access patterns answer different questions.

Medians of three trials on an Apple M3 Max with 96 GB RAM, macOS 27.0,
Python 3.12.11 and local storage. The source was a FineWeb shard
(`002_00000.vortex`, 1,046,629 rows). We prepared 262,144 training spans.
Token files were 32.0 MiB for Vortex, 32.2 MiB for plain Parquet and
18.0 MiB for Zstd Parquet, plus a shared 2.3 MiB index. This fits in RAM.
Results do not establish performance on object storage, GPUs, a full-size
corpus or longer subword-tokenized documents.

All 39 runs produced the same SHA-256 over input tensors and the same
validation losses. The mean held-out loss fell from 5.563 to 3.027, 2.820
and 2.760 after each 100-step interval. The short-document sampling
probability changed from 49.82% to 49.33% to 50.04%. The changes in
quality threshold and context length were larger than the weight shifts.
[Raw timings, policies, hashes and losses](curriculum-results.jsonl)

## Reproduce the experiment

Run from `examples/llm_pretraining` with a local FineWeb shard containing
`text`, `language_score` and `token_count`. Use a new output directory for
preparation. The training runs reuse those files.

```bash
uv venv --python 3.12 .venv-curriculum
source .venv-curriculum/bin/activate
uv pip install -r curriculum-requirements.txt pytest
python -m pytest -q test_curriculum.py

python curriculum.py ./corpus --source /path/to/002_00000.vortex \
  --rows 262144 --repeats 3 --output main.jsonl
python curriculum.py ./corpus --batched-controls --repeats 3 --output controls.jsonl
```

A local `.parquet` shard also works as the input to preparation. Omit
`--source` to reuse an existing prepared directory. Both runs train the
same model from scratch for each trial. They shuffle the order of the
loaders within each repeat. The second command runs the three additional
100-step controls. Each output file must be new.

## Loading a batch

```python
from pathlib import Path
import numpy as np
from curriculum_loaders import CurriculumDataset, VortexLoader

root = Path("corpus")
with np.load(root / "index.npz") as index:
    dataset = CurriculumDataset(
        VortexLoader(root / "tokens.vortex"), index["quality"], index["strata"], seed=1234
    )

batches = (
    dataset.filter(threshold=0.94)
    .sample(weights=[0.45, 0.55], steps=100)
    .pack(context_length=256)
    .to_torch()
)
assert batches.shape == (100, 4, 256)
```

For one step per request, substitute `VortexSplitLoader` for `VortexLoader`
and set `steps=1`. Both classes live in `curriculum_loaders.py`.

This API lives in the example. Every backend filters the same in-memory
metadata index and samples with replacement. The indexed Vortex loader reads the sorted,
unique row IDs with a single indexed scan and restores draw order and
duplicates. A window of 100 amortizes one request over 800 spans without
looking past the next policy change.

## Workload

- Each training document contributes its first 128 UTF-8 bytes as token
  IDs. Documents shorter than that are skipped. A step concatenates eight
  sampled spans without separators and reshapes them into 1,024 input
  tokens. Longer contexts can cross document boundaries.
- FineWeb language confidence serves as a quality proxy. The two strata
  are documents below and at least 400 source tokens long. The first 16
  eligible documents per stratum are reserved for validation.
- A fresh copy of the example's tiny GPT (4 layers, 4 heads, width 128)
  trains with AdamW at 0.001, seed 1234 and two PyTorch CPU threads.
  The model predicts the next byte within each sequence. Validation
  always uses 128-byte sequences. At steps 0, 100 and 200, the softmax
  of the two held-out losses sets the sampling probabilities. The
  scheduled quality cutoffs are 0.90, 0.94 and 0.96, reduced by 0.03 if
  mean validation loss rose. Context lengths are 128, 256 and 512.
- For random-access Parquet, PyArrow memory maps the file, reuses its
  footer, sorts draws by row group and caches 512 decoded groups (8 MiB).
  Each group has 128 fixed-size binary rows. We measure both plain and
  Zstd pages with dictionaries disabled. Vortex and LanceDB use fixed-size
  lists of uint8. LanceDB uses ordered offset takes, MosaicML uses local
  MDS shards via LocalDataset, and NumPy maps a dense uint8 matrix.
- Prepacked Parquet gathers the next 100 steps from Zstd Parquet, writes
  a sequential file at the current context length, then reads it into
  Torch. This measures the cost of adapting the packs. The separate
  sequential time assumes that the packs are already available.
- Load time includes filtering, drawing, fetching, packing and conversion
  to CPU tensors. Training time adds forward, backward and optimizer steps.
  Both exclude initial conversion, opening the stores, model construction,
  validation, policy calculation and hashing. There is no overlap between
  loading and compute. The benchmark leaves OS caches intact.
