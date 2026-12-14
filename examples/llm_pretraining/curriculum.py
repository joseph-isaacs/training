"""Train the example GPT on exactly the same adaptive curriculum through each loader."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from curriculum_loaders import TOKENS, CurriculumDataset, Packed, open_loader, prepare
from model import make_model

INTERVAL = 100
CONTEXTS = (128, 256, 512)
SEED = 1234
RUNS = [(name, 1) for name in ("vortex", "parquet", "plain", "lancedb", "mds", "mmap")]
RUNS += [(name, INTERVAL) for name in ("vortex", "parquet", "plain", "prepacked")]
BATCHED_CONTROLS = [(name, INTERVAL) for name in ("lancedb", "mds", "mmap")]
SMALL_READS = [(name, 1) for name in ("vortex-splits", "plain", "parquet")]


@torch.no_grad()
def validate(model, validation):
    model.eval()
    losses = np.array([model(batch).item() for batch in validation])
    model.train()
    return losses


def policy(stage, losses, previous):
    # Shift probability toward the harder stratum. Tighten the cutoff as loss falls.
    weights = np.exp(losses - losses.max())
    threshold = (0.90, 0.94, 0.96)[stage]
    if previous is not None and losses.mean() > previous.mean():
        threshold -= 0.03
    return threshold, weights / weights.sum(), CONTEXTS[stage]


def round_trip(packed, path):
    """Materialize only the next 100 steps. No prediction of future validation losses."""
    ctx = packed.context
    data = pa.Array.from_buffers(pa.binary(ctx), packed.rows.size // ctx, [None, pa.py_buffer(packed.rows)])
    pq.write_table(pa.table({"tokens": data}), path, use_dictionary=False, compression="zstd")
    start = perf_counter()
    with pq.ParquetFile(path, memory_map=True) as file:
        col = file.read(use_threads=False).column(0).chunk(0)
        tensor = Packed(np.frombuffer(col.buffers()[1], np.uint8), ctx).to_torch()
    return tensor, perf_counter() - start


def train(root, name, window, index, tmp, cache_mib=8):
    model = make_model("tiny", 256, max(CONTEXTS), seed=SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    validation = torch.tensor(index["validation"], dtype=torch.long)
    dataset = CurriculumDataset(open_loader(root, name, cache_mib), index["quality"], index["strata"], SEED)
    digest = hashlib.sha256()
    losses = validate(model, validation)
    initial = losses.tolist()
    previous = None
    stages = []
    for stage in range(len(CONTEXTS)):
        threshold, weights, ctx = policy(stage, losses, previous)
        previous = losses
        load = compute = sequential = 0.0
        for _ in range(0, INTERVAL, window):
            start = perf_counter()
            packed = dataset.filter(threshold).sample(weights=weights, steps=window).pack(context_length=ctx)
            if name == "prepacked":
                batches, read_time = round_trip(packed, tmp / "packed.parquet")
                sequential += read_time
            else:
                batches = packed.to_torch()
            load += perf_counter() - start
            digest.update(batches.numpy())
            start = perf_counter()
            for batch in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = model(batch)
                loss.backward()
                optimizer.step()
            compute += perf_counter() - start
        losses = validate(model, validation)
        stages.append(
            dict(
                threshold=threshold,
                weights=weights.tolist(),
                context=ctx,
                validation=losses.tolist(),
                load_s=load,
                compute_s=compute,
                sequential_s=sequential,
            )
        )
    cache_stats = {}
    if name == "vortex-segments":
        cache = dataset.read.cache
        cache_stats = dict(segment_bytes=cache.size_bytes, segment_entries=cache.entry_count)
    return dict(
        **cache_stats,
        loader=name,
        cache_mib=cache_mib,
        window=window,
        sha256=digest.hexdigest(),
        stages=stages,
        initial=initial,
        load_s=sum(s["load_s"] for s in stages),
        train_s=sum(s["load_s"] + s["compute_s"] for s in stages),
    )


def report(results, runs):
    print("loader window  load ms/step  input ktok/s  training ktok/s")
    steps = INTERVAL * len(CONTEXTS)
    for name, window in runs:
        trials = [r for r in results if (r["loader"], r["window"]) == (name, window)]
        if not trials:
            continue
        load = median(r["load_s"] for r in trials)
        train_time = median(r["train_s"] for r in trials)
        print(
            f"{name:10} {window:3} {1000 * load / steps:10.4f} {steps * TOKENS / load / 1000:12.1f}"
            f" {steps * TOKENS / train_time / 1000:13.2f}"
        )
        if name == "prepacked":
            seq = median(sum(s["sequential_s"] for s in r["stages"]) for r in trials)
            print(f"  sequential read + tensor only: {1000 * seq / steps:.5f} ms/step")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", help="Prepare a fresh dataset from a FineWeb Vortex or Parquet shard")
    parser.add_argument("--rows", type=int, default=262144)
    parser.add_argument("--repeats", type=int, default=3)
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument(
        "--segment-cache",
        dest="runs",
        action="store_const",
        const=[("vortex-segments", 1)],
        help="Run one-step Vortex reads with the native segment cache and no memory mapping",
    )
    suites.add_argument(
        "--small-reads",
        dest="runs",
        action="store_const",
        const=SMALL_READS,
        help="Compare one-step Vortex split reads with both Parquet codecs",
    )
    suites.add_argument(
        "--batched-controls",
        dest="runs",
        action="store_const",
        const=BATCHED_CONTROLS,
        help="Run the extra 100-step LanceDB, MDS and mmap comparisons",
    )
    parser.set_defaults(runs=RUNS)
    parser.add_argument(
        "--cache-mib",
        type=int,
        default=8,
        help="Cache budget for Parquet groups, Vortex split views or native segments",
    )
    parser.add_argument("--output", type=Path, default=Path("curriculum.jsonl"))
    args = parser.parse_args()
    if args.source:
        prepare(args.source, args.root, args.rows)
    torch.set_num_threads(2)
    with np.load(args.root / "index.npz") as file:
        index = dict(file)
    results = []
    with tempfile.TemporaryDirectory() as tmp, args.output.open("x") as out:
        for repeat in range(args.repeats):
            order = args.runs.copy()
            random.Random(SEED + repeat).shuffle(order)
            for name, window in order:
                result = train(args.root, name, window, index, Path(tmp), args.cache_mib)
                if results and result["sha256"] != results[0]["sha256"]:
                    raise RuntimeError(f"Batch mismatch for {name} at window {window}")
                results.append(result)
                print(json.dumps(dict(repeat=repeat, **result)), file=out, flush=True)
                print(repeat, name, window, result["load_s"], result["train_s"], flush=True)
            report(results, args.runs)


if __name__ == "__main__":
    main()
