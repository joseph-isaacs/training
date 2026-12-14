"""Run offline with pytest test_curriculum.py."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from curriculum import BATCHED_CONTROLS, RUNS, SMALL_READS, policy, round_trip
from curriculum_loaders import SPAN, CurriculumDataset, open_loader, prepare

import vortex as vx


@pytest.fixture(scope="module", params=["parquet", "vortex"])
def corpus(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("curriculum")
    source = root / f"source.{request.param}"
    rows = 333
    write = vx.io.write if request.param == "vortex" else pq.write_table
    write(
        pa.table(
            {
                "text": [f"{i:04}" + "x" * SPAN for i in range(rows)],
                "language_score": [0.8 if i % 3 == 0 else 0.98 for i in range(rows)],
                "token_count": [200, 600] * (rows // 2) + [200],
            }
        ),
        str(source),
    )
    data = root / "data"
    prepare(str(source), data, rows - 32)
    with np.load(data / "index.npz") as index:
        return data, dict(index)


@pytest.mark.parametrize("name", sorted({name for name, _ in RUNS + SMALL_READS} | {"vortex-segments"}))
def test_duplicates_across_groups_and_partial_tail(corpus, name):
    root, index = corpus
    got = open_loader(root, name)(np.array([300, 10, 132, 10, 0]))
    expected = [f"{i:04}".encode() for i in (332, 42, 164, 42, 32)]
    assert [bytes(row[:4]) for row in got] == expected
    assert bytes(index["validation"][1, 0, :4]) == b"0001"


@pytest.mark.parametrize("name,window", RUNS + BATCHED_CONTROLS + [("vortex-splits", 1), ("vortex-segments", 1)])
def test_identical_batches_across_windows(corpus, tmp_path, name, window):
    root, index = corpus

    def dataset(loader):
        return CurriculumDataset(open_loader(root, loader), index["quality"], index["strata"], 42)

    reference = dataset("mmap").filter(0.95).sample([2, 3], 100).pack(256).to_torch()
    data = dataset(name)
    batches = []
    for _ in range(100 // window):
        pack = data.filter(0.95).sample([2, 3], window).pack(256)
        if name == "prepacked":
            batches.append(round_trip(pack, tmp_path / "pack.parquet")[0])
        else:
            batches.append(pack.to_torch())
    assert reference.shape == (100, 4, 256)
    assert torch.equal(reference, torch.cat(batches))


def test_filter_and_weight_update(corpus):
    root, index = corpus
    data = CurriculumDataset(open_loader(root, "vortex"), index["quality"], index["strata"], 1)
    for group, weights in enumerate(([1, 0], [0, 1])):
        ids = data.filter(0.95).sample(weights, 10).ids
        assert np.all(index["strata"][ids] == group)
        assert np.all(index["quality"][ids] >= 0.95)
    with pytest.raises(ValueError, match="empty"):
        data.filter(1.0)
    assert len(data.filter(0.95).sample([1, 0]).ids) == 8


def test_policy_responds_to_validation_loss():
    threshold, weights, context = policy(1, np.array([2.0, 4.0]), np.ones(2))
    assert weights[1] > weights[0]
    assert threshold == pytest.approx(0.91)
    assert context == 256


@pytest.mark.parametrize("name", ["vortex-splits", "vortex-segments"])
def test_split_loader_crosses_boundaries_and_evicts(tmp_path, name):
    rows = 2 * 8192 + 13
    values = np.random.default_rng(43).integers(256, size=(rows, SPAN), dtype=np.uint8)
    tokens = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), SPAN)
    vx.io.write(pa.table({"tokens": tokens}), str(tmp_path / "tokens.vortex"))
    mapped = name == "vortex-splits"
    budget = 1 if mapped else 2
    loader = open_loader(tmp_path, name, cache_mib=budget)
    if mapped:
        assert loader.read.cache_info().currsize == 0
    edge = loader.splits[0][1]
    ids = np.array([edge, edge - 1, rows - 1, edge, 0, rows - 1])
    np.testing.assert_array_equal(loader(ids), values[ids])
    if mapped:
        assert loader.read.cache_info().currsize == 1
    else:
        assert 0 < loader.cache.size_bytes <= budget << 20
    np.testing.assert_array_equal(loader(ids[::-1]), values[ids[::-1]])
