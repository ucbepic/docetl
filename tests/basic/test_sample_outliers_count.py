"""method_kwargs.samples counts outliers, i.e. rows furthest from the center."""

import json
from types import SimpleNamespace

import pytest

from docetl.operations.sample import SampleOperation


class EmbeddingResponse(dict):
    _completion_cost = 1.0


class OfflineEmbeddings:
    """Embeds a text holding a number as that number on a line."""

    def gen_embedding(self, model, texts):
        return EmbeddingResponse(
            data=[{"embedding": [float(text)]} for text in json.loads(texts)]
        )


def sample_ids(positions, *, groups=None, center="0", **options):
    """Run the operator on rows at the given positions, return the kept row ids."""
    rows = [{"id": index, "x": str(x)} for index, x in enumerate(positions)]
    config = {"name": "outliers", "type": "sample", "method": "outliers"}
    if groups:
        for row, group in zip(rows, groups):
            row["group"] = group
        config["stratify_key"] = "group"
        config["samples_per_group"] = options.pop("samples_per_group", False)
    config["method_kwargs"] = {"embedding_keys": ["x"], **options}
    if center is not None:
        config["method_kwargs"]["center"] = {"x": center}
    runner = SimpleNamespace(config={}, api=OfflineEmbeddings())
    results, _ = SampleOperation(runner, config, "gpt-4o-mini", 1).execute(rows)
    assert all(row in rows for row in results)
    return [row["id"] for row in results]


# Distances from 0 are 5, 1, 9, 3, 7, 2, 8, 4, 6, 10: the three furthest rows
# are ids 9 (10), 2 (9) and 6 (8). Negative positions are just as far away.
POSITIONS = [5, -1, 9, 3, -7, 2, -8, 4, 6, 10]


@pytest.mark.parametrize("samples", [3, 0.3])
def test_keep_true_returns_the_furthest_rows_in_input_order(samples):
    assert sample_ids(POSITIONS, samples=samples, keep=True) == [2, 6, 9]


@pytest.mark.parametrize("samples", [3, 0.3])
@pytest.mark.parametrize("keep", [{"keep": False}, {}])
def test_keep_false_removes_only_the_furthest_rows(samples, keep):
    assert sample_ids(POSITIONS, samples=samples, **keep) == [0, 1, 3, 4, 5, 7, 8]


@pytest.mark.parametrize("samples", [10, 25, 1.0])
def test_as_many_outliers_as_rows(samples):
    assert sample_ids(POSITIONS, samples=samples, keep=True) == list(range(10))
    assert sample_ids(POSITIONS, samples=samples, keep=False) == []


def test_fraction_that_rounds_down_to_no_outliers():
    # int(0.05 * 10) == 0
    assert sample_ids(POSITIONS, samples=0.05, keep=True) == []
    assert sample_ids(POSITIONS, samples=0.05, keep=False) == list(range(10))


def test_ties_go_to_the_earlier_row():
    # Row 3 is furthest; rows 0, 2 and 4 tie for the one remaining place.
    positions = [5, 1, -5, 9, 5, 2]
    assert sample_ids(positions, samples=2, keep=True) == [0, 3]
    assert sample_ids(positions, samples=2, keep=False) == [1, 2, 4, 5]


def test_identical_rows_still_give_the_requested_count():
    assert sample_ids([4, 4, 4, 4, 4], samples=2, keep=True) == [0, 1]
    assert sample_ids([4, 4, 4, 4, 4], samples=2, keep=False) == [2, 3, 4]


def test_custom_center_decides_which_rows_are_furthest():
    # From 10 the distances are 10, 9, 2, 1, 0; from the mean (5.6): 5.6, 4.6,
    # 2.4, 3.4, 4.4.
    positions = [0, 1, 8, 9, 10]
    assert sample_ids(positions, center="10", samples=1, keep=True) == [0]
    assert sample_ids(positions, center="0", samples=1, keep=True) == [4]
    assert sample_ids(positions, center=None, samples=2, keep=True) == [0, 1]


@pytest.mark.parametrize("samples_per_group", [True, False])
def test_stratified_outliers_are_counted_within_each_group(samples_per_group):
    # Group a: ids 0 (1), 2 (9), 4 (2), 6 (3). Group b: 1 (50), 3 (20), 5 (30), 7 (10).
    positions = [1, 50, 9, 20, 2, 30, 3, 10]
    options = {"groups": "abababab", "samples_per_group": samples_per_group}
    assert sample_ids(positions, samples=1, keep=True, **options) == [2, 1]
    assert sample_ids(positions, samples=1, keep=False, **options) == [
        *(0, 4, 6),
        *(3, 5, 7),
    ]


def test_std_cutoff_is_unchanged():
    # Mean 0 and standard deviation 5, so one deviation keeps distances <= 5;
    # a row exactly on the cutoff is not an outlier.
    positions = [-5, 5, 1, -1, 7, -7]
    assert sum(x * x for x in positions) / len(positions) == 25
    assert sample_ids(positions, center=None, std=1, keep=True) == [4, 5]
    assert sample_ids(positions, center=None, std=1, keep=False) == [0, 1, 2, 3]
