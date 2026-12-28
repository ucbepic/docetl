from unittest.mock import Mock

import pytest

from docetl.optimizers.join_optimizer import JoinOptimizer


def test_embedding_batches_preserve_row_indices_and_cost(monkeypatch):
    runner = Mock()
    optimizer = JoinOptimizer(runner, {"blocking_keys": ["name"]})
    rows = [{"name": str(i)} for i in range(2001)]

    def embed(model, input):
        return {
            "data": [{"embedding": [float(name), 1.0]} for name in input],
            "cost": len(input) * 0.01,
        }

    runner.api.gen_embedding.side_effect = embed
    monkeypatch.setattr(
        "docetl.optimizers.join_optimizer.completion_cost",
        lambda response: response["cost"],
    )

    embeddings, keys, cost = optimizer._compute_embeddings(rows)
    assert keys == ["name"]
    assert embeddings == [[float(i), 1.0] for i in range(len(rows))]
    assert cost == pytest.approx(20.01)

    # The first vector in the second batch belongs to row 2000, not row 0.
    pairs = optimizer._calculate_cross_similarities(embeddings, [[2000.0, 1.0]])
    assert max(pairs, key=lambda pair: pair[2])[:2] == (2000, 0)


def test_incomplete_embedding_batch_cannot_shift_later_rows():
    runner = Mock()
    runner.api.gen_embedding.return_value = {"data": [{"embedding": [1.0]}]}
    optimizer = JoinOptimizer(runner, {})
    with pytest.raises(ValueError, match="Expected 2 embeddings.*got 1"):
        optimizer._compute_embeddings([{"id": "a"}, {"id": "b"}], keys=["id"])
