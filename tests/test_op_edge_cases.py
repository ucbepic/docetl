"""Regression tests for operation edge cases found by an all-ops smoke run."""

import json
from types import SimpleNamespace

import pytest

from docetl.operations.equijoin import EquijoinOperation
from docetl.operations.extract import ExtractOperation
from docetl.operations.link_resolve import LinkResolveOperation
from docetl.operations.reduce import ReduceOperation
from docetl.operations.resolve import ResolveOperation


def test_link_resolve_noop_when_all_links_canonical():
    """Every link already points at an existing id: the op must return the
    data unchanged instead of feeding empty arrays to the similarity code."""
    runner = SimpleNamespace(config={}, api=None, is_cancelled=False)
    op = LinkResolveOperation(
        runner,
        {
            "name": "lr",
            "type": "link_resolve",
            "id_key": "title",
            "link_key": "related_to",
            "comparison_prompt": "Does {{ link_value }} refer to {{ id_value }}? {{ item }}",
            "blocking_threshold": 0.7,
        },
        "gpt-4o-mini",
        max_threads=2,
    )
    data = [
        {"title": "Apple", "related_to": ["Apple Inc"]},
        {"title": "Apple Inc", "related_to": []},
        {"title": "Banana", "related_to": ["Apple"]},
    ]
    out, cost = op.execute(data)
    assert out == data
    assert cost == 0


def _link_resolve_with_fake_llm(monkeypatch, embedded, **config):
    """A link_resolve op whose LLM matches "Aple" to "Apple" at $1 per
    comparison, and whose embedding calls cost $0.25 each."""

    def fake_embeddings(items, sampling_config, api):
        embedded.extend(item["key"] for item in items)
        return [[1.0, 0.0] for _ in items], 0.25

    monkeypatch.setattr(
        "docetl.operations.link_resolve.get_embeddings_for_clustering",
        fake_embeddings,
    )

    def call_llm(messages, **kwargs):
        is_same = messages[0]["content"] == "Aple = Apple"
        return SimpleNamespace(response=is_same, total_cost=1.0, validated=True)

    api = SimpleNamespace(
        call_llm=call_llm,
        parse_llm_response=lambda response, **kwargs: [{"is_same": response}],
    )
    return LinkResolveOperation(
        SimpleNamespace(config={}, api=api, is_cancelled=False),
        {
            "name": "lr",
            "type": "link_resolve",
            "id_key": "title",
            "link_key": "related_to",
            "comparison_prompt": "{{ link_value }} = {{ id_value }}",
            **config,
        },
        "gpt-4o-mini",
        max_threads=2,
    )


def test_link_resolve_cost_includes_embeddings(monkeypatch):
    op = _link_resolve_with_fake_llm(monkeypatch, [], blocking_threshold=0.7)

    out, cost = op.execute(
        [
            {"title": "Apple", "related_to": []},
            {"title": "Banana", "related_to": ["Aple"]},
        ]
    )

    assert out[1]["related_to"] == ["Apple"]
    # 2 comparisons at $1, and 2 embedding calls (ids, links) at $0.25.
    assert cost == 2.5


def test_link_resolve_without_threshold_compares_every_pair(monkeypatch):
    """Answering yes to "continue without blocking?" must run the operation,
    with no embeddings: there is no threshold to compare them to."""
    monkeypatch.setattr(
        "docetl.operations.link_resolve.Confirm.ask", lambda *args, **kwargs: True
    )
    embedded = []
    op = _link_resolve_with_fake_llm(monkeypatch, embedded)

    out, cost = op.execute(
        [
            {"title": "Apple", "related_to": []},
            {"title": "Banana", "related_to": ["Aple"]},
        ]
    )

    assert out[1]["related_to"] == ["Apple"]
    assert cost == 2.0
    assert embedded == []


def test_equijoin_embedding_fallback_is_an_embedding_model():
    """The auto-blocking path must never fall back to the chat default_model
    for embeddings (embedding endpoints reject chat models)."""

    class CaptureAPI:
        def __init__(self):
            self.embed_models = []

        def gen_embedding(self, model, input):
            self.embed_models.append(model)
            texts = json.loads(input) if isinstance(input, str) else input
            return {"data": [{"embedding": [1.0, 0.0]} for _ in texts]}

        def call_llm(self, model, op_type, messages, schema, **kwargs):
            key = next(iter(schema.keys()))
            return SimpleNamespace(response={key: True}, total_cost=0.0)

    api = CaptureAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    op = EquijoinOperation(
        runner,
        {
            "name": "j",
            "type": "equijoin",
            "comparison_prompt": "Related? {{ left.a }} {{ right.b }}",
            "blocking_threshold": 0.1,
        },
        "gpt-4o-mini",  # chat default_model — must NOT be used for embeddings
        max_threads=2,
    )
    out, _ = op.execute([{"a": "x"}], [{"b": "y"}])
    assert api.embed_models, "embedding blocking path did not run"
    assert all(m == "text-embedding-3-small" for m in api.embed_models), api.embed_models


def test_extract_line_ranges_keep_spaces_between_wrapped_lines():
    """The line-number strategy wraps the text at 80 characters between words.
    Text extracted across several lines must not glue the last word of a line
    to the first word of the next, while a long word cut in two stays whole."""
    long_word = "https://example.com/" + "a" * 100
    text = " ".join(f"word{i}" for i in range(30)) + " " + long_word + " end"

    class LineRangeAPI:
        def call_llm(self, *args, **kwargs):
            return SimpleNamespace(response=None, total_cost=0.0)

        def parse_llm_response(self, *args, **kwargs):
            return [{"line_ranges": [{"start_line": 1, "end_line": 6}]}]

    runner = SimpleNamespace(config={}, api=LineRangeAPI(), is_cancelled=False)
    op = ExtractOperation(
        runner,
        {
            "name": "ex",
            "type": "extract",
            "prompt": "Extract everything from {{ input.text }}",
            "document_keys": ["text"],
        },
        "gpt-4o-mini",
        max_threads=2,
    )
    lines = op._reformat_text_with_line_numbers(text).split("\n")
    assert len(lines) == 6  # 3 lines of words, the long word cut in 2, "end"

    out, _ = op.execute([{"text": text}])

    assert out[0]["text_extracted_ex"] == text


@pytest.mark.parametrize(
    "pattern, expected",
    [
        (r"\d{4}-\d{2}-\d{2}", "2024-01-05\n\n2024-03-09"),
        (r"(\d{4})-\d{2}-\d{2}", "2024"),
        # Empty strings (the unused group) are dropped.
        (r"(Jan \d+)|(\d{4}-01-\d{2})", "2024-01-05"),
        (r"(\w+): (\d{4}-\d{2}-\d{2})", "start\n\n2024-01-05\n\nend\n\n2024-03-09"),
    ],
)
def test_extract_regex_strategy(pattern, expected):
    """The regex strategy must render its prompt and apply the LLM's
    patterns, including ones with several capture groups."""
    prompts = []

    class RegexAPI:
        def call_llm(self, *args, **kwargs):
            prompts.append(kwargs["messages"][0]["content"])
            return SimpleNamespace(response=None, total_cost=1.0)

        def parse_llm_response(self, *args, **kwargs):
            return [{"patterns": [pattern]}]

    runner = SimpleNamespace(config={}, api=RegexAPI(), is_cancelled=False)
    op = ExtractOperation(
        runner,
        {
            "name": "ex",
            "type": "extract",
            "prompt": "Extract the dates from {{ input.text }}",
            "document_keys": ["text"],
            "extraction_method": "regex",
            "skip_on_error": False,
        },
        "gpt-4o-mini",
        max_threads=2,
    )

    out, cost = op.execute([{"text": "start: 2024-01-05, end: 2024-03-09"}])

    assert out[0]["text_extracted_ex"] == expected
    assert cost == 1.0
    assert "start: 2024-01-05" in prompts[0]


def test_resolve_compares_every_pair_when_a_batch_is_refilled(runner, monkeypatch):
    """After a merge, pairs whose item is no longer a cluster root are skipped
    and the batch is refilled from later pairs. A refill that overshoots the
    batch size must not drop the extra pairs: they are still to be compared."""
    op = ResolveOperation(
        runner,
        {
            "name": "r",
            "type": "resolve",
            "comparison_prompt": "{{ input1.name }} vs {{ input2.name }}",
            "resolution_prompt": "{{ inputs }}",
            "output": {"schema": {"name": "string"}},
            "blocking_keys": ["id"],
            "compare_batch_size": 2,
        },
        "gpt-4o-mini",
        max_threads=2,
    )
    matches = {frozenset({"a", "a2"}), frozenset({"b", "b2"})}
    compared = []

    def fake_compare_pair(prompt, model, item1, item2, *args, **kwargs):
        compared.append((item1["name"], item2["name"]))
        return frozenset({item1["name"], item2["name"]}) in matches, 0.0, ""

    monkeypatch.setattr(op, "compare_pair", fake_compare_pair)
    monkeypatch.setattr(
        runner.api,
        "call_llm",
        lambda *args, **kwargs: SimpleNamespace(
            response=None, total_cost=0.0, validated=False
        ),
    )
    data = [
        {"id": i, "name": name} for i, name in enumerate(["a", "a2", "c", "b", "b2"])
    ]

    op.execute(data)

    # (a, a2) merges in the first batch, so the pairs with a2 are skipped and
    # the third batch is refilled with (c, b), (c, b2) and (b, b2).
    assert ("b", "b2") in compared
    assert len(compared) == len(set(compared))


def test_reduce_all_key_uses_group_name_and_persists_intermediates():
    """``reduce_key: _all`` puts every row in one group. Its group key must line
    up with ``reduce_keys`` like any other key: no ``"_all": "_"`` value in the
    prompt context or the output, and persisted intermediates are attached."""
    prompts = []

    class FoldAPI:
        def call_llm(self, model, op_type, messages, schema, **kwargs):
            prompts.append(messages[0]["content"])
            return SimpleNamespace(
                response={"summary": "s"}, total_cost=0.0, validated=True
            )

    runner = SimpleNamespace(config={}, api=FoldAPI(), is_cancelled=False)
    op = ReduceOperation(
        runner,
        {
            "name": "r",
            "type": "reduce",
            "reduce_key": "_all",
            "prompt": "{{ reduce_key }} {{ inputs }}",
            "fold_prompt": "{{ reduce_key }} {{ output }} {{ inputs }}",
            "fold_batch_size": 1,
            "output": {"schema": {"summary": "string"}},
            "persist_intermediates": True,
        },
        "gpt-4o-mini",
        max_threads=2,
    )
    out, _ = op.execute([{"t": 1}, {"t": 2}, {"t": 3}])

    assert len(out) == 1
    assert out[0]["_all"] == "_all"
    assert len(out[0]["_r_intermediates"]) == 3
    assert all(p.startswith("{'_all': '_all'}") for p in prompts), prompts
