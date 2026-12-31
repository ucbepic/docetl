"""Regression tests for operation edge cases found by an all-ops smoke run."""

import json
from types import SimpleNamespace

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


def _run_resolve(runner, monkeypatch, names, entity_of, **config):
    """Run resolve with a comparison that is always right. Returns the pairs
    that were compared and the clusters that were sent to be resolved."""
    op = ResolveOperation(
        runner,
        {
            "name": "r",
            "type": "resolve",
            "comparison_prompt": "{{ input1.name }} vs {{ input2.name }}",
            "resolution_prompt": "{% for i in inputs %}{{ i.name }}|{% endfor %}",
            "output": {"schema": {"name": "string"}},
            "blocking_keys": ["id"],
            "compare_batch_size": 1,
            **config,
        },
        "gpt-4o-mini",
        max_threads=2,
    )
    compared, clusters = [], []

    def fake_compare_pair(prompt, model, item1, item2, *args, **kwargs):
        compared.append((item1["name"], item2["name"]))
        return entity_of[item1["name"]] == entity_of[item2["name"]], 0.0, ""

    def fake_call_llm(model, op_type, messages, *args, **kwargs):
        clusters.append(set(messages[0]["content"].strip("|").split("|")))
        return SimpleNamespace(response=None, total_cost=0.0, validated=False)

    monkeypatch.setattr(op, "compare_pair", fake_compare_pair)
    monkeypatch.setattr(runner.api, "call_llm", fake_call_llm)
    op.execute([{"id": i, "name": name} for i, name in enumerate(names)])
    return compared, clusters


def test_resolve_compares_pair_of_merged_item_when_root_pair_is_not_blocked(
    runner, monkeypatch
):
    """Blocking proposes (Bob Smith, Robert Smith) and (Robert Smith, Robert
    Smyth), but not (Bob Smith, Robert Smyth). The first match merges Robert
    Smith into Bob Smith's cluster, and the second pair must still be compared."""
    names = ["Bob Smith", "Robert Smith", "Robert Smyth"]

    compared, clusters = _run_resolve(
        runner,
        monkeypatch,
        names,
        dict.fromkeys(names, "same person"),
        blocking_conditions=[
            "input1['name'].split()[0] == input2['name'].split()[0]",
            "input1['name'].split()[1] == input2['name'].split()[1]",
        ],
    )

    assert compared == [
        ("Bob Smith", "Robert Smith"),
        ("Robert Smith", "Robert Smyth"),
    ]
    assert clusters == [set(names)]


def test_resolve_compares_two_clusters_only_once(runner, monkeypatch):
    """Without blocking, once a and a2 are merged and a was found different
    from b, the pairs (a2, b) and (a2, b2) have a known answer."""
    entity_of = {"a": "A", "a2": "A", "b": "B", "b2": "B"}

    compared, clusters = _run_resolve(
        runner, monkeypatch, ["a", "a2", "b", "b2"], entity_of
    )

    assert compared == [("a", "a2"), ("a", "b"), ("a", "b2"), ("b", "b2")]
    assert {frozenset(c) for c in clusters} == {
        frozenset({"a", "a2"}),
        frozenset({"b", "b2"}),
    }
