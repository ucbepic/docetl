"""Offline coverage for topic-based document splitting."""

import itertools
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
import tiktoken

from docetl.operations.gather import GatherOperation
from docetl.operations.split import SplitOperation
from docetl.operations.utils.llm_split import locate_phrase, scan_document


def test_locate_exact():
    assert (
        locate_phrase(
            "Opening. Budget review starts here today.",
            "Budget review starts here today",
            0,
            46,
        )
        == 9
    )


@pytest.fixture(autouse=True)
def offline_tokenizer(monkeypatch):
    path = Path(litellm.__file__).parent / "litellm_core_utils" / "tokenizers"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(path))

    def blocked(*args, **kwargs):
        raise AssertionError("Network access is forbidden in these tests")

    monkeypatch.setattr("socket.socket.connect", blocked)
    monkeypatch.setattr("socket.create_connection", blocked)


@pytest.fixture
def encoder():
    return tiktoken.encoding_for_model("gpt-4o-mini")


@pytest.fixture
def config():
    return {
        "name": "topics",
        "type": "split",
        "split_key": "text",
        "method": "llm",
        "model": "gpt-4o-mini",
        "method_kwargs": {"split_criteria_prompt": "Split by agenda item."},
    }


class FakeAPI:
    def __init__(self, outputs=(), cost=0.25):
        self.outputs = iter(outputs)
        self.calls = []
        self.cost = cost

    def call_llm(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            response=next(self.outputs, {"split_phrases": [], "notes": ""}),
            total_cost=self.cost,
        )

    def parse_llm_response(self, response, **kwargs):
        if isinstance(response, Exception):
            raise response
        return [response]


def operation(config, api=None):
    runner = SimpleNamespace(config={}, api=api or FakeAPI(), is_cancelled=False)
    return SplitOperation(runner, config, "gpt-4o-mini", max_threads=1)


def traversal_config(encoder, **kwargs):
    return {
        "encoder": encoder,
        "window_tokens": 20,
        "overlap_tokens": 3,
        "max_chunk_tokens": 1000,
        **kwargs,
    }


@pytest.mark.parametrize(
    "phrase",
    [
        "Budget review starts here today",
        "budget REVIEW starts here today",
        "Budget  review\nstarts here today",
        "Budget review starts here todax",
    ],
)
def test_matching_modes(phrase):
    text = "Opening. Budget review starts here today. Closing."
    assert locate_phrase(text, phrase, 0, len(text)) == 9


def test_missing_phrase():
    text = "Opening. Budget review starts here today."
    assert (
        locate_phrase(text, "Completely unrelated zebra orchard nonsense", 0, len(text))
        is None
    )


def test_match_is_bounded():
    text = "Budget review starts here today. Opening."
    assert locate_phrase(text, "Budget review starts here today", 32, len(text)) is None
    assert locate_phrase(text, "Budget review starts here today", 0, 5) is None


def test_repeated_phrase_uses_first_forward_occurrence():
    phrase = "Budget review starts here today"
    text = f"Opening. {phrase}. Next. {phrase}."
    first = text.index(phrase)
    assert locate_phrase(text, phrase, 0, len(text)) == first
    assert locate_phrase(text, phrase, first + len(phrase), len(text)) == text.rindex(
        phrase
    )


def test_mid_word_match_snaps_to_word_start():
    text = "Opening. preBudget review starts here today."
    assert locate_phrase(text, "Budget review starts here today", 0, len(text)) == 9


@pytest.mark.parametrize("phrase", ["", "   ", None, 5])
def test_invalid_phrase_is_missing(phrase):
    assert locate_phrase("Some text", phrase, 0, 9) is None


def test_unicode_normalisation_offsets():
    text = "Straße. BUDGET\t review\nstarts here today."
    assert locate_phrase(text, "budget review starts here today", 0, len(text)) == 8


def test_notes_are_carried_and_marker_is_window_relative(encoder):
    seen = []
    text = "Opening remarks. Budget review starts here today. Closing remarks."

    def call(window, notes, marker):
        seen.append((window, notes, marker))
        return {"split_phrases": ["Budget review starts here today"], "notes": "Budget"}

    offsets, stats = scan_document(
        text, call, traversal_config(encoder, window_tokens=100)
    )
    assert offsets == [0, text.index("Budget"), len(text)]
    assert seen[0][1:] == ("", 0)
    assert seen[1][1] == "Budget"
    assert seen[1][0][seen[1][2] :].startswith("Budget")
    assert stats["calls"] == 2


def test_duplicate_phrases_in_one_window(encoder):
    phrase = "Budget review starts here today"
    text = f"Opening. {phrase}. Next. {phrase}. Closing."
    offsets, _ = scan_document(
        text,
        lambda *args: {"split_phrases": [phrase, phrase], "notes": ""},
        traversal_config(encoder, window_tokens=100),
    )
    assert offsets == [0, text.index(phrase), text.rindex(phrase), len(text)]


def test_cursor_phrase_cannot_stall(encoder):
    text = "Budget review starts here today. " * 20
    offsets, stats = scan_document(
        text,
        lambda *args: {
            "split_phrases": ["Budget review starts here today"],
            "notes": "",
        },
        traversal_config(encoder),
    )
    assert stats["calls"] < 50
    assert stats["dropped_phrases"] > 0
    assert offsets[-1] == len(text)


def test_no_boundaries_advance_and_fallback(encoder):
    windows = []
    text = "An opening sentence.\n" * 40

    def call(window, *args):
        windows.append(window)
        return {"split_phrases": [], "notes": "continuing"}

    offsets, stats = scan_document(
        text, call, traversal_config(encoder, max_chunk_tokens=12)
    )
    assert 1 < stats["calls"] < 50
    assert stats["fallback_splits"] == len(offsets) - 2
    assert offsets[0] == 0 and offsets[-1] == len(text)
    chunks = [text[a:b] for a, b in itertools.pairwise(offsets)]
    assert "".join(chunks) == text
    assert all(len(encoder.encode(chunk)) <= 12 for chunk in chunks)


def test_cap_covers_unvisited_tail(encoder):
    text = "Opening remarks continue. " * 100
    offsets, stats = scan_document(
        text,
        lambda *args: {"split_phrases": [], "notes": ""},
        traversal_config(encoder, max_calls_per_doc=2, max_chunk_tokens=15),
    )
    assert stats["calls"] == 2
    assert stats["fallback_splits"] > 0
    assert offsets[-1] == len(text)
    assert "".join(text[a:b] for a, b in itertools.pairwise(offsets)) == text


@pytest.mark.parametrize(
    "output",
    [
        None,
        {},
        [],
        "bad json",
        {"split_phrases": "bad", "notes": ""},
        {"split_phrases": [7], "notes": ""},
        {"split_phrases": []},
    ],
)
def test_malformed_output_continues(output, encoder, caplog):
    text = "Opening sentence. " * 20
    offsets, stats = scan_document(
        text, lambda *args: output, traversal_config(encoder)
    )
    assert offsets == [0, len(text)]
    assert stats["calls"] > 1
    assert "Malformed split output" in caplog.text


def test_empty_document_never_calls(encoder):
    def call(*args):
        pytest.fail("Empty text must not request boundaries")

    offsets, stats = scan_document("", call, traversal_config(encoder))
    assert offsets == [0, 0]
    assert stats == {"calls": 0, "dropped_phrases": 0, "fallback_splits": 0}


def test_missing_phrase_is_counted(encoder):
    offsets, stats = scan_document(
        "Opening discussion.",
        lambda *args: {
            "split_phrases": ["Zebra orchard unrelated content"],
            "notes": "",
        },
        traversal_config(encoder),
    )
    assert offsets == [0, 19]
    assert stats["dropped_phrases"] == 1


def test_fields_numbering_and_cost(config):
    phrase = "Budget review starts here today"
    text = f"Opening remarks. {phrase}."
    api = FakeAPI([{"split_phrases": [phrase], "notes": "budget"}])
    rows, cost = operation(config, api).execute([{"text": text, "speaker": "Pat"}])
    assert cost == 0.5
    assert [row["topics_chunk_num"] for row in rows] == [1, 2]
    assert len({row["topics_id"] for row in rows}) == 1
    assert "".join(row["text_chunk"] for row in rows) == text
    assert all(
        set(row) == {"text", "speaker", "text_chunk", "topics_id", "topics_chunk_num"}
        for row in rows
    )
    assert all(row["speaker"] == "Pat" for row in rows)
    assert all(call["op_type"] == "split" for call in api.calls)


def test_document_order_and_independent_ids(config):
    data = [{"text": "First document."}, {"text": "Second document."}]
    rows, cost = operation(config).execute(data)
    assert [row["text"] for row in rows] == [row["text"] for row in data]
    assert rows[0]["topics_id"] != rows[1]["topics_id"]
    assert cost == 0.5


def test_empty_inputs(config):
    op = operation(config)
    assert op.execute([]) == ([], 0)
    rows, cost = op.execute([{"text": ""}])
    assert len(rows) == 1
    assert rows[0]["text_chunk"] == ""
    assert rows[0]["topics_chunk_num"] == 1
    assert cost == 0


def test_parser_failure_retains_cost(config):
    api = FakeAPI([ValueError("invalid response")])
    rows, cost = operation(config, api).execute([{"text": "Opening."}])
    assert rows[0]["text_chunk"] == "Opening."
    assert cost == 0.25


def test_template_and_api_options(config):
    config["method_kwargs"][
        "split_criteria_prompt"
    ] = "Split {{ input.subject }} agenda."
    config["bypass_cache"] = True
    config["litellm_completion_kwargs"] = {"temperature": 0}
    api = FakeAPI()
    operation(config, api).execute([{"text": "Opening.", "subject": "budget"}])
    call = api.calls[0]
    assert "Split budget agenda." in call["messages"][0]["content"]
    assert "<CURSOR>Opening." in call["messages"][0]["content"]
    assert call["model"] == config["model"]
    assert call["bypass_cache"] is True
    assert call["litellm_completion_kwargs"] == {"temperature": 0}
    assert call["op_config"] == config
    assert call["output_schema"] == {"split_phrases": "list[str]", "notes": "str"}


def test_strict_template_missing_field(config):
    config["method_kwargs"]["split_criteria_prompt"] = "{{ input.missing }}"
    with pytest.raises(Exception, match="missing"):
        operation(config).execute([{"text": "Opening."}])


def test_split_gather_chain(config):
    phrase = "Budget review starts here today"
    api = FakeAPI([{"split_phrases": [phrase], "notes": ""}])
    op = operation(config, api)
    rows, _ = op.execute([{"text": f"Opening. {phrase}."}])
    gather = GatherOperation(
        op.runner,
        {
            "name": "context",
            "type": "gather",
            "content_key": "text_chunk",
            "doc_id_key": "topics_id",
            "order_key": "topics_chunk_num",
            "peripheral_chunks": {"previous": {"tail": {"count": 1}}},
        },
        "gpt-4o-mini",
        1,
    )
    gathered, cost = gather.execute(rows)
    assert len(gathered) == 2
    assert "Opening." in gathered[1]["text_chunk_rendered"]
    assert phrase in gathered[1]["text_chunk_rendered"]
    assert cost == 0


@pytest.mark.parametrize(
    "method, expected", [("llm", True), ("delimiter", False), ("token_count", False)]
)
def test_llm_trait(method, expected):
    assert SplitOperation.is_llm({"method": method}) is expected


def test_plan_fields_unchanged(config):
    assert SplitOperation.fields_written(config) == frozenset(
        {"text_chunk", "topics_id", "topics_chunk_num"}
    )
    assert SplitOperation.preserves_order(config)
    assert SplitOperation.is_row_local(config)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"model": "quail/example"}, "quail/"),
        ({"model": None}, "model"),
        ({"method_kwargs": {}}, "split_criteria_prompt"),
        ({"method_kwargs": {"split_criteria_prompt": ""}}, "split_criteria_prompt"),
        (
            {"method_kwargs": {"split_criteria_prompt": "Split", "unknown": 1}},
            "Unknown",
        ),
        ({"method": "unsupported"}, "Invalid method"),
    ],
)
def test_validation_errors(config, change, message):
    config.update(change)
    with pytest.raises(ValueError, match=message):
        operation(config)


@pytest.mark.parametrize(
    "key, value",
    [
        ("window_tokens", 0),
        ("window_tokens", True),
        ("overlap_tokens", -1),
        ("max_chunk_tokens", 0),
        ("max_calls_per_doc", 0),
        ("min_chunk_chars", 0),
        ("max_calls_per_doc", 2.5),
        ("overlap_tokens", 4000),
    ],
)
def test_invalid_numeric_options(config, key, value):
    config["method_kwargs"][key] = value
    with pytest.raises(ValueError, match=key):
        operation(config)


def test_fallback_preserves_unicode_character_offsets(encoder):
    text = "Opening. Budget discussion 漢字 😀 repeats. " * 12
    offsets, stats = scan_document(
        text,
        lambda *args: {"split_phrases": [], "notes": ""},
        traversal_config(encoder, max_chunk_tokens=10, max_calls_per_doc=1),
    )
    assert offsets == sorted(set(offsets))
    assert offsets[-1] == len(text)
    assert "".join(text[a:b] for a, b in itertools.pairwise(offsets)) == text
    assert stats["fallback_splits"] > 0


def test_operation_cap_cost_and_fallback(config, encoder):
    config["method_kwargs"].update(
        window_tokens=12, overlap_tokens=2, max_chunk_tokens=10, max_calls_per_doc=2
    )
    api = FakeAPI()
    text = "Opening sentence. Budget discussion continues. " * 20
    rows, cost = operation(config, api).execute([{"text": text}])
    assert len(api.calls) == 2
    assert cost == 0.5
    assert len(rows) > 2
    assert all(len(encoder.encode(row["text_chunk"])) <= 10 for row in rows)
    assert "".join(row["text_chunk"] for row in rows) == text
    assert [row["topics_chunk_num"] for row in rows] == list(range(1, len(rows) + 1))


def test_minimum_chunk_distance_rejects_near_cursor(encoder):
    text = "Hi Budget review starts here today."
    offsets, stats = scan_document(
        text,
        lambda *args: {
            "split_phrases": ["Budget review starts here today"],
            "notes": "",
        },
        traversal_config(encoder, min_chunk_chars=5),
    )
    assert offsets == [0, len(text)]
    assert stats["dropped_phrases"] == 1


def test_nested_split_key_fallback(config):
    config["split_key"] = "document.text"
    config["method_kwargs"].update(max_chunk_tokens=5)
    text = "Opening sentence. Budget discussion continues. " * 10
    rows, _ = operation(config).execute([{"document": {"text": text}}])
    assert len(rows) > 1
    assert "".join(row["document.text_chunk"] for row in rows) == text
