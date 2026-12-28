"""Documents may contain text that looks like a tokenizer's special token."""

import json

import pytest

from docetl.operations.utils.llm import truncate_messages
from docetl.utils import count_tokens, truncate_sample_data

SPECIAL = "<|endoftext|>"


@pytest.mark.parametrize("model", ["gpt-4o", "azure/gpt-4o", "not-an-openai-model"])
def test_count_tokens(model):
    assert count_tokens(f"before {SPECIAL} after", model) > count_tokens(
        "before after", model
    )


def test_truncate_messages_keeps_short_message():
    messages = [{"role": "user", "content": f"Summarize: a {SPECIAL} b"}]
    assert truncate_messages(messages, "gpt-4o-mini") == messages


def test_truncate_messages_shortens_long_message():
    content = f"start {SPECIAL} " + "word " * 40_000 + f"{SPECIAL} end"
    messages = [{"role": "user", "content": content}]
    # Unknown models get a 32,768-token context
    result = truncate_messages(messages, "not-an-openai-model")[0]["content"]
    assert "tokens truncated" in result
    assert result.startswith(f"start {SPECIAL}")
    assert result.endswith(f"{SPECIAL} end")
    assert count_tokens(json.dumps(result), "not-an-openai-model") < 32_768


def test_truncate_sample_data():
    data = {"text": f"{SPECIAL} " + "word " * 500}
    result = truncate_sample_data(data, 100, [["text"]], "gpt-4o")
    assert result["text"].startswith(SPECIAL)
    assert "truncated content" in result["text"]
