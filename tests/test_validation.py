import pytest
from docetl.operations.map import MapOperation
from tests.conftest import runner, default_model, max_threads


@pytest.fixture
def map_config_with_validation():
    return {
        "name": "sentiment_analysis_with_validation",
        "type": "map",
        "prompt": "Analyze the sentiment of the following text: '{{ input.text }}'. Classify it as either positive, negative, or neutral.",
        "output": {"schema": {"sentiment": "string", "confidence": "float"}},
        "model": "gpt-4o-mini",
        "validate": [
            "output['sentiment'] in ['positive', 'negative', 'neutral']",
            "0 <= output['confidence'] <= 1",
        ],
        "num_retries_on_validate_failure": 2,
    }


@pytest.fixture
def sample_data():
    return [
        {"text": "I love this product! It's amazing."},
        {"text": "This is the worst experience ever."},
        {"text": "The weather is okay today."},
    ]


def test_map_operation_with_validation(
    map_config_with_validation, sample_data, runner, default_model, max_threads
):
    map_config_with_validation["bypass_cache"] = True
    operation = MapOperation(
        runner, map_config_with_validation, default_model, max_threads
    )
    results, cost = operation.execute(sample_data)

    assert len(results) == len(sample_data)
    assert cost > 0

    for result in results:
        assert "sentiment" in result
        assert "confidence" in result
        assert result["sentiment"] in ["positive", "negative", "neutral"]
        assert 0 <= result["confidence"] <= 1


@pytest.mark.parametrize("num_retries", [0, 1, 2])
def test_validation_retries_stop_after_last_attempt(num_retries):
    """With ``num_retries`` retries, a response that always fails validation must
    trigger exactly ``num_retries + 1`` LLM calls. No extra (billed) call may be
    made after the last attempt, since its response is never validated."""
    from collections import defaultdict
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from docetl.operations.utils.api import APIWrapper

    api = APIWrapper(
        SimpleNamespace(
            config={"default_model": "gpt-4o-mini"},
            console=MagicMock(),
            is_cancelled=False,
            total_token_usage=defaultdict(
                lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            ),
            blocking_acquire=lambda *args, **kwargs: None,
        )
    )

    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        tool_call = SimpleNamespace(
            function=SimpleNamespace(name="send_output", arguments='{"score": -1}')
        )
        message = SimpleNamespace(content=None, tool_calls=[tool_call])
        return SimpleNamespace(
            model="gpt-4o-mini",
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    def validation_fn(resp):
        parsed = api.parse_llm_response(resp, {"score": "int"})[0]
        return parsed, parsed["score"] > 0

    with (
        patch("docetl.operations.utils.api.completion", side_effect=fake_completion),
        patch("docetl.operations.utils.api.completion_cost", return_value=1.0),
        patch("docetl.operations.utils.api.ModelResponse", SimpleNamespace),
    ):
        result = api._cached_call_llm(
            cache_key=f"test-validation-retry-count-{num_retries}",
            model="gpt-4o-mini",
            op_type="map",
            messages=[{"role": "user", "content": "Extract score."}],
            output_schema={"score": "int"},
            validation_config={
                "num_retries": num_retries,
                "val_rule": "output['score'] > 0",
                "validation_fn": validation_fn,
            },
            bypass_cache=True,
            litellm_completion_kwargs={},
            op_config={"name": "test_op", "type": "map"},
        )

    assert not result.validated
    assert len(calls) == num_retries + 1
    assert result.total_cost == num_retries + 1
