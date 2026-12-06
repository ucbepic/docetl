"""Regression tests ensuring LLM call helpers and operations do not mutate caller-owned state.

Recurring bug class:
- PR #414 / #432 (Bugbot review): ``litellm_completion_kwargs.pop("temperature", None)``
  mutated caller dicts in place and stripped ``temperature`` before gleaning calls.
- PR #506: ``MapOperation`` mutated caller-owned ``config`` during calibration.
- ``ReduceOperation.__init__`` mutated caller-owned ``config["reduce_key"]`` in place.
"""

from __future__ import annotations

from collections import defaultdict
import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from docetl.operations.reduce import ReduceOperation
from docetl.operations.utils.api import APIWrapper


def _make_fake_response(arguments: str, model: str = "gpt-4o-mini") -> SimpleNamespace:
    tool_call = SimpleNamespace(
        function=SimpleNamespace(name="send_output", arguments=arguments)
    )
    message = SimpleNamespace(content=None, tool_calls=[tool_call])
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )


def _make_api_wrapper() -> APIWrapper:
    runner = SimpleNamespace(
        config={"default_model": "gpt-4o-mini"},
        console=MagicMock(),
        is_cancelled=False,
        total_token_usage=defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        ),
        blocking_acquire=lambda *args, **kwargs: None,
    )
    return APIWrapper(runner)


def test_cached_call_llm_does_not_mutate_caller_kwargs_or_messages_on_gpt5_gleaning():
    api = _make_api_wrapper()
    caller_kwargs = {"temperature": 0.7, "max_tokens": 128}
    caller_kwargs_snapshot = copy.deepcopy(caller_kwargs)
    caller_messages = [{"role": "user", "content": "Summarize this."}]
    caller_messages_snapshot = copy.deepcopy(caller_messages)

    seen_calls: list[dict] = []

    def fake_completion(**kwargs):
        seen_calls.append(dict(kwargs))
        if len(seen_calls) == 1:
            return _make_fake_response('{"summary": "initial"}')
        if len(seen_calls) == 2:
            return _make_fake_response(
                '{"should_refine": true, "improvements": "be more concise"}'
            )
        return _make_fake_response('{"summary": "concise"}')

    with (
        patch("docetl.operations.utils.api.completion", side_effect=fake_completion),
        patch("docetl.operations.utils.api.completion_cost", return_value=0.0),
        patch("docetl.operations.utils.api.ModelResponse", SimpleNamespace),
    ):
        api._cached_call_llm(
            cache_key="test-immutability-gpt5-gleaning",
            model="gpt-5",
            op_type="map",
            messages=caller_messages,
            output_schema={"summary": "string"},
            gleaning_config={
                "num_rounds": 1,
                "validation_prompt": "Check {{ output.summary }}",
                "model": "gpt-4o-mini",
            },
            bypass_cache=True,
            litellm_completion_kwargs=caller_kwargs,
            op_config={"name": "test_op", "type": "map"},
        )

    assert caller_kwargs == caller_kwargs_snapshot, (
        f"APIWrapper._cached_call_llm mutated caller litellm_completion_kwargs: {caller_kwargs!r}"
    )
    assert caller_messages == caller_messages_snapshot, (
        f"APIWrapper._cached_call_llm mutated caller messages: {caller_messages!r}"
    )
    assert len(seen_calls) == 3
    assert "temperature" not in seen_calls[0]
    assert seen_calls[1].get("temperature") == 0.7, (
        "Non-gpt-5 gleaning model should still receive caller's temperature=0.7"
    )
    assert "temperature" not in seen_calls[2]


def test_cached_call_llm_does_not_mutate_caller_messages_on_validation_retry():
    api = _make_api_wrapper()
    caller_messages = [{"role": "user", "content": "Extract score."}]
    caller_messages_snapshot = copy.deepcopy(caller_messages)

    responses = [
        _make_fake_response('{"score": -1}'),
        _make_fake_response('{"score": 5}'),
    ]
    call_idx = 0

    def fake_completion(**kwargs):
        nonlocal call_idx
        resp = responses[call_idx]
        call_idx += 1
        return resp

    def validation_fn(resp):
        parsed = api.parse_llm_response(resp, {"score": "int"})[0]
        return parsed, parsed["score"] > 0

    with (
        patch("docetl.operations.utils.api.completion", side_effect=fake_completion),
        patch("docetl.operations.utils.api.completion_cost", return_value=0.0),
        patch("docetl.operations.utils.api.ModelResponse", SimpleNamespace),
    ):
        result = api._cached_call_llm(
            cache_key="test-immutability-validation",
            model="gpt-4o-mini",
            op_type="map",
            messages=caller_messages,
            output_schema={"score": "int"},
            validation_config={
                "num_retries": 1,
                "val_rule": "output['score'] > 0",
                "validation_fn": validation_fn,
            },
            bypass_cache=True,
            litellm_completion_kwargs={"temperature": 0.2},
            op_config={"name": "test_op", "type": "map"},
        )

    assert result.validated is True
    assert caller_messages == caller_messages_snapshot, (
        f"APIWrapper._cached_call_llm mutated caller messages during validation retry: {caller_messages!r}"
    )


def test_reduce_operation_does_not_mutate_caller_config():
    config = {
        "name": "summarize_dept",
        "type": "reduce",
        "reduce_key": "dept",
        "prompt": "Summarize {% for input in inputs %}{{ input.text }}{% endfor %}",
        "output": {"schema": {"summary": "string"}},
    }
    original = copy.deepcopy(config)
    runner = SimpleNamespace(config={}, api=None, is_cancelled=False)

    op = ReduceOperation(runner, config, "gpt-4o-mini", max_threads=1)

    assert config == original, (
        f"ReduceOperation.__init__ mutated caller config: {config!r} != {original!r}"
    )
    assert op.reduce_keys == ["dept"]
