"""Validation retries and reruns of failed batch jobs. No API key."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from diskcache import Cache

import docetl.operations.utils.api as api_module
from docetl.operations.map import MapOperation
from docetl.operations.reduce import ReduceOperation
from docetl.runner import DSLRunner


class FakeProvider:
    """Files and Batches API whose answers and job statuses a test can set."""

    def __init__(self):
        self.jobs: list[list[dict]] = []
        self.statuses: dict[int, str] = {}
        self.answer = lambda messages: "good"

    def create_file(self, *, file, **_):
        self.uploaded = [json.loads(line) for line in file]
        return SimpleNamespace(id="input")

    def create_batch(self, **_):
        self.jobs.append(self.uploaded)
        return SimpleNamespace(id=str(len(self.jobs) - 1))

    def retrieve_batch(self, *, batch_id, **_):
        status = self.statuses.get(int(batch_id), "completed")
        if status == "interrupted":
            raise KeyboardInterrupt
        return SimpleNamespace(
            status=status,
            output_file_id=None if status == "failed" else batch_id,
            error_file_id=None,
            errors="token limit exceeded" if status == "failed" else None,
        )

    def file_content(self, *, file_id, **_):
        return "".join(
            json.dumps(row) + "\n"
            for row in map(self._row, self.jobs[int(file_id)])
            if row is not None
        )

    def _row(self, request):
        answer = self.answer(request["body"]["messages"])
        if answer == "never ran":
            return None
        if answer == "error":
            return {
                "custom_id": request["custom_id"],
                "response": {"status_code": 500, "body": {"error": "overloaded"}},
            }
        arguments = answer if answer == "{" else json.dumps({"label": answer})
        call = {
            "id": "call",
            "type": "function",
            "function": {"name": "send_output", "arguments": arguments},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        body = {
            "id": "completion",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
        return {
            "custom_id": request["custom_id"],
            "response": {"status_code": 200, "body": body},
        }

    @property
    def job_sizes(self):
        return [len(job) for job in self.jobs]


@pytest.fixture
def provider(monkeypatch, tmp_path):
    import litellm

    fake = FakeProvider()
    for name in ("create_file", "create_batch", "retrieve_batch", "file_content"):
        monkeypatch.setattr(litellm, name, getattr(fake, name))
    cache = Cache(str(tmp_path / "cache"))
    monkeypatch.setattr(api_module, "cache", cache)
    yield fake
    cache.close()


@pytest.fixture
def run(tmp_path):
    def run(rows, operation=MapOperation, **config):
        config = {
            "name": "classify",
            "type": "map",
            "prompt": "Classify {{ input.text }}",
            "output": {"schema": {"label": "string"}},
            "validate": ["output['label'] == 'good'"],
            "execution": {
                "mode": "batch",
                "backend": "litellm",
                "poll_interval_seconds": 0,
                "work_dir": str(tmp_path / "jobs"),
            },
            **config,
        }
        operation.schema.model_validate(config)
        runner = DSLRunner(
            {
                "default_model": "openai/gpt-6-luna",
                "operations": [],
                "pipeline": {"steps": [], "output": {"path": "unused.json"}},
            }
        )
        return operation(runner, config, "openai/gpt-6-luna", 2).execute(rows)

    return run


ROWS = [{"text": "a"}, {"text": "b"}, {"text": "c"}]


def is_first_ask_for(text):
    return lambda messages: messages[-1]["content"] == f"Classify {text}"


@pytest.mark.parametrize("bad_answer", ["bad", 7, "{"])
def test_only_invalid_rows_are_asked_again(provider, run, bad_answer):
    first_ask = is_first_ask_for("b")
    provider.answer = lambda messages: bad_answer if first_ask(messages) else "good"

    output, cost = run(ROWS)

    assert output == [{**row, "label": "good"} for row in ROWS]
    assert provider.job_sizes == [3, 1]
    retry = provider.jobs[1][0]["body"]["messages"]
    assert [message["role"] for message in retry[-3:]] == ["user", "assistant", "user"]
    assert "output['label'] == 'good'" in retry[-1]["content"]

    assert run(ROWS) == (output, 0)
    assert provider.job_sizes == [3, 1]
    assert cost > 0


def test_reduce_retries_invalid_groups(provider, run):
    provider.answer = lambda messages: (
        "bad" if messages[-1]["content"] == "Label b" else "good"
    )
    output, _ = run(
        ROWS,
        ReduceOperation,
        type="reduce",
        reduce_key="text",
        prompt="Label {{ inputs[0].text }}",
    )
    assert [(row["text"], row["label"]) for row in output] == [
        ("a", "good"),
        ("b", "good"),
        ("c", "good"),
    ]
    assert provider.job_sizes == [3, 1]


def test_rows_that_stay_invalid_fail_and_are_asked_afresh_by_a_rerun(provider, run):
    provider.answer = lambda messages: "bad"
    for reruns in (1, 2, 3):
        with pytest.raises(Exception, match="Batch request failed"):
            run(ROWS[:1], num_retries_on_validate_failure=1)
        assert provider.job_sizes == [1, 1] * reruns

    provider.answer = lambda messages: "good"
    output, _ = run(ROWS[:1], num_retries_on_validate_failure=1)
    assert output == [{"text": "a", "label": "good"}]


def test_skip_on_error_drops_rows_that_stay_invalid(provider, run):
    provider.answer = lambda messages: (
        "bad" if "Classify b" in str(messages) else "good"
    )
    output, _ = run(ROWS, skip_on_error=True)
    assert [row["text"] for row in output] == ["a", "c"]
    assert provider.job_sizes == [3, 1, 1]


@pytest.mark.parametrize("bypass_cache", [False, True])
def test_a_run_stopped_during_a_retry_resumes_it(provider, run, bypass_cache):
    first_ask = is_first_ask_for("b")
    provider.answer = lambda messages: "bad" if first_ask(messages) else "good"
    provider.statuses[1] = "interrupted"
    with pytest.raises(KeyboardInterrupt):
        run(ROWS, bypass_cache=bypass_cache)
    del provider.statuses[1]

    output, _ = run(ROWS, bypass_cache=bypass_cache)
    assert [row["label"] for row in output] == ["good"] * 3
    assert provider.job_sizes == [3, 1]


def test_a_rerun_submits_a_failed_batch_again(provider, run):
    provider.statuses.update({0: "failed", 1: "failed"})
    for _ in range(2):
        with pytest.raises(Exception, match="failed.*token limit exceeded"):
            run(ROWS)
    output, _ = run(ROWS)
    assert [row["label"] for row in output] == ["good"] * 3
    assert provider.job_sizes == [3, 3, 3]


@pytest.mark.parametrize(
    "answer, status", [("error", "completed"), ("never ran", "expired")]
)
def test_a_rerun_submits_only_the_failed_rows(provider, run, answer, status):
    first_ask = is_first_ask_for("b")
    provider.answer = lambda messages: answer if first_ask(messages) else "good"
    provider.statuses[0] = status
    with pytest.raises(Exception, match="Batch request failed"):
        run(ROWS, bypass_cache=True)
    provider.answer = lambda messages: "good"
    for _ in range(2):
        output, _ = run(ROWS, bypass_cache=True)
        assert output == [{**row, "label": "good"} for row in ROWS]
        assert provider.job_sizes == [3, 1]
