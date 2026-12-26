"""Compiled execution against a real HTTP mock of the OpenAI API.

Needs a running aimock (https://github.com/CopilotKit/aimock); CI starts one:

    npx @copilotkit/aimock@1.62.0 --config tests/fixtures/aimock/aimock.json --port 4010
    AIMOCK_URL=http://127.0.0.1:4010 pytest tests/test_aimock_execution.py
"""

import os

import pytest
import requests

from docetl.operations.map import MapOperation
from docetl.operations.reduce import ReduceOperation
from docetl.runner import DSLRunner

AIMOCK_URL = os.environ.get("AIMOCK_URL")
pytestmark = pytest.mark.skipif(not AIMOCK_URL, reason="needs AIMOCK_URL")


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    return DSLRunner(
        {
            "default_model": "openai/gpt-4o-mini",
            "default_lm_api_base": f"{AIMOCK_URL}/v1",
            "bypass_cache": True,
            "operations": [],
            "pipeline": {"steps": [], "output": {"path": "/tmp/out.json"}},
        }
    )


def _execute(cls, runner, config, rows, execution=None):
    config = {**config, **({"execution": execution} if execution else {})}
    return cls(runner, config, "openai/gpt-4o-mini", 4).execute(rows)[0]


MAP = {
    "name": "label",
    "type": "map",
    "prompt": "Label: {{ input.item }}",
    "output": {"schema": {"label": "string"}},
}
ITEMS = [{"item": "apple"}, {"item": "carrot"}]


def test_direct_map_matches_uncompiled(runner):
    expected = [
        {"item": "apple", "label": "fruit"},
        {"item": "carrot", "label": "vegetable"},
    ]
    direct = {"mode": "direct", "concurrency": 2}
    assert _execute(MapOperation, runner, MAP, ITEMS) == expected
    assert _execute(MapOperation, runner, MAP, ITEMS, direct) == expected


def test_direct_reduce_with_string_key_matches_uncompiled(runner):
    config = {
        "name": "summarize",
        "type": "reduce",
        "reduce_key": "team",
        "prompt": "Summarize team {{ reduce_key.team }}: {{ inputs }}",
        "output": {"schema": {"summary": "string"}},
    }
    rows = [{"team": "red", "n": 1}, {"team": "blue", "n": 2}, {"team": "red", "n": 3}]

    def by_team(output):
        return {row["team"]: row for row in output}

    compiled = by_team(
        _execute(ReduceOperation, runner, config, rows, {"mode": "direct"})
    )
    assert compiled == by_team(_execute(ReduceOperation, runner, config, rows))
    assert compiled["red"]["summary"] == "red summary"


def test_provider_batch_runs_full_lifecycle_and_resumes(runner, tmp_path):
    def batch_count():
        response = requests.get(
            f"{AIMOCK_URL}/v1/batches", params={"limit": 100}, timeout=10
        )
        response.raise_for_status()
        return len(response.json()["data"])

    execution = {
        "mode": "batch",
        "poll_interval_seconds": 0,
        "work_dir": str(tmp_path),
    }
    before = batch_count()
    first = _execute(MapOperation, runner, MAP, ITEMS, execution)
    # aimock answers every batch row with this fixed text; it ignores fixtures.
    assert first == [{**row, "label": "Mock batch completion"} for row in ITEMS]
    assert batch_count() == before + 1

    # Resume from the recorded job ID alone: no second job may be submitted.
    for output in tmp_path.glob("*/output.jsonl"):
        output.unlink()
    assert _execute(MapOperation, runner, MAP, ITEMS, execution) == first
    assert batch_count() == before + 1


def test_missed_deadline_falls_back_to_direct_calls(runner, tmp_path):
    execution = {
        "mode": "batch",
        "poll_interval_seconds": 0.01,
        "deadline_seconds": 1e-9,
        "fallback": "direct",
        "work_dir": str(tmp_path),
    }
    output = _execute(MapOperation, runner, MAP, ITEMS, execution)
    assert [row["label"] for row in output] == ["fruit", "vegetable"]
