"""MOAR's first plans must cost what a run costs, even if the LLM cache is warm."""

import json
import uuid
from unittest.mock import patch

import pytest
import yaml
from litellm import ModelResponse

from docetl.moar.MOARSearch import MOARSearch
from docetl.runner import DSLRunner

PRICE_PER_CALL = {"gpt-4o": 0.05, "gpt-4o-mini": 0.003}
ACCURACY = {"gpt-4o": 0.90, "gpt-4o-mini": 0.85}


def fake_completion(**kwargs):
    arguments = json.dumps({"summary": kwargs["model"]})
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "send_output", "arguments": arguments},
    }
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return ModelResponse(
        model=kwargs["model"],
        choices=[{"index": 0, "message": message, "finish_reason": "stop"}],
    )


@pytest.fixture(autouse=True)
def stub_llm():
    api = "docetl.operations.utils.api"
    with (
        patch(f"{api}.completion", side_effect=fake_completion),
        patch(f"{api}.completion_cost", side_effect=lambda r: PRICE_PER_CALL[r.model]),
    ):
        yield


def score(results_path):
    with open(results_path, encoding="utf-8") as f:
        return {"score": ACCURACY[json.load(f)[0]["summary"]]}


@pytest.mark.parametrize("already_ran", [False, True])
@pytest.mark.parametrize("checkpoints", [False, True])
def test_first_layer_costs_do_not_depend_on_earlier_runs(
    tmp_path, already_ran, checkpoints
):
    docs = tmp_path / "docs.json"
    # Unique text, because the LLM cache is shared between test runs.
    docs.write_text(json.dumps([{"text": str(uuid.uuid4())} for _ in range(3)]))
    output = {"type": "file", "path": str(tmp_path / "out.json")}
    if checkpoints:
        output["intermediate_dir"] = str(tmp_path / "intermediate")
    config = {
        "datasets": {"docs": {"type": "file", "path": str(docs)}},
        "default_model": "gpt-4o",
        "operations": [
            {
                "name": "summarize",
                "type": "map",
                "prompt": "Summarize {{ input.text }}",
                "output": {"schema": {"summary": "string"}},
            }
        ],
        "pipeline": {
            "steps": [{"name": "s", "input": "docs", "operations": ["summarize"]}],
            "output": output,
        },
    }
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    if already_ran:
        assert DSLRunner.from_yaml(str(path)).load_run_save() == pytest.approx(0.15)

    output_dir = tmp_path / "moar"
    output_dir.mkdir()
    search = MOARSearch(
        root_yaml_path=str(path),
        available_actions=set(),
        sample_input=[],
        dataset_name="docs",
        available_models=["gpt-4o", "gpt-4o-mini"],
        evaluate_func=score,
        output_dir=str(output_dir),
        custom_metric_key="score",
        sample_dataset_path=str(docs),
    )

    costs = {model: stats["cost"] for model, stats in search.model_stats.items()}
    assert costs == pytest.approx({"gpt-4o": 0.15, "gpt-4o-mini": 0.009})
    # Both are worth keeping: one is more accurate, the other is cheaper.
    assert sorted(search.frontier_models) == ["gpt-4o", "gpt-4o-mini"]
