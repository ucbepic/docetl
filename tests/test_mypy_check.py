"""Tests for the mypy CI baseline ratchet and the type-exposed bug fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, get_type_hints
from unittest.mock import MagicMock, patch

import pytest

from docetl.apis.pd_accessors import SemanticAccessor
from docetl.moar.ParetoFrontier import ParetoFrontier
from docetl.operations.utils import validation
from docetl.optimizers.reduce_optimizer import ReduceOptimizer
from docetl.reasoning_optimizer.directives.agent_utils import AgenticDirectiveRunner
from scripts.check_mypy import (
    DEFAULT_BASELINE_PATH,
    evaluate_ratchet,
    load_baseline,
    parse_mypy_output,
    run_mypy,
)


def test_ratchet_catches_pr499_duplicate_module_error() -> None:
    """Simulated #499 failure (mypy_path collision with docetl/agents.py) must fail."""
    pr499_output = (
        'docetl/agents.py: error: Source file found twice under different module '
        'names: "docetl.agents" and "agents"\n'
        "docetl/agents.py: note: See https://mypy.readthedocs.io/en/stable/running_mypy.html\n"
        "Found 1 error in 1 file (errors prevented further checking)\n"
    )
    passed, messages = evaluate_ratchet(
        returncode=2,
        output=pr499_output,
        baseline={"docetl/agents.py": 5},
    )
    assert not passed
    joined = "\n".join(messages)
    assert "fatal or configuration error" in joined
    assert "docetl/agents.py" in joined


def test_ratchet_catches_live_pr499_config_breakage(tmp_path: Path) -> None:
    """Running mypy with the pre-fix `mypy_path = "docetl"` config must fail the ratchet."""
    broken_cfg = tmp_path / "broken_mypy.toml"
    broken_cfg.write_text(
        "[tool.mypy]\n"
        'files = "docetl"\n'
        'mypy_path = "docetl"\n'
        "warn_return_any = true\n"
        "warn_unused_configs = true\n"
        "disallow_untyped_defs = true\n"
        "exclude = ['docetl/tests*']\n"
        "ignore_missing_imports = true\n"
        "show_error_codes = true\n",
        encoding="utf-8",
    )
    returncode, output = run_mypy(config_file=broken_cfg)
    baseline = load_baseline(DEFAULT_BASELINE_PATH)
    passed, messages = evaluate_ratchet(returncode, output, baseline)

    assert returncode == 2
    assert not passed
    assert "Source file found twice" in output
    assert "fatal or configuration error" in "\n".join(messages)


def test_ratchet_rejects_new_error_in_clean_or_new_file() -> None:
    output = (
        'docetl/agents.py:12: error: Incompatible return value type [return-value]\n'
    )
    passed, messages = evaluate_ratchet(
        returncode=1,
        output=output,
        baseline={"docetl/other.py": 3},
    )
    assert not passed
    joined = "\n".join(messages)
    assert "docetl/agents.py: 1 error(s) (clean/new file)" in joined


def test_ratchet_rejects_growth_in_baselined_file() -> None:
    output = (
        "docetl/foo.py:10: error: err 1 [misc]\n"
        "docetl/foo.py:20: error: err 2 [misc]\n"
    )
    passed, messages = evaluate_ratchet(
        returncode=1,
        output=output,
        baseline={"docetl/foo.py": 1},
    )
    assert not passed
    assert "docetl/foo.py: 2 error(s) (baseline 1)" in "\n".join(messages)


def test_ratchet_allows_same_or_fewer_errors_and_notes_improvement() -> None:
    output = "docetl/foo.py:10: error: err 1 [misc]\n"
    passed, messages = evaluate_ratchet(
        returncode=1,
        output=output,
        baseline={"docetl/foo.py": 2},
    )
    assert passed
    joined = "\n".join(messages)
    assert "1 error(s) fixed" in joined
    assert "--update" in joined


def test_parse_mypy_output_ignores_notes_and_normalizes_paths() -> None:
    output = (
        "docetl/a.py:5:12: error: bad arg [arg-type]\n"
        "docetl/a.py:5: note: See docs\n"
    )
    parsed = parse_mypy_output(output)
    assert parsed.fatal_errors == []
    assert parsed.counts == {"docetl/a.py": 1}


def test_pareto_frontier_removed_broken_add_plan() -> None:
    assert not hasattr(ParetoFrontier, "add_plan")
    assert hasattr(ParetoFrontier, "add_plan_f1")
    assert hasattr(ParetoFrontier, "update_pareto_frontier_HV")


def test_safe_eval_fallback_works_on_all_python_versions() -> None:
    """When asteval raises, safe_eval's eval() fallback must not fail with TypeError."""
    with patch.object(validation, "aeval", side_effect=RuntimeError("boom")):
        assert validation.safe_eval("output['score'] > 5", {"score": 10}) is True
        assert validation.safe_eval("output['score'] > 5", {"score": 2}) is False


def test_reduce_optimizer_should_use_map_without_self_default_model() -> None:
    """ReduceOptimizer._should_use_map must not raise AttributeError on self.default_model."""
    fake_llm = MagicMock()
    fake_llm.generate_rewrite.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content={
                        "preprocessing_needed": False,
                        "rationale": "not needed",
                        "suggested_steps": "",
                    }
                )
            )
        ]
    )
    fake_runner = SimpleNamespace(
        config={"default_model": "gpt-4o-mini"},
        console=MagicMock(),
        optimizer=SimpleNamespace(llm_client=fake_llm),
        max_threads=1,
        status=None,
    )
    optimizer = ReduceOptimizer(runner=fake_runner, run_operation=MagicMock())
    assert not hasattr(optimizer, "default_model")

    needed, suggested_steps = optimizer._should_use_map(
        op_config={
            "prompt": "Summarize {{ inputs }}",
            "reduce_key": "k",
        },
        input_data=[{"k": "v", "text": "hello"}],
    )
    assert needed is False
    assert suggested_steps == ""
    assert fake_llm.generate_rewrite.call_args.kwargs["model"] == "gpt-4o-mini"


def test_pd_accessors_optional_annotations_are_explicit() -> None:
    for method in (SemanticAccessor.map, SemanticAccessor.reduce, SemanticAccessor.agg):
        hints = get_type_hints(method)
        assert hints["output"] == (dict[str, Any] | None)
        assert hints["output_schema"] == (dict[str, Any] | None)


def test_agentic_directive_runner_validation_func_annotation_is_valid() -> None:
    hints = get_type_hints(AgenticDirectiveRunner.__init__)
    assert hints["validation_func"] == (Callable | None)


@pytest.mark.parametrize("path", sorted(load_baseline(DEFAULT_BASELINE_PATH)))
def test_baseline_entries_exist_on_disk(path: str) -> None:
    assert (Path(__file__).resolve().parent.parent / path).is_file()
