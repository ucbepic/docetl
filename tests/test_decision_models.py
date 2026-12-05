"""Unit tests for decision-model (System One / Jev / Luna) integration:
- Model detection & APIWrapper.call_decision_model (via mocked litellm.systemone)
- BARGAIN cascade proxy using decision models (auto-detected and proxy_mode='decision')
- Direct decision-model dispatch on filter / resolve / equijoin
- DecideOperation execution, flat score columns, schema inference, plan traits, and Frame.decide
"""

from __future__ import annotations

import io
import re
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm.types.decisions import (
    ChoiceAnswer,
    DecisionsResponse,
    DecisionsUsage,
    NoulAnswer,
)

import docetl
from docetl.operations import get_operation
from docetl.operations.base import Cardinality
from docetl.operations.decide import DecideOperation
from docetl.operations.equijoin import EquijoinOperation
from docetl.operations.filter import CascadeConfig, FilterOperation
from docetl.operations.resolve import ResolveOperation
from docetl.operations.utils.api import APIWrapper, is_decision_model
from docetl.operations.utils.cascade_runner import _resolve_proxy_mode
from docetl.plan.rewrite import SelectionPushdown, apply_rules


# ---------------------------------------------------------------------------
# Model detection & APIWrapper.call_decision_model
# ---------------------------------------------------------------------------
def test_is_decision_model_detection():
    assert is_decision_model("typesafe/jev-latest") is True
    assert is_decision_model("typesafe/jev-1.14.0") is True
    assert is_decision_model("laya/english") is True
    assert is_decision_model("bespoke/nimble") is True
    assert is_decision_model("gpt-4o-mini") is False
    assert is_decision_model(None) is False


def test_resolve_proxy_mode_override_and_auto():
    assert _resolve_proxy_mode({"proxy_model": "typesafe/jev-latest"}) == "decision"
    assert (
        _resolve_proxy_mode(
            {"proxy_model": "runtime/my-custom-luna", "proxy_mode": "decision"}
        )
        == "decision"
    )
    assert _resolve_proxy_mode({"proxy_model": "gpt-4o-mini"}) == "logprob"


def test_cascade_config_validates_proxy_mode():
    cfg = CascadeConfig(
        proxy_model="runtime/jev",
        target=0.9,
        proxy_mode="decision",
        proxy_instructions="Is this relevant?",
        state_keys=["text"],
    )
    assert cfg.proxy_mode == "decision"
    assert cfg.proxy_instructions == "Is this relevant?"
    assert cfg.state_keys == ["text"]

    with pytest.raises(ValueError, match="proxy_mode"):
        CascadeConfig(proxy_model="m", target=0.9, proxy_mode="invalid")


def test_api_wrapper_call_decision_model_tracks_usage_and_cost():
    runner = SimpleNamespace(
        config={"default_lm_api_base": "https://gateway.example.com"},
        is_cancelled=False,
        total_token_usage=defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0}
        ),
        blocking_acquire=lambda *a, **k: None,
    )
    api = APIWrapper(runner)

    fake_resp = DecisionsResponse(
        model="jev-1.14.0",
        answers={
            "billing": NoulAnswer(type="noul", noul=0.92),
            "dept": ChoiceAnswer(
                type="choice",
                choice="billing",
                confidence=0.88,
                probabilities={"billing": 0.91, "tech": 0.09},
            ),
        },
        usage=DecisionsUsage(input_tokens=1000, output_tokens=0, cached_tokens=200),
    )

    with patch("docetl.operations.utils.api.systemone", return_value=fake_resp) as mock_so:
        answers, cost = api.call_decision_model(
            "typesafe/jev-1.14.0",
            {"text": "Refund me"},
            {
                "billing": {"type": "noul", "instructions": "About billing?"},
                "dept": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": None, "tech": None},
                },
            },
            bypass_cache=True,
        )

    assert mock_so.call_count == 1
    assert mock_so.call_args.kwargs["api_base"] == "https://gateway.example.com"
    assert answers["billing"]["noul"] == pytest.approx(0.92)
    assert answers["dept"]["choice"] == "billing"
    assert cost == pytest.approx(4.2e-05)
    assert runner.total_token_usage["typesafe/jev-1.14.0"]["prompt_tokens"] == 1000
    assert runner.total_token_usage["typesafe/jev-1.14.0"]["cached_tokens"] == 200


def test_api_wrapper_call_decision_model_proxy_cost_from_hidden_params():
    runner = SimpleNamespace(
        config={},
        is_cancelled=False,
        total_token_usage=defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0}
        ),
        blocking_acquire=lambda *a, **k: None,
    )
    api = APIWrapper(runner)

    fake_resp = DecisionsResponse(
        model="jev-1.14.0",
        answers={"q": NoulAnswer(type="noul", noul=0.9)},
        usage=DecisionsUsage(input_tokens=272, output_tokens=0),
    )
    fake_resp._hidden_params = {"response_cost": 1.1424e-05}

    with patch("docetl.operations.utils.api.systemone", return_value=fake_resp):
        _answers, cost = api.call_decision_model(
            "litellm_proxy/decision/jev",
            "hello",
            {"q": {"type": "noul", "instructions": "Greeting?"}},
            bypass_cache=True,
        )

    assert cost == pytest.approx(1.1424e-05)


# ---------------------------------------------------------------------------
# Phase 1: BARGAIN cascade with decision-model proxy
# ---------------------------------------------------------------------------
def _truth_from_state(state) -> bool:
    text = state if isinstance(state, str) else str(state)
    m = re.search(r"gt=(True|False)", text)
    if m:
        return m.group(1) == "True"
    if isinstance(state, dict) and "gt" in state:
        return bool(state["gt"])
    raise AssertionError(f"Could not extract truth from {state!r}")


class FakeDecisionAPI:
    def __init__(self):
        self.decision_calls = 0
        self.oracle_calls = 0
        self.seen_states = []
        self.seen_instructions = []
        self.decision_cost = 0.00004
        self.oracle_cost = 0.01

    def classify_with_decision_model_with_cost(
        self,
        model,
        state,
        *,
        instructions="",
        positive_label=True,
        negative_label=False,
        threshold=0.5,
        **kwargs,
    ):
        self.decision_calls += 1
        self.seen_states.append(state)
        self.seen_instructions.append(instructions)
        gt = _truth_from_state(state)
        p_pos = 0.96 if gt else 0.04
        lbl = positive_label if p_pos >= threshold else negative_label
        return lbl, p_pos, self.decision_cost

    def call_llm(self, model, op_type, messages, schema, **kwargs):
        self.oracle_calls += 1
        gt = _truth_from_state(messages[0]["content"])
        key = next(iter(schema.keys()))
        return SimpleNamespace(response={key: gt}, total_cost=self.oracle_cost)

    def parse_llm_response(self, response, schema, **kwargs):
        return [response]


def test_filter_cascade_with_decision_proxy_auto_detected():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "is_relevant",
        "type": "filter",
        "prompt": "Doc: {{ input.text }} | gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "gpt-4o",
        "bypass_cache": True,
        "cascade": {
            "proxy_model": "typesafe/jev-latest",
            "guarantee": "recall",
            "target": 0.9,
            "delta": 0.1,
            "label_budget": 30,
        },
    }
    op = FilterOperation(runner, config, "gpt-4o", max_threads=4)
    data = [{"id": i, "text": f"doc{i}", "gt": (i % 3 == 0)} for i in range(60)]

    kept, cost = op.execute(data)
    kept_ids = {r["id"] for r in kept}
    true_ids = {r["id"] for r in data if r["gt"]}

    assert api.decision_calls == len(data)
    assert api.oracle_calls < len(data)
    assert len(kept_ids & true_ids) / len(true_ids) >= 0.9
    assert cost == pytest.approx(
        api.decision_calls * api.decision_cost + api.oracle_calls * api.oracle_cost
    )


def test_filter_cascade_with_explicit_proxy_mode_and_state_keys():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "is_relevant",
        "type": "filter",
        "prompt": "Doc: {{ input.text }} | gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "gpt-4o",
        "bypass_cache": True,
        "cascade": {
            "proxy_model": "runtime/my-gateway-luna",
            "proxy_mode": "decision",
            "proxy_instructions": "Is this doc relevant?",
            "state_keys": ["text", "gt"],
            "target": 0.9,
            "delta": 0.1,
            "label_budget": 20,
        },
    }
    op = FilterOperation(runner, config, "gpt-4o", max_threads=2)
    data = [{"id": i, "text": f"doc{i}", "gt": (i % 2 == 0)} for i in range(30)]

    op.execute(data)
    assert api.decision_calls == 30
    assert all(isinstance(s, dict) and set(s.keys()) == {"text", "gt"} for s in api.seen_states)
    assert all(instr == "Is this doc relevant?" for instr in api.seen_instructions)


# ---------------------------------------------------------------------------
# Direct decision-model dispatch on filter / resolve / equijoin
# ---------------------------------------------------------------------------
def test_filter_direct_decision_model_dispatch():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "fast_filter",
        "type": "filter",
        "prompt": "Doc: {{ input.text }} | gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "typesafe/jev-latest",
        "bypass_cache": True,
    }
    op = FilterOperation(runner, config, "typesafe/jev-latest", max_threads=2)
    data = [{"id": i, "text": f"d{i}", "gt": (i % 2 == 0)} for i in range(10)]

    kept, cost = op.execute(data)
    assert [r["id"] for r in kept] == [0, 2, 4, 6, 8]
    assert all("keep" not in r for r in kept)
    assert api.decision_calls == 10
    assert api.oracle_calls == 0
    assert cost == pytest.approx(10 * api.decision_cost)


def test_filter_direct_decision_model_rejects_gleaning_and_short_explanation():
    base = {
        "name": "f",
        "type": "filter",
        "prompt": "{{ input.text }}",
        "model": "typesafe/jev-latest",
        "output": {"schema": {"keep": "bool"}},
    }
    with pytest.raises(ValueError, match="gleaning"):
        FilterOperation.schema.model_validate(
            {
                **base,
                "gleaning": {"num_rounds": 1, "validation_prompt": "Check it"},
            }
        )
    with pytest.raises(ValueError, match="_short_explanation"):
        FilterOperation.schema.model_validate(
            {
                **base,
                "output": {
                    "schema": {"keep": "bool", "_short_explanation": "string"}
                },
            }
        )


def test_resolve_and_equijoin_direct_decision_dispatch():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)

    resolve_op = ResolveOperation.__new__(ResolveOperation)
    resolve_op.runner = runner
    resolve_op.config = {
        "name": "res",
        "type": "resolve",
        "comparison_prompt": "A={{ input1.text }} B={{ input2.text }} gt={{ input1.gt }}",
        "comparison_model": "typesafe/jev-latest",
        "bypass_cache": True,
    }
    resolve_op.bypass_cache = True
    resolve_op.console = SimpleNamespace(log=lambda *a, **k: None, file=io.StringIO())

    matched, cost, _ = resolve_op.compare_pair(
        resolve_op.config["comparison_prompt"],
        "typesafe/jev-latest",
        {"text": "a", "gt": True},
        {"text": "b"},
    )
    assert matched is True
    assert cost == pytest.approx(api.decision_cost)

    eq_op = EquijoinOperation.__new__(EquijoinOperation)
    eq_op.runner = runner
    eq_op.config = {
        "name": "eq",
        "type": "equijoin",
        "comparison_prompt": "L={{ left.text }} R={{ right.text }} gt={{ left.gt }}",
        "comparison_model": "typesafe/jev-latest",
        "bypass_cache": True,
    }
    eq_op.bypass_cache = True
    eq_op.console = SimpleNamespace(log=lambda *a, **k: None, file=io.StringIO())

    matched2, cost2 = eq_op.compare_pair(
        eq_op.config["comparison_prompt"],
        "typesafe/jev-latest",
        {"text": "l", "gt": False},
        {"text": "r"},
    )
    assert matched2 is False
    assert cost2 == pytest.approx(api.decision_cost)
    assert api.decision_calls == 2
    assert api.oracle_calls == 0


# ---------------------------------------------------------------------------
# Phase 2: DecideOperation, schema/plan traits, and Frame.decide
# ---------------------------------------------------------------------------
def test_decide_operation_registered_and_executes_flat_columns():
    assert get_operation("decide") is DecideOperation

    class MockDecideAPI:
        def __init__(self):
            self.calls = []

        def call_decision_model(self, model, state, questions, **kwargs):
            self.calls.append((model, state, questions))
            return (
                {
                    "is_billing": {"type": "noul", "noul": 0.91},
                    "sentiment_prob": {"type": "noul", "noul": 0.2},
                    "department": {
                        "type": "choice",
                        "choice": "billing",
                        "confidence": 0.85,
                        "probabilities": {"billing": 0.9, "tech": 0.1},
                    },
                    "urgency": {
                        "type": "score",
                        "score": 2.0,
                        "confidence": 0.77,
                        "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
                    },
                },
                0.0001,
            )

    api = MockDecideAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "triage",
        "type": "decide",
        "model": "typesafe/jev-latest",
        "state_keys": ["subject", "body"],
        "include_scores": True,
        "questions": {
            "is_billing": {
                "type": "noul",
                "instructions": "Is this about billing?",
                "threshold": 0.5,
            },
            "sentiment_prob": {
                "type": "noul",
                "instructions": "Is the customer happy?",
            },
            "department": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": ["billing", "tech"],
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent?",
                "criteria": ["low", "medium", "high"],
            },
        },
    }
    op = DecideOperation(runner, config, "typesafe/jev-latest", max_threads=2)
    rows = [{"id": 1, "subject": "Refund", "body": "Double charged", "extra": "ignored"}]
    out, cost = op.execute(rows)

    assert len(out) == 1
    assert cost == pytest.approx(0.0001)
    # Only state_keys passed as state
    assert api.calls[0][1] == {"subject": "Refund", "body": "Double charged"}
    # Choice list normalized to dict for System One
    assert api.calls[0][2]["department"]["criteria"] == {"billing": None, "tech": None}

    row = out[0]
    assert row["is_billing"] is True
    assert row["is_billing_prob"] == pytest.approx(0.91)
    assert row["sentiment_prob"] == pytest.approx(0.2)
    assert "sentiment_prob_prob" not in row
    assert row["department"] == "billing"
    assert row["department_confidence"] == pytest.approx(0.85)
    assert row["department_probabilities"] == {"billing": 0.9, "tech": 0.1}
    assert row["urgency"] == pytest.approx(2.0)
    assert row["urgency_confidence"] == pytest.approx(0.77)


def test_decide_plan_traits_and_selection_pushdown():
    cfg = {
        "name": "triage",
        "type": "decide",
        "model": "typesafe/jev-latest",
        "state_keys": ["text"],
        "include_scores": True,
        "questions": {
            "dept": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": ["billing", "tech"],
            }
        },
    }
    assert DecideOperation.cardinality(cfg) == Cardinality.ONE_TO_ONE
    assert DecideOperation.fields_read(cfg) == frozenset({"text"})
    assert DecideOperation.fields_written(cfg) == frozenset(
        {"dept", "dept_confidence", "dept_probabilities"}
    )
    assert DecideOperation.is_llm(cfg) is True
    assert DecideOperation.is_row_local(cfg) is True
    assert DecideOperation.preserves_order(cfg) is True

    # Verify Frame.decide builds a valid pipeline and SelectionPushdown pushes
    # an independent code_filter below decide.
    frame = (
        docetl.from_list([{"id": 1, "active": True, "text": "hello"}])
        .decide(
            "triage",
            model="typesafe/jev-latest",
            state_keys=["text"],
            include_scores=True,
            questions=cfg["questions"],
        )
        .code_filter("only_active", code="def transform(doc): return doc['active']")
    )
    schema = frame.schema()
    assert schema["dept"] == "string"
    assert schema["dept_confidence"] == "float"

    plan = frame.plan()
    rewrites = apply_rules(plan, [SelectionPushdown()])
    assert len(rewrites) == 1
    assert rewrites[0].rule == "selection_pushdown"
