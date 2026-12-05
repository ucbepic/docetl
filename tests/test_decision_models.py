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


# ---------------------------------------------------------------------------
# Regression tests for review fixes
# ---------------------------------------------------------------------------
class _DictCache:
    """In-memory stand-in for the disk cache (context-manager + get/set)."""

    def __init__(self):
        self.data = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value


def _api_runner():
    return SimpleNamespace(
        config={},
        is_cancelled=False,
        total_token_usage=defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0}
        ),
        blocking_acquire=lambda *a, **k: None,
    )


def test_call_decision_model_cache_hit_costs_nothing():
    api = APIWrapper(_api_runner())
    fake_resp = DecisionsResponse(
        model="jev-1.14.0",
        answers={"q": NoulAnswer(type="noul", noul=0.7)},
        usage=DecisionsUsage(input_tokens=1000, output_tokens=0),
    )
    fake_resp._hidden_params = {"response_cost": 0.002}
    questions = {"q": {"type": "noul", "instructions": "?"}}

    with patch("docetl.operations.utils.api.cache", _DictCache()), patch(
        "docetl.operations.utils.api.systemone", return_value=fake_resp
    ) as mock_so:
        first = api.call_decision_model("typesafe/jev-1.14.0", {"t": 1}, questions)
        second = api.call_decision_model("typesafe/jev-1.14.0", {"t": 1}, questions)

    assert mock_so.call_count == 1
    assert first[1] == pytest.approx(0.002)
    assert second[0] == first[0]
    assert second[1] == 0.0


def test_call_decision_model_missing_answer_raises_and_is_not_cached():
    api = APIWrapper(_api_runner())
    fake_resp = DecisionsResponse(
        model="jev-1.14.0",
        answers={"a": NoulAnswer(type="noul", noul=0.7)},
    )
    questions = {
        "a": {"type": "noul", "instructions": "?"},
        "b": {"type": "noul", "instructions": "?"},
    }
    fake_cache = _DictCache()
    with patch("docetl.operations.utils.api.cache", fake_cache), patch(
        "docetl.operations.utils.api.systemone", return_value=fake_resp
    ):
        with pytest.raises(ValueError, match="no answer"):
            api.call_decision_model("typesafe/jev-1.14.0", {"t": 1}, questions)
    assert fake_cache.data == {}


def test_filter_cascade_with_decision_oracle_does_not_call_chat_completion():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "cascade_decision_oracle",
        "type": "filter",
        "prompt": "Doc: {{ input.text }} | gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "typesafe/jev-latest",
        "bypass_cache": True,
        "cascade": {"proxy_model": "typesafe/jev-1.14.0", "target": 0.9},
    }
    op = FilterOperation(runner, config, "typesafe/jev-latest", max_threads=2)
    data = [{"id": i, "text": f"d{i}", "gt": (i % 2 == 0)} for i in range(200)]

    kept, _cost = op.execute(data)
    assert api.oracle_calls == 0  # call_llm (chat completion) never used
    assert [r["id"] for r in kept] == [i for i in range(200) if i % 2 == 0]


def test_filter_direct_decision_model_limit_stops_issuing_calls():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "limited_filter",
        "type": "filter",
        "prompt": "Doc: {{ input.text }} | gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "typesafe/jev-latest",
        "bypass_cache": True,
        "limit": 3,
    }
    op = FilterOperation(runner, config, "typesafe/jev-latest", max_threads=2)
    data = [{"id": i, "text": f"d{i}", "gt": (i % 2 == 0)} for i in range(1000)]

    kept, cost = op.execute(data)
    assert [r["id"] for r in kept] == [0, 2, 4]
    # Windows of limit=3: ids 0-5 are evaluated, nothing beyond.
    assert api.decision_calls == 6
    # Every issued call is costed.
    assert cost == pytest.approx(api.decision_calls * api.decision_cost)


def _decide_op(api, **overrides):
    config = {
        "name": "d",
        "type": "decide",
        "model": "typesafe/jev-latest",
        "questions": {"spam": {"type": "noul", "instructions": "Spam?", "threshold": 0.5}},
        **overrides,
    }
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    return DecideOperation(runner, config, "typesafe/jev-latest", max_threads=2)


class _AnswerAPI:
    def __init__(self, answers):
        self.answers = answers
        self.states = []

    def call_decision_model(self, model, state, questions, **kwargs):
        self.states.append(state)
        return self.answers, 0.001


def test_decide_nested_state_keys_read_root_fields_and_resolve():
    config = {"state_keys": ["meta.title", "items[0].href", "body"]}
    assert DecideOperation.fields_read(config) == frozenset({"meta", "items", "body"})

    api = _AnswerAPI({"spam": {"type": "noul", "noul": 0.9}})
    op = _decide_op(api, state_keys=["meta.title"])
    out, _ = op.execute([{"meta": {"title": "Hi"}}])
    assert api.states == [{"meta.title": "Hi"}]
    assert out[0]["spam"] is True


def test_decide_unresolved_state_key_raises_or_skips():
    api = _AnswerAPI({"spam": {"type": "noul", "noul": 0.9}})
    with pytest.raises(ValueError, match="state key 'meta.titel'"):
        _decide_op(api, state_keys=["meta.titel"]).execute([{"meta": {"title": "Hi"}}])
    assert api.states == []  # never sent an empty state to the model

    out, cost = _decide_op(
        api, state_keys=["meta.titel"], skip_on_error=True
    ).execute([{"meta": {"title": "Hi"}}])
    assert out == [] and cost == 0.0


@pytest.mark.parametrize("answers", [{}, {"spam": {"type": "noul"}}])
def test_decide_missing_answer_raises_instead_of_defaulting(answers):
    with pytest.raises(ValueError, match="no 'noul' answer"):
        _decide_op(_AnswerAPI(answers)).execute([{"text": "x"}])

    out, _ = _decide_op(_AnswerAPI(answers), skip_on_error=True).execute(
        [{"text": "x"}]
    )
    assert out == []


def _decision_filter(api, **overrides):
    config = {
        "name": "f",
        "type": "filter",
        "prompt": "Doc: {{ input.text }} | gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "typesafe/jev-latest",
        "bypass_cache": True,
        **overrides,
    }
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    return FilterOperation(runner, config, "typesafe/jev-latest", max_threads=2)


def test_filter_decision_model_applies_drop_keys_and_skip_on_error():
    class FlakyAPI(FakeDecisionAPI):
        def classify_with_decision_model_with_cost(self, model, state, **kwargs):
            if "d2 " in state:
                raise RuntimeError("provider exploded")
            return super().classify_with_decision_model_with_cost(
                model, state, **kwargs
            )

    data = [{"id": i, "text": f"d{i}", "gt": True, "raw": "x"} for i in range(4)]

    with pytest.raises(RuntimeError, match="provider exploded"):
        _decision_filter(FlakyAPI()).execute(data)

    kept, cost = _decision_filter(
        FlakyAPI(), drop_keys=["raw"], skip_on_error=True
    ).execute(data)
    assert [r["id"] for r in kept] == [0, 1, 3]
    assert all("raw" not in r and "keep" not in r for r in kept)
    assert cost == pytest.approx(3 * 0.00004)


@pytest.mark.parametrize(
    "option",
    [
        {"validate": ["output['keep'] in (True, False)"]},
        {"pdf_url_key": "url"},
        {"retriever": "docs"},
        {"enable_observability": True},
        {"gleaning": {"num_rounds": 1, "validation_prompt": "ok?"}},
    ],
)
def test_filter_decision_model_rejects_unsupported_options(option):
    key = next(iter(option))
    base = {
        "name": "f",
        "type": "filter",
        "prompt": "{{ input.text }}",
        "output": {"schema": {"keep": "bool"}},
    }
    # Explicit decision model: rejected at config time.
    with pytest.raises(ValueError, match=f"does not support: '{key}'"):
        FilterOperation.schema(**base, model="typesafe/jev-latest", **option)
    # Decision model only via default_model: rejected at run time, no calls.
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    op = FilterOperation(
        runner, {**base, "bypass_cache": True, **option}, "typesafe/jev-latest", 2
    )
    with pytest.raises(ValueError, match=f"does not support: '{key}'"):
        op.execute([{"text": "x gt=True"}])
    assert api.decision_calls == 0 and api.oracle_calls == 0
    # The same options stay legal on a chat model.
    FilterOperation.schema(**base, model="gpt-4o-mini", **option)


def test_cascade_config_state_keys_and_instructions_rules():
    with pytest.raises(ValueError, match="requires cascade.proxy_instructions"):
        CascadeConfig(
            proxy_model="typesafe/jev-latest", target=0.9, state_keys=["text"]
        )
    for extra in ({"state_keys": ["text"], "proxy_instructions": "Relevant?"},
                  {"proxy_instructions": "Relevant?"}):
        with pytest.raises(ValueError, match="only apply to a decision-model proxy"):
            CascadeConfig(proxy_model="gpt-4o-mini", target=0.9, **extra)
        with pytest.raises(ValueError, match="only apply to a decision-model proxy"):
            CascadeConfig(
                proxy_model="typesafe/jev-latest",
                proxy_mode="logprob",
                target=0.9,
                **extra,
            )
    # Valid: auto-detected decision proxy, and a gateway alias with explicit mode.
    CascadeConfig(proxy_model="typesafe/jev-latest", target=0.9)
    CascadeConfig(
        proxy_model="litellm_proxy/decision/jev",
        proxy_mode="decision",
        target=0.9,
        state_keys=["text"],
        proxy_instructions="Relevant?",
    )


def test_decision_model_detection_gateway_prefix_and_explicit_flag():
    from docetl.operations.utils.api import uses_decision_model

    assert is_decision_model("litellm_proxy/typesafe/jev-latest")
    assert not is_decision_model("litellm_proxy/decision/jev")  # opaque alias
    assert uses_decision_model({"decision_model": True}, "litellm_proxy/decision/jev")
    assert not uses_decision_model({}, "litellm_proxy/decision/jev")
    assert not uses_decision_model({"decision_model": False}, "typesafe/jev-latest")
    assert uses_decision_model({}, "typesafe/jev-latest")

    api = FakeDecisionAPI()
    data = [{"id": i, "text": f"d{i}", "gt": (i % 2 == 0)} for i in range(6)]
    kept, _ = _decision_filter(
        api, model="litellm_proxy/decision/jev", decision_model=True
    ).execute(data)
    assert [r["id"] for r in kept] == [0, 2, 4]
    assert api.decision_calls == 6 and api.oracle_calls == 0


def test_resolve_and_equijoin_honor_explicit_decision_model_flag():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    alias = "litellm_proxy/decision/jev"
    console = SimpleNamespace(log=lambda *a, **k: None, file=io.StringIO())

    resolve_op = ResolveOperation.__new__(ResolveOperation)
    resolve_op.runner = runner
    resolve_op.config = {
        "name": "res",
        "type": "resolve",
        "comparison_prompt": "A={{ input1.text }} gt={{ input1.gt }}",
        "comparison_model": alias,
        "decision_model": True,
        "bypass_cache": True,
    }
    resolve_op.bypass_cache = True
    resolve_op.console = console
    matched, _cost, _ = resolve_op.compare_pair(
        resolve_op.config["comparison_prompt"], alias, {"text": "a", "gt": True}, {}
    )
    assert matched is True

    eq_op = EquijoinOperation.__new__(EquijoinOperation)
    eq_op.runner = runner
    eq_op.config = {
        "name": "eq",
        "type": "equijoin",
        "comparison_prompt": "L={{ left.text }} gt={{ left.gt }}",
        "comparison_model": alias,
        "decision_model": True,
        "bypass_cache": True,
    }
    eq_op.bypass_cache = True
    eq_op.console = console
    matched2, _cost2 = eq_op.compare_pair(
        eq_op.config["comparison_prompt"], alias, {"text": "l", "gt": False}, {}
    )
    assert matched2 is False
    assert api.decision_calls == 2 and api.oracle_calls == 0


def test_call_decision_model_retries_transient_errors():
    import litellm

    api = APIWrapper(_api_runner())
    ok = DecisionsResponse(
        model="jev-1.14.0", answers={"q": NoulAnswer(type="noul", noul=0.7)}
    )
    ok._hidden_params = {"response_cost": 0.001}
    rate = litellm.RateLimitError("slow down", "typesafe", "jev")
    timeout = litellm.Timeout("timed out", "jev", "typesafe")
    q = {"q": {"type": "noul", "instructions": "?"}}

    with patch("docetl.operations.utils.api.time.sleep") as sleep, patch(
        "docetl.operations.utils.api.systemone", side_effect=[rate, timeout, ok]
    ) as so:
        answers, cost = api.call_decision_model(
            "typesafe/jev-1.14.0", "s", q, bypass_cache=True
        )
    assert so.call_count == 3
    assert [c.args[0] for c in sleep.call_args_list] == [4, 1]
    assert answers["q"]["noul"] == pytest.approx(0.7)
    assert cost == pytest.approx(0.001)

    # Retries are bounded: a persistent rate limit eventually surfaces.
    with patch("docetl.operations.utils.api.time.sleep"), patch(
        "docetl.operations.utils.api.systemone", side_effect=rate
    ) as so:
        with pytest.raises(litellm.RateLimitError):
            api.call_decision_model("typesafe/jev-1.14.0", "s", q, bypass_cache=True)
    assert so.call_count == 5

    # Non-transient errors are not retried.
    with patch("docetl.operations.utils.api.time.sleep"), patch(
        "docetl.operations.utils.api.systemone", side_effect=ValueError("bad request")
    ) as so:
        with pytest.raises(ValueError, match="bad request"):
            api.call_decision_model("typesafe/jev-1.14.0", "s", q, bypass_cache=True)
    assert so.call_count == 1


def test_cascade_decision_state_rejects_unresolved_state_keys():
    from docetl.operations.utils.cascade_runner import _extract_decision_state

    row = {"meta": {"title": "Hi"}, "body": None}
    # Nested paths resolve; a present-but-null field is still sent as None.
    assert _extract_decision_state(row, [], ["meta.title", "body"]) == {
        "meta.title": "Hi",
        "body": None,
    }
    with pytest.raises(ValueError, match=r"\['meta.titel'\].*the input row"):
        _extract_decision_state(row, [], ["meta.titel", "body"])

    # Pairs may have different schemas: a key need only resolve on one side.
    pair = ({"name": "Acme", "city": "NYC"}, {"company": "ACME Inc"})
    assert _extract_decision_state(pair, [], ["name", "company"]) == {
        "left": {"name": "Acme"},
        "right": {"company": "ACME Inc"},
    }
    with pytest.raises(ValueError, match=r"\['nmae'\].*either record"):
        _extract_decision_state(pair, [], ["nmae", "company"])

    # Without state_keys the rendered prompt is the state, as before.
    assert _extract_decision_state(row, [{"content": "p"}], None) == "p"


def test_filter_cascade_misspelled_state_key_fails_before_scoring():
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "typo_cascade",
        "type": "filter",
        "prompt": "Doc: {{ input.text }} | gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "gpt-4o",
        "bypass_cache": True,
        "cascade": {
            "proxy_model": "typesafe/jev-latest",
            "proxy_instructions": "Is this doc relevant?",
            "state_keys": ["txet", "gt"],
            "target": 0.9,
        },
    }
    op = FilterOperation(runner, config, "gpt-4o", max_threads=2)
    data = [{"id": i, "text": f"d{i}", "gt": True} for i in range(20)]
    with pytest.raises(ValueError, match=r"cascade.state_keys \['txet'\]"):
        op.execute(data)
    assert api.decision_calls == 0


@pytest.mark.parametrize(
    "change",
    [
        {"decision_threshold": 0.99},
        {"decision_instructions": "Apply the stricter relevance policy."},
        {"decision_model": False},
    ],
)
def test_cascade_recomputes_after_oracle_change(change):
    api = FakeDecisionAPI()
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "cached_filter",
        "type": "filter",
        "prompt": "gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "typesafe/jev-latest",
        "cascade": {"proxy_model": "typesafe/jev-latest", "target": 0.9},
    }
    rows = [{"gt": True}, {"gt": False}]
    FilterOperation(runner, config, "unused", max_threads=1).execute(rows)
    before = api.decision_calls
    FilterOperation(runner, {**config, **change}, "unused", max_threads=1).execute(rows)
    assert api.decision_calls > before


def test_selection_pushdown_preserves_cascade_state_dependency():
    frame = (
        docetl.from_list([{"text": "hello"}])
        .map(
            "categorize",
            prompt="Classify {{ input.text }}",
            output={"schema": {"category": "string"}},
        )
        .filter(
            "keep",
            prompt="Evaluate {{ input.text }}",
            output={"schema": {"keep": "bool"}},
            cascade={
                "proxy_model": "typesafe/jev-latest",
                "target": 0.9,
                "state_keys": ["category"],
                "proxy_instructions": "Keep relevant categories",
            },
        )
    )
    assert apply_rules(frame.plan(), [SelectionPushdown()]) == []


@pytest.mark.parametrize("reverse", [False, True])
def test_decide_rejects_generated_column_collision(reverse):
    questions = {
        "topic": {
            "type": "choice",
            "instructions": "Topic?",
            "criteria": ["sales", "support"],
        },
        "topic_confidence": {"type": "noul", "instructions": "Confident?"},
    }
    if reverse:
        questions = dict(reversed(questions.items()))
    with pytest.raises(ValueError, match="topic_confidence"):
        _decide_op(None, questions=questions, include_scores=True)
    _decide_op(None, questions=questions, include_scores=False)


def test_direct_filter_honors_max_batch_size():
    from concurrent.futures import ThreadPoolExecutor

    runner = SimpleNamespace(config={}, api=FakeDecisionAPI(), is_cancelled=False)
    config = {
        "name": "serial",
        "type": "filter",
        "prompt": "gt={{ input.gt }}",
        "output": {"schema": {"keep": "bool"}},
        "model": "typesafe/jev-latest",
        "max_batch_size": 1,
    }
    op = FilterOperation(runner, config, "unused", max_threads=4)
    with patch(
        "docetl.operations.filter.ThreadPoolExecutor", wraps=ThreadPoolExecutor
    ) as pool:
        op.execute([{"gt": True}, {"gt": False}])
    pool.assert_called_once_with(max_workers=1)


def test_decide_fields_read_returns_none_for_dynamic_state_keys():
    cfg = {
        "name": "dyn",
        "type": "decide",
        "state_keys": ["items[idx].text"],
        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
    }
    assert DecideOperation.fields_read(cfg) is None


def test_resolve_and_equijoin_schema_validate_decision_options():
    with pytest.raises(ValueError, match="decision_threshold"):
        ResolveOperation.schema.model_validate(
            {
                "name": "r",
                "type": "resolve",
                "comparison_prompt": "{{ input1.a }} {{ input2.a }}",
                "output": {"schema": {"a": "string"}},
                "decision_model": True,
                "decision_threshold": 1.5,
            }
        )
    with pytest.raises(ValueError, match="decision_threshold"):
        EquijoinOperation.schema.model_validate(
            {
                "name": "e",
                "type": "equijoin",
                "comparison_prompt": "{{ left.a }} {{ right.a }}",
                "decision_model": True,
                "decision_threshold": -0.1,
            }
        )
    valid_resolve = ResolveOperation.schema.model_validate(
        {
            "name": "r",
            "type": "resolve",
            "comparison_prompt": "{{ input1.a }} {{ input2.a }}",
            "output": {"schema": {"a": "string"}},
            "decision_model": True,
            "decision_instructions": "Same entity?",
            "decision_threshold": 0.7,
        }
    )
    assert valid_resolve.decision_model is True
    assert valid_resolve.decision_threshold == 0.7

    with pytest.raises(ValueError, match="gleaning"):
        ResolveOperation.schema.model_validate(
            {
                "name": "r",
                "type": "resolve",
                "comparison_prompt": "{{ input1.a }} {{ input2.a }}",
                "output": {"schema": {"a": "string"}},
                "comparison_model": "typesafe/jev-latest",
                "gleaning": {"num_rounds": 1, "validation_prompt": "Check"},
            }
        )


def test_decide_rejects_unsupported_box_question_type():
    with pytest.raises(ValueError):
        DecideOperation.schema.model_validate(
            {
                "name": "b",
                "type": "decide",
                "questions": {"loc": {"type": "box", "instructions": "Find logo"}},
            }
        )


def test_call_decision_model_raises_helpful_error_when_litellm_lacks_systemone():
    runner = SimpleNamespace(
        config={},
        is_cancelled=False,
        total_token_usage=defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0}
        ),
        blocking_acquire=lambda *a, **k: None,
    )
    api = APIWrapper(runner)
    with patch("docetl.operations.utils.api.systemone", None):
        with pytest.raises(ImportError, match="litellm>=1.112.0"):
            api.call_decision_model(
                "typesafe/jev-latest",
                "hi",
                {"q": {"type": "noul", "instructions": "Greeting?"}},
                bypass_cache=True,
            )
