"""Tests for the model cascade on a map with one enum output (no LLM calls).

A fake ``runner.api`` plays the proxy and the oracle. The rendered prompt carries
the true label and what the proxy says, so the fakes can read both.
"""

import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from BARGAIN.models.AbstractModels import Oracle, Proxy
from BARGAIN.process.BARGAIN_A import BARGAIN_A

from docetl.operations.map import MapOperation
from docetl.operations.utils.cascade import (
    CascadeSpec,
    CategoricalCascade,
    GuaranteeNotSupportedError,
)
from docetl.operations.utils.cascade_runner import format_cascade_plan_lines

# Different lengths: numpy must not cut the longer ones.
LABELS = ["bug", "billing question", "feature", "other"]
CASCADE = {"proxy_model": "gpt-4o-mini", "target": 0.9}


class FakeAPI:
    def __init__(self, oracle=None):
        self.proxy_calls = self.oracle_calls = 0
        self.menus, self.oracle = set(), oracle

    def _read(self, messages, name):
        return re.search(rf"{name}=([^;]*);", messages[0]["content"]).group(1)

    def _classify_with_logprob_with_cost(self, model, messages, labels):
        self.proxy_calls += 1
        self.menus.add(tuple(labels))
        conf = float(self._read(messages, "conf"))
        return self._read(messages, "proxy"), conf, 0.0001

    def call_llm(self, model, op_type, messages, schema, **kwargs):
        self.oracle_calls += 1
        assert (model, op_type) == ("gpt-4o", "map")
        label = self.oracle or self._read(messages, "truth")
        response = {next(iter(schema)): label}
        validation = kwargs["validation_config"]
        for _ in range(validation["num_retries"]):
            if validation["validation_fn"](response)[1]:
                break
            self.oracle_calls += 1
        return SimpleNamespace(response=response, total_cost=0.01)


def make_op(cascade=CASCADE, oracle=None, **config):
    api = FakeAPI(oracle)
    runner = SimpleNamespace(config={}, api=api, is_cancelled=False)
    config = {
        "name": "triage",
        "type": "map",
        "prompt": "{{ input.id }} truth={{ input.truth }}; proxy={{ input.proxy }}; "
        "conf={{ input.conf }};",
        "output": {"schema": {"topic": f"enum[{', '.join(LABELS)}]"}},
        "model": "gpt-4o",
        "cascade": cascade,
        **config,
    }
    return MapOperation(runner, config, "gpt-4o", max_threads=4), api


def make_world(n, rng):
    """A calibrated proxy: it is right with the probability that it reports."""
    truth = rng.integers(len(LABELS), size=n)
    conf = rng.uniform(0.6, 1.0, size=n)
    wrong = (truth + rng.integers(1, len(LABELS), size=n)) % len(LABELS)
    proxy = np.where(rng.random(n) < conf, truth, wrong)
    return [
        {"id": i, "truth": LABELS[t], "proxy": LABELS[p], "conf": round(float(c), 6)}
        for i, (t, p, c) in enumerate(zip(truth, proxy, conf))
    ]


def test_every_row_gets_a_label_and_keeps_its_fields():
    data = make_world(400, np.random.default_rng(0))
    op, api = make_op()
    out, cost = op.execute(data)

    assert [{k: v for k, v in row.items() if k != "topic"} for row in out] == data
    assert {row["topic"] for row in out} == set(LABELS)
    assert np.mean([row["topic"] == row["truth"] for row in out]) >= 0.9
    assert api.menus == {tuple(LABELS)}
    # Cheaper than asking the oracle about every row.
    assert 0 < api.oracle_calls < len(data)
    assert cost == pytest.approx(api.proxy_calls * 0.0001 + api.oracle_calls * 0.01)
    assert op.cascade_stats.guarantee == "accuracy"


def test_accuracy_guarantee_coverage():
    target, delta, trials = 0.85, 0.1, 40
    hits = 0
    for trial in range(trials):
        data = make_world(600, np.random.default_rng(trial))
        spec = CascadeSpec("proxy", "accuracy", target, delta, positive_label=None)
        spec.seed = trial
        result = CategoricalCascade(
            spec, lambda d: (d["proxy"], d["conf"]), lambda d: d["truth"]
        ).run(data)
        hits += (
            np.mean([a == d["truth"] for a, d in zip(result.labels, data)]) >= target
        )
    assert hits / trials >= 1 - delta


def test_matches_bargain_itself():
    """The adapters must not change what BARGAIN_A decides."""
    data = make_world(500, np.random.default_rng(3))

    class PlainProxy(Proxy):
        def proxy_func(self, i):
            return data[i]["proxy"], data[i]["conf"]

    class PlainOracle(Oracle):
        def oracle_func(self, i, proxy_output):
            return data[i]["truth"] == proxy_output, data[i]["truth"]

    np.random.seed(5)
    expected = BARGAIN_A(
        PlainProxy(False), PlainOracle(False), 0.9, 0.05, verbose=False, seed=None
    ).process(list(range(len(data))), return_oracle_usage=True)

    spec = CascadeSpec("proxy", "accuracy", 0.9, 0.05, positive_label=None, seed=5)
    result = CategoricalCascade(
        spec, lambda d: (d["proxy"], d["conf"]), lambda d: d["truth"]
    ).run(data)
    assert (result.labels, result.escalated) == expected


@pytest.mark.parametrize(("conf", "right"), [(0.99, True), (0.5, False)])
def test_all_from_the_proxy_or_all_from_the_oracle(conf, right):
    """A proxy that is always wrong leaves nothing to it; numpy then joins an empty array."""
    data = [
        {
            "id": i,
            "truth": LABELS[i % 4],
            "proxy": LABELS[(i if right else i + 1) % 4],
            "conf": conf,
        }
        for i in range(120)
    ]
    op, api = make_op()
    out, _ = op.execute(data)
    assert [row["topic"] for row in out] == [row["truth"] for row in data]
    assert all(type(row["topic"]) is str for row in out)
    assert (api.oracle_calls < 60) is right


def test_limit_and_drop_keys():
    data = make_world(50, np.random.default_rng(1))
    op, api = make_op(limit=7, drop_keys=["proxy", "conf"])
    out, _ = op.execute(data)
    assert [set(row) for row in out] == [{"id", "truth", "topic"}] * 7
    assert api.proxy_calls == 7
    assert op.execute([]) == ([], 0.0)


def test_max_batch_size_limits_the_parallel_calls():
    op, api = make_op(max_batch_size=2)
    lock, running, peak, call_llm = threading.Lock(), 0, 0, api.call_llm

    def spy(*args, **kwargs):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.005)
        with lock:
            running -= 1
        return call_llm(*args, **kwargs)

    api.call_llm = spy
    op.execute(make_world(60, np.random.default_rng(1)))
    assert peak == 2


def test_oracle_answer_that_is_no_label_is_retried_then_an_error():
    op, api = make_op(oracle="spam", num_retries_on_validate_failure=2)
    with pytest.raises(ValueError, match="answered 'spam' for 'topic'.*{'id': 0"):
        op.execute(make_world(1, np.random.default_rng(1)))
    assert api.oracle_calls == 3


def test_oracle_timeout_is_a_clear_error():
    op, api = make_op()
    api.call_llm = lambda *a, **k: SimpleNamespace(response=None, total_cost=0.0)
    with pytest.raises(ValueError, match="gpt-4o did not answer in time"):
        op.execute(make_world(1, np.random.default_rng(1)))


def test_identical_rerun_is_cached(cascade_cache):
    data = make_world(60, np.random.default_rng(2))
    first, cost = make_op()[0].execute(data)
    op, api = make_op()
    assert op.execute(data) == (first, cost)
    assert api.proxy_calls == api.oracle_calls == 0


def test_tui_shows_the_proxy_label_of_each_row():
    pytest.importorskip("textual")
    from docetl.progress.tracker import ProgressTracker, set_active_tracker
    from docetl.tui.app import _render_cascade_doc

    data = make_world(80, np.random.default_rng(4))
    tracker = ProgressTracker()
    tracker.op_start("op", "map", "gpt-4o", total=len(data))
    set_active_tracker(tracker)
    try:
        make_op()[0].execute(data)
    finally:
        set_active_tracker(None)
    info = tracker.snapshot().get("op").cascade_info
    assert info["is_binary"] is False
    assert info["item_proxy_labels"] == [row["proxy"] for row in data]
    assert info["item_proxy_scores"] == [row["conf"] for row in data]
    text = _render_cascade_doc(info, 5).plain
    assert f"{data[5]['proxy']}  ({data[5]['conf']:.0%})" in text
    assert ("oracle" if info["item_escalated"][5] else "proxy\n") in text


def test_plan_panel_shows_the_default_guarantee():
    lines = format_cascade_plan_lines(CASCADE, op_type="map", oracle_model="gpt-4o")
    assert "accuracy" in "\n".join(lines)


def validate(**config):
    base = {
        "name": "m",
        "type": "map",
        "prompt": "{{ input.x }}?",
        "output": {"schema": {"topic": "enum[a, b, c]"}},
        "cascade": CASCADE,
    }
    return MapOperation.schema.model_validate({**base, **config})


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"output": {"schema": {"topic": "string"}}}, "type enum"),
        ({"output": {"schema": {"topic": "list[enum[a, b]]"}}}, "type enum"),
        ({"output": {"schema": {"a": "enum[a, b]", "b": "str"}}}, "exactly one"),
        ({"output": {"schema": {"topic": "enum[a]"}}}, "2 to 9"),
        ({"output": {"schema": {"topic": "enum[a, b, a]"}}}, "different"),
        ({"output": {"schema": {"topic": "enum[a, b, ]"}}}, "2 to 9"),
        ({"output": {"schema": {"topic": "enum[0,1,2,3,4,5,6,7,8,9]"}}}, "2 to 9"),
        ({"cascade": {**CASCADE, "guarantee": "recall"}}, "positive class"),
        ({"cascade": {**CASCADE, "proxy_mode": "embedding"}}, "yes/no"),
        ({"cascade": {**CASCADE, "proxy_mode": "decision"}}, "yes/no"),
        ({"validate": ["output['topic'] != 'a'"]}, "combined with validate"),
        ({"gleaning": {"num_rounds": 1, "validation_prompt": "ok?"}}, "gleaning"),
        ({"retriever": "index", "skip_on_error": True}, "retriever, skip_on_error"),
        ({"flush_partial_results": True}, "flush_partial_results"),
        ({"manually_fix_errors": True}, "manually_fix_errors"),
        ({"output": {"schema": {"topic": "enum[a, b]"}, "n": 3}}, "output.n"),
    ],
)
def test_config_that_a_cascade_cannot_run_is_rejected(config, message):
    with pytest.raises(ValueError, match=message):
        validate(**config)


def test_valid_config_and_engine_guard():
    assert validate().cascade.guarantee is None
    assert validate(cascade={**CASCADE, "guarantee": "accuracy"}, model="gpt-4o")
    with pytest.raises(GuaranteeNotSupportedError, match="positive label"):
        CategoricalCascade(
            CascadeSpec("p", "precision", 0.9, positive_label=None), None, None
        )
