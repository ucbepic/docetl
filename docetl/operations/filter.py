"""The `FilterOperation` class is a subclass of `BaseOperation` that implements a filtering operation on input data using a language model."""

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from litellm.utils import ModelResponse
from pydantic import model_validator

from docetl.operations.base import Cardinality
from docetl.operations.map import MapOperation
from docetl.operations.utils import strict_render
from docetl.operations.utils.api import (
    DEFAULT_DECISION_NOUL_INSTRUCTIONS,
    OutputMode,
    uses_decision_model,
)

# Re-exported for backwards compatibility; the canonical definition now lives in
# cascade_runner so all operators share one config.
from docetl.operations.utils.cascade_runner import (  # noqa: F401
    CascadeConfig,
    CascadeMixin,
)
from docetl.progress.tracker import active_tracker

# Map/filter options that have no meaning on a decision model (config key ->
# reason). They are rejected rather than silently ignored.
_DECISION_UNSUPPORTED_OPTIONS = {
    "gleaning": "decision models return calibrated probabilities, not generative text",
    "agent": "decision models cannot drive an agent",
    "validate": "there is no generated output to validate or retry",
    "pdf_url_key": "the PDF would not be sent to the decision model",
    "retriever": "retrieved context would not be sent to the decision model",
    "enable_observability": "there is no prompt/response transcript to record",
    "batch_prompt": "decision models evaluate one row per call",
    "tools": "decision models cannot call tools",
    "calibrate": "calibration context would not be sent to the decision model",
}


def _decision_unsupported(config: dict[str, Any]) -> list[str]:
    """Problems that make *config* unusable on a decision-model filter."""
    problems = [
        f"'{key}' ({why})"
        for key, why in _DECISION_UNSUPPORTED_OPTIONS.items()
        if config.get(key)
    ]
    if "_short_explanation" in ((config.get("output") or {}).get("schema") or {}):
        problems.append(
            "'_short_explanation' in output.schema (decision models do not "
            "generate explanations)"
        )
    return problems


def _decision_unsupported_error(name: str, problems: list[str]) -> ValueError:
    return ValueError(
        f"Filter '{name}' uses a decision model, which does not support: "
        + "; ".join(problems)
        + ". Remove these options or use a chat model."
    )


class FilterOperation(MapOperation, CascadeMixin):
    class schema(MapOperation.schema):
        type: str = "filter"
        prompt: str
        output: dict[str, Any]
        cascade: CascadeConfig | None = None
        # Force (true) or forbid (false) the decision-model path; when unset
        # the model name is auto-detected. Needed for gateway aliases.
        decision_model: bool | None = None

        @model_validator(mode="after")
        def validate_cascade_inputs(self):
            if self.cascade is not None:
                if self.agent is not None:
                    raise ValueError(
                        "agent cannot yet be combined with cascade. Remove the "
                        "cascade block or run the filter without an agent."
                    )
                bad = [
                    name
                    for name in ("pdf_url_key", "retriever")
                    if getattr(self, name, None)
                ]
                if bad:
                    raise ValueError(
                        "cascade cannot yet be combined with "
                        + " or ".join(bad)
                        + " (the proxy/oracle would not receive the PDF or "
                        "retrieved context). Remove the cascade block or these "
                        "inputs."
                    )
            return self

        @model_validator(mode="after")
        def validate_decision_model_constraints(self):
            # When the decision model only comes from the pipeline's
            # default_model it is not visible here; _execute_decision repeats
            # this check at run time.
            if uses_decision_model({"decision_model": self.decision_model}, self.model):
                problems = _decision_unsupported(
                    {
                        **{
                            key: getattr(self, key, None)
                            for key in _DECISION_UNSUPPORTED_OPTIONS
                        },
                        "validate": self.validation_rules,
                        "output": self.output,
                    }
                )
                if problems:
                    raise _decision_unsupported_error(self.name, problems)
            return self

        @model_validator(mode="after")
        def validate_filter_output_schema(self):
            # Check that schema exists and has the right structure for filtering
            schema_dict = self.output["schema"]

            # Filter out _short_explanation for validation
            schema = {k: v for k, v in schema_dict.items() if k != "_short_explanation"}
            if len(schema) != 1:
                raise ValueError(
                    "The 'schema' in 'output' configuration must have exactly one key-value pair that maps to a boolean value"
                )

            key, value = next(iter(schema.items()))
            if value not in ["bool", "boolean"]:
                raise TypeError(
                    f"The value in the 'schema' must be of type bool, got {value}"
                )

            return self

    @classmethod
    def transform_schema(cls, schema, config):
        # The filter's decision key is consumed (popped from each kept row),
        # so unlike map, the declared output schema does not survive.
        result = super().transform_schema(schema, config)
        filter_keys = [
            k
            for k in ((config.get("output") or {}).get("schema") or {})
            if k != "_short_explanation"
        ]
        if filter_keys:
            result.pop(filter_keys[0], None)
        return result

    # ── plan traits ────────────────────────────────────────────────

    @classmethod
    def fields_read(cls, config: dict[str, Any]) -> frozenset[str] | None:
        reads = super().fields_read(config)
        if reads is None:
            return None
        cascade = config.get("cascade") or {}
        keys = (
            cascade.state_keys
            if isinstance(cascade, CascadeConfig)
            else cascade.get("state_keys")
        )
        roots = set()
        for key in keys or []:
            # A dynamic index or other Jinja expression can read additional
            # fields. Only infer dependencies for simple static paths.
            match = re.fullmatch(r"([A-Za-z_]\w*)(?:\.\w+|\[\d+\])*", key)
            if match is None:
                return None
            roots.add(match.group(1))
        return reads | roots

    @classmethod
    def cardinality(cls, config: dict[str, Any]) -> Cardinality:
        # Always a subset of the input rows: skip_on_error, limit, and
        # validate failures only drop more of them.
        return Cardinality.SELECTION

    # fields_written and is_llm are inherited from MapOperation: the
    # decision key is in output.schema (overwritten then popped — a write
    # by the added-overwritten-or-removed definition), and the map body
    # already covers drop_keys, observability, and retriever-output keys.

    @classmethod
    def fields_removed(cls, config: dict[str, Any]) -> "frozenset[str]":
        # The decision key is popped from every kept row.
        removed = set(super().fields_removed(config))
        removed.update(
            k
            for k in ((config.get("output") or {}).get("schema") or {})
            if k != "_short_explanation"
        )
        return frozenset(removed)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._filter_key = next(
            iter(
                [
                    k
                    for k in self.config["output"]["schema"].keys()
                    if k != "_short_explanation"
                ]
            )
        )
        self._filter_is_build = False

    def _limit_applies_to_inputs(self) -> bool:
        return False

    def _handle_result(self, result: dict[str, Any]) -> tuple[dict | None, bool]:
        keep_record = bool(result.get(self._filter_key))
        result.pop(self._filter_key, None)

        if self._filter_is_build or keep_record:
            return result, keep_record
        return None, False

    def execute(
        self, input_data: list[dict], is_build: bool = False
    ) -> tuple[list[dict], float]:
        """
        Executes the filter operation on the input data.

        Args:
            input_data (list[dict]): A list of dictionaries to process.
            is_build (bool): Whether the operation is being executed in the build phase. Defaults to False.

        Returns:
            tuple[list[dict], float]: A tuple containing the filtered list of dictionaries
            and the total cost of the operation.
        """
        previous_state = self._filter_is_build
        self._filter_is_build = is_build
        try:
            # Model cascade is a batch-level rewrite (proxy-all -> calibrate ->
            # escalate). It is only meaningful for real filtering, not the
            # build/optimize phase, so fall back to the normal map path there.
            if self.config.get("cascade") and not is_build:
                return self._execute_cascade(input_data)
            model = self.config.get("model", self.default_model)
            if uses_decision_model(self.config, model):
                return self._execute_decision(input_data, model)
            return super().execute(input_data)
        finally:
            self._filter_is_build = previous_state

    def _execute_decision(
        self, input_data: list[dict], model: str
    ) -> tuple[list[dict], float]:
        """Run the filter directly via a decision model's ``noul`` primitive."""
        problems = _decision_unsupported(self.config)
        if problems:
            raise _decision_unsupported_error(self.config["name"], problems)
        if not input_data:
            return [], 0.0

        limit = self.config.get("limit")
        drop_keys = set(self.config.get("drop_keys") or [])
        skip_on_error = bool(self.config.get("skip_on_error", False))
        tracker = active_tracker()

        def _eval_item(item: dict) -> tuple[dict | None, bool, float]:
            try:
                keep, cost = self._decision_predict(item, model)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if not skip_on_error:
                    raise
                self.console.log(
                    f"[yellow]Skipping item due to decision error: {e}[/yellow]"
                )
                if tracker is not None:
                    tracker.tick()
                return None, False, 0.0
            result = {k: v for k, v in item.items() if k not in drop_keys}
            result[self._filter_key] = keep
            handled, counts_towards_limit = self._handle_result(result)
            if tracker is not None:
                tracker.tick()
            return handled, counts_towards_limit, cost

        # Without a limit, submit everything at once. With one, submit
        # limit-sized windows (as MapOperation does) so we stop issuing calls
        # once enough rows pass; every call that was issued is still costed.
        workers = self.max_batch_size or self.max_threads or 1
        window = len(input_data) if limit is None else max(1, limit)

        results: list[dict] = []
        total_cost = 0.0
        kept_count = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, len(input_data), window):
                outcomes = list(
                    executor.map(_eval_item, input_data[start : start + window])
                )
                total_cost += sum(cost for _, _, cost in outcomes)
                for handled, counts_towards_limit, _ in outcomes:
                    if limit is not None and kept_count >= limit:
                        break
                    if handled is not None:
                        results.append(handled)
                    if counts_towards_limit:
                        kept_count += 1
                if limit is not None and kept_count >= limit:
                    break
        return results, total_cost

    def _decision_predict(self, item: dict, model: str) -> tuple[bool, float]:
        """Evaluate the filter predicate for one row on a decision model.

        Returns ``(keep, cost)``. Shared by the direct decision path and the
        cascade oracle so both honor ``decision_instructions`` /
        ``decision_threshold``.
        """
        if self.runner.is_cancelled:
            raise asyncio.CancelledError("Operation was cancelled")
        rendered = strict_render(self.config["prompt"], {"input": item})
        keep, _prob, cost = self.runner.api.classify_with_decision_model_with_cost(
            model,
            rendered,
            instructions=self.config.get(
                "decision_instructions", DEFAULT_DECISION_NOUL_INSTRUCTIONS
            ),
            positive_label=True,
            negative_label=False,
            threshold=float(self.config.get("decision_threshold", 0.5)),
            timeout_seconds=self.config.get("timeout", 120),
            bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
            extra_kwargs=self.config.get("litellm_completion_kwargs", {}),
        )
        return bool(keep), cost

    def _execute_cascade(self, input_data: list[dict]) -> tuple[list[dict], float]:
        """Run the filter as a guarantee-bearing proxy/oracle cascade.

        Builds two thin adapters over the operation's prompt -- a cheap proxy
        (single-token logprob classification) and the existing full-quality
        oracle call -- and hands them to the shared cascade runner. Records the
        engine labels positive (kept) are returned in input order. Default
        guarantee is ``recall`` (don't drop relevant docs).
        """
        if not input_data:
            return [], 0.0

        oracle_model = self.config.get("model", self.default_model)
        schema = self.config["output"]["schema"]
        structured_mode = (
            self.config.get("output", {}).get("mode")
            == OutputMode.STRUCTURED_OUTPUT.value
        )

        def render_messages(item: dict) -> list[dict[str, str]]:
            rendered = strict_render(self.config["prompt"], {"input": item})
            return [{"role": "user", "content": rendered}]

        oracle_is_decision = uses_decision_model(self.config, oracle_model)
        if oracle_is_decision:
            problems = _decision_unsupported(self.config)
            if problems:
                raise _decision_unsupported_error(self.config["name"], problems)

        def oracle_predict(item: dict) -> tuple[bool, float]:
            if oracle_is_decision:
                # Decision models have no chat-completion endpoint.
                return self._decision_predict(item, oracle_model)
            if self.runner.is_cancelled:
                raise asyncio.CancelledError("Operation was cancelled")
            llm_result = self.runner.api.call_llm(
                oracle_model,
                "filter",
                render_messages(item),
                schema,
                timeout_seconds=self.config.get("timeout", 120),
                max_retries_per_timeout=self.config.get("max_retries_per_timeout", 2),
                bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
                litellm_completion_kwargs=self.config.get(
                    "litellm_completion_kwargs", {}
                ),
                op_config=self.config,
            )
            response = llm_result.response
            if isinstance(response, ModelResponse):
                parsed = self.runner.api.parse_llm_response(
                    response, schema=schema, use_structured_output=structured_mode
                )[0]
            else:
                parsed = response
            return bool(parsed.get(self._filter_key)), llm_result.total_cost

        result, cost = self._run_binary_cascade(
            items=input_data,
            render_messages=render_messages,
            proxy_labels=[True, False],
            oracle_predict=oracle_predict,
            default_guarantee="recall",
            op_label="filter",
        )

        kept_indices = [i for i, lbl in enumerate(result.labels) if bool(lbl)]
        tracker = active_tracker()
        if tracker is not None:
            tracker.update_cascade_info({"kept_input_indices": kept_indices})

        kept = [input_data[i] for i in kept_indices]
        return kept, cost
