"""The `FilterOperation` class is a subclass of `BaseOperation` that implements a filtering operation on input data using a language model."""

import asyncio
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
    is_decision_model,
)

# Re-exported for backwards compatibility; the canonical definition now lives in
# cascade_runner so all operators share one config.
from docetl.operations.utils.cascade_runner import (  # noqa: F401
    CascadeConfig,
    CascadeMixin,
)
from docetl.progress.tracker import active_tracker


class FilterOperation(MapOperation, CascadeMixin):
    class schema(MapOperation.schema):
        type: str = "filter"
        prompt: str
        output: dict[str, Any]
        cascade: CascadeConfig | None = None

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
            if self.model and is_decision_model(self.model):
                if self.gleaning is not None:
                    raise ValueError(
                        "Decision models do not support 'gleaning' (they return "
                        "calibrated probabilities, not generative text)."
                    )
                if self.agent is not None:
                    raise ValueError(
                        "Decision models cannot be combined with 'agent'."
                    )
                if "_short_explanation" in (self.output or {}).get("schema", {}):
                    raise ValueError(
                        "Decision models do not support '_short_explanation' in "
                        "output.schema."
                    )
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
            if is_decision_model(model):
                return self._execute_decision(input_data, model)
            return super().execute(input_data)
        finally:
            self._filter_is_build = previous_state

    def _execute_decision(
        self, input_data: list[dict], model: str
    ) -> tuple[list[dict], float]:
        """Run the filter directly via a decision model's ``noul`` primitive."""
        if not input_data:
            return [], 0.0

        prompt_template = self.config["prompt"]
        instructions = self.config.get(
            "decision_instructions", DEFAULT_DECISION_NOUL_INSTRUCTIONS
        )
        threshold = float(self.config.get("decision_threshold", 0.5))
        timeout_seconds = self.config.get("timeout", 120)
        bypass_cache = self.config.get("bypass_cache", self.bypass_cache)
        extra_kwargs = self.config.get("litellm_completion_kwargs", {})
        limit = self.config.get("limit")

        def _eval_item(item: dict) -> tuple[dict | None, float]:
            if self.runner.is_cancelled:
                raise asyncio.CancelledError("Operation was cancelled")
            rendered = strict_render(prompt_template, {"input": item})
            keep, _prob, cost = (
                self.runner.api.classify_with_decision_model_with_cost(
                    model,
                    rendered,
                    instructions=instructions,
                    positive_label=True,
                    negative_label=False,
                    threshold=threshold,
                    timeout_seconds=timeout_seconds,
                    bypass_cache=bypass_cache,
                    extra_kwargs=extra_kwargs,
                )
            )
            result = dict(item)
            result[self._filter_key] = bool(keep)
            handled, _ = self._handle_result(result)
            return handled, cost

        results: list[dict] = []
        total_cost = 0.0
        with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            for handled, cost in executor.map(_eval_item, input_data):
                total_cost += cost
                if handled is not None:
                    results.append(handled)
                    if limit is not None and len(results) >= limit:
                        break
        return results, total_cost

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

        def oracle_predict(item: dict) -> tuple[bool, float]:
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
