"""The `DecideOperation` class evaluates one or more typed System One decision
questions (`noul`, `choice`, `score`) in a single parallel pass per row
via LiteLLM's unified decision API (`litellm.systemone`).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from docetl.operations.base import BaseOperation, Cardinality
from docetl.operations.utils import strict_render
from docetl.operations.utils.validation import (
    extract_static_path_roots,
    lookup_field_strict,
)
from docetl.progress.tracker import active_tracker
from docetl.utils import extract_input_field_reads


class DecisionQuestionSpec(BaseModel):
    """Configuration for a single typed decision question."""

    type: Literal["noul", "choice", "score"]
    instructions: Any
    criteria: Any | None = None
    threshold: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "Optional threshold for `noul` questions. When set, the primary "
            "output column is a boolean (`prob >= threshold`); otherwise it is "
            "the raw float probability in [0, 1]."
        ),
    )

    @model_validator(mode="after")
    def _validate_question(self) -> "DecisionQuestionSpec":
        if self.type == "choice":
            if not isinstance(self.criteria, (dict, list)) or not self.criteria:
                raise ValueError(
                    "'choice' questions require non-empty 'criteria' (dict or list of options)"
                )
        elif self.type == "score":
            if not isinstance(self.criteria, list) or len(self.criteria) < 2:
                raise ValueError(
                    "'score' questions require 'criteria' as a list of at least 2 ordered levels"
                )
        elif self.type == "noul":
            if self.criteria is not None and not isinstance(self.criteria, dict):
                raise ValueError(
                    "'noul' questions require 'criteria' to be a dict when provided"
                )
        if self.threshold is not None and self.type != "noul":
            raise ValueError("'threshold' is only supported for 'noul' questions")
        return self

    def to_systemone_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.type,
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            if self.type == "choice" and isinstance(self.criteria, list):
                payload["criteria"] = {str(opt): None for opt in self.criteria}
            else:
                payload["criteria"] = self.criteria
        return payload


def _question_schema_fields(
    questions: dict[str, Any], include_scores: bool
) -> dict[str, str]:
    """Static output schema types for the flat columns produced by `decide`."""
    out: dict[str, str] = {}
    for q_name, raw_q in (questions or {}).items():
        q = raw_q.model_dump() if isinstance(raw_q, BaseModel) else (raw_q or {})
        q_type = q.get("type")
        if q_type == "noul":
            if q.get("threshold") is not None:
                out[q_name] = "bool"
                if include_scores:
                    out[f"{q_name}_prob"] = "float"
            else:
                out[q_name] = "float"
        elif q_type == "choice":
            out[q_name] = "string"
            if include_scores:
                out[f"{q_name}_confidence"] = "float"
                out[f"{q_name}_probabilities"] = "dict"
        elif q_type == "score":
            out[q_name] = "float"
            if include_scores:
                out[f"{q_name}_confidence"] = "float"
                out[f"{q_name}_probabilities"] = "dict"
        else:
            out[q_name] = "string"
    return out


class DecideOperation(BaseOperation):
    """Evaluate one or more typed decision questions per row using a decision
    model (e.g. TypeSafe Jev, OpenAI gpt-6-luna, Gemini Decision 1, vLLM)."""

    class schema(BaseOperation.schema):
        type: str = "decide"
        questions: dict[str, DecisionQuestionSpec]
        model: str | None = None
        state_keys: list[str] | None = None
        state: str | None = None
        include_scores: bool = False
        drop_keys: list[str] | None = None
        timeout: int | None = Field(None, gt=0)
        limit: int | None = Field(None, gt=0)
        litellm_completion_kwargs: dict[str, Any] = Field(default_factory=dict)

        @model_validator(mode="after")
        def _validate_decide(self) -> "DecideOperation.schema":
            if not self.questions:
                raise ValueError("'questions' must contain at least one question")
            if self.include_scores:
                for name, question in self.questions.items():
                    columns = _question_schema_fields({name: question}, True)
                    collisions = (columns.keys() - {name}) & self.questions.keys()
                    if collisions:
                        raise ValueError(
                            f"Score columns generated for '{name}' collide with "
                            f"question names: {sorted(collisions)}"
                        )
            if self.gleaning is not None:
                raise ValueError(
                    "'decide' does not support 'gleaning' (decision models are non-generative)"
                )
            if self.retriever is not None:
                raise ValueError(
                    "'decide' does not support 'retriever' (retrieved context would not be sent to the decision model)"
                )
            if self.state is not None and self.state_keys is not None:
                raise ValueError(
                    "Specify either 'state' (Jinja template) or 'state_keys', not both"
                )
            return self

    @classmethod
    def transform_schema(
        cls, schema: dict[str, str], config: dict[str, Any]
    ) -> dict[str, str]:
        result = dict(schema)
        result.update(
            _question_schema_fields(
                config.get("questions") or {},
                bool(config.get("include_scores", False)),
            )
        )
        for key in config.get("drop_keys") or []:
            result.pop(key, None)
        return result

    # ── plan traits ────────────────────────────────────────────────

    @classmethod
    def cardinality(cls, config: dict[str, Any]) -> Cardinality:
        if config.get("skip_on_error") or config.get("limit"):
            return Cardinality.MANY_TO_MANY
        return Cardinality.ONE_TO_ONE

    @classmethod
    def fields_read(cls, config: dict[str, Any]) -> "frozenset[str] | None":
        if config.get("state_keys"):
            # state_keys are Jinja paths ("meta.title", "items[0].href");
            # only infer dependencies for simple static paths.
            return extract_static_path_roots(config["state_keys"])
        if config.get("state") is not None:
            return extract_input_field_reads(config["state"], var="input")
        return None

    @classmethod
    def fields_written(cls, config: dict[str, Any]) -> "frozenset[str] | None":
        written = set(
            _question_schema_fields(
                config.get("questions") or {},
                bool(config.get("include_scores", False)),
            ).keys()
        )
        written.update(config.get("drop_keys") or [])
        return frozenset(written)

    @classmethod
    def is_llm(cls, config: dict[str, Any]) -> bool:
        return True

    @classmethod
    def is_row_local(cls, config: dict[str, Any]) -> bool:
        return not config.get("limit")

    @classmethod
    def preserves_order(cls, config: dict[str, Any]) -> bool:
        return True

    def _build_state(self, item: dict[str, Any]) -> Any:
        state_template = self.config.get("state")
        if state_template is not None:
            return strict_render(state_template, {"input": item})
        state_keys = self.config.get("state_keys")
        if state_keys:
            out: dict[str, Any] = {}
            for k in state_keys:
                # A misspelled or absent key must fail rather than be
                # judged as a null value.
                try:
                    out[k] = lookup_field_strict(item, k)
                except KeyError as e:
                    raise ValueError(
                        f"decide operation '{self.config.get('name')}': state key "
                        f"'{k}' could not be resolved in the input row"
                    ) from e
            return out
        return item

    def _flatten_answers(
        self,
        answers: dict[str, dict[str, Any]],
        question_specs: dict[str, DecisionQuestionSpec],
        include_scores: bool,
    ) -> dict[str, Any]:
        flat: dict[str, Any] = {}
        for q_name, spec in question_specs.items():
            ans = answers.get(q_name)
            # A missing answer must not become a confident default (0.0 /
            # False / None): raise so skip_on_error can handle the row.
            if not isinstance(ans, dict) or ans.get(spec.type) is None:
                raise ValueError(
                    f"Decision model returned no '{spec.type}' answer for "
                    f"question '{q_name}'; got {ans!r}"
                )
            if spec.type == "noul":
                prob = float(ans["noul"])
                if spec.threshold is not None:
                    flat[q_name] = prob >= spec.threshold
                    if include_scores:
                        flat[f"{q_name}_prob"] = prob
                else:
                    flat[q_name] = prob
            elif spec.type == "choice":
                flat[q_name] = ans["choice"]
                if include_scores:
                    flat[f"{q_name}_confidence"] = ans.get("confidence")
                    flat[f"{q_name}_probabilities"] = dict(
                        ans.get("probabilities") or {}
                    )
            elif spec.type == "score":
                flat[q_name] = ans["score"]
                if include_scores:
                    flat[f"{q_name}_confidence"] = ans.get("confidence")
                    flat[f"{q_name}_probabilities"] = dict(
                        ans.get("probabilities") or {}
                    )
        return flat

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        if not input_data:
            return [], 0.0

        model = self.config.get("model") or self.default_model
        include_scores = bool(self.config.get("include_scores", False))
        drop_keys = self.config.get("drop_keys") or []
        timeout_seconds = self.config.get("timeout") or 120
        bypass_cache = self.config.get("bypass_cache", self.bypass_cache)
        extra_kwargs = self.config.get("litellm_completion_kwargs", {})
        skip_on_error = bool(self.config.get("skip_on_error", False))
        limit = self.config.get("limit")

        question_specs: dict[str, DecisionQuestionSpec] = {
            k: (
                v
                if isinstance(v, DecisionQuestionSpec)
                else DecisionQuestionSpec.model_validate(v)
            )
            for k, v in self.config["questions"].items()
        }
        systemone_questions = {
            k: spec.to_systemone_dict() for k, spec in question_specs.items()
        }

        items = input_data[:limit] if limit is not None else input_data
        tracker = active_tracker()

        def _process_row(item: dict) -> tuple[dict | None, float]:
            if self.runner.is_cancelled:
                raise asyncio.CancelledError("Operation was cancelled")
            try:
                state = self._build_state(item)
                answers, cost = self.runner.api.call_decision_model(
                    model,
                    state,
                    systemone_questions,
                    timeout_seconds=timeout_seconds,
                    bypass_cache=bypass_cache,
                    extra_kwargs=extra_kwargs,
                )
                row = dict(item)
                row.update(
                    self._flatten_answers(answers, question_specs, include_scores)
                )
                for k in drop_keys:
                    row.pop(k, None)
                if tracker is not None:
                    tracker.tick()
                return row, cost
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if skip_on_error:
                    self.console.log(
                        f"[yellow]Skipping item due to decision error: {e}[/yellow]"
                    )
                    if tracker is not None:
                        tracker.tick()
                    return None, 0.0
                raise

        results: list[dict] = []
        total_cost = 0.0
        with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            for row, cost in executor.map(_process_row, items):
                total_cost += cost
                if row is not None:
                    results.append(row)

        return results, total_cost
