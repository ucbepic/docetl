import itertools
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import tiktoken
from pydantic import field_validator, model_validator

from docetl.operations.base import BaseOperation, Cardinality
from docetl.operations.utils import InvalidOutputError, strict_render
from docetl.operations.utils.llm_split import (
    LLM_SPLIT_OPTIONS,
    option,
    scan_document,
)
from docetl.operations.utils.validation import lookup_field

logger = logging.getLogger(__name__)


class SplitOperation(BaseOperation):
    """
    A class that implements a split operation on input data, dividing it into manageable chunks.

    This class extends BaseOperation to:
    1. Split input data into chunks of specified size based on the 'split_key' and 'token_count' configuration.
    2. Assign unique identifiers to each original document and number chunks sequentially.
    3. Return results containing:
       - {split_key}_chunk: The content of the split chunk.
       - {name}_id: A unique identifier for each original document.
       - {name}_chunk_num: The sequential number of the chunk within its original document.
    """

    class schema(BaseOperation.schema):
        type: str = "split"
        split_key: str
        method: str
        method_kwargs: dict[str, Any]
        model: str | None = None

        @field_validator("method")
        def validate_method(cls, v):
            if v not in ["token_count", "delimiter", "llm"]:
                raise ValueError(
                    f"Invalid method '{v}'. Must be 'token_count', 'delimiter', or 'llm'"
                )
            return v

        @model_validator(mode="after")
        def validate_method_kwargs(self):
            if self.method == "token_count":
                num_tokens = self.method_kwargs.get("num_tokens")
                if num_tokens is None or num_tokens <= 0:
                    raise ValueError("'num_tokens' must be a positive integer")
            elif self.method == "delimiter":
                if "delimiter" not in self.method_kwargs:
                    raise ValueError("'delimiter' is required for delimiter method")
            elif self.method == "llm":
                allowed = {"split_criteria_prompt", *LLM_SPLIT_OPTIONS}
                unknown = self.method_kwargs.keys() - allowed
                if unknown:
                    raise ValueError(f"Unknown llm method_kwargs: {sorted(unknown)}")
                prompt = self.method_kwargs.get("split_criteria_prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(
                        "'split_criteria_prompt' is required for llm method"
                    )
                if not self.model:
                    raise ValueError("'model' is required for llm method")
                # Documented as unsupported: quail's strict mode conflicts with the
                # free-form JSON this method requests (see docs/operators/split.md).
                if self.model.startswith("quail/"):
                    raise ValueError(
                        "quail/ models are unsupported for llm splitting in strict mode"
                    )
                for key, (_, minimum) in LLM_SPLIT_OPTIONS.items():
                    value = option(self.method_kwargs, key)
                    if type(value) is not int or value < minimum:
                        raise ValueError(
                            f"'{key}' must be a valid integer token or character count"
                        )
                if option(self.method_kwargs, "overlap_tokens") >= option(
                    self.method_kwargs, "window_tokens"
                ):
                    raise ValueError("overlap_tokens must be less than window_tokens")
            return self

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.config["name"]

    @classmethod
    def transform_schema(cls, schema, config):
        result = super().transform_schema(schema, config)
        if config.get("split_key"):
            result[f"{config['split_key']}_chunk"] = "string"
        name = config.get("name", "split")
        result[f"{name}_id"] = "string"
        result[f"{name}_chunk_num"] = "integer"
        return result

    # ── plan traits ────────────────────────────────────────────────
    # Not deterministic: each source document gets a fresh uuid as
    # {name}_id.

    @classmethod
    def cardinality(cls, config: dict[str, Any]) -> Cardinality:
        return Cardinality.ONE_TO_MANY

    @classmethod
    def fields_read(cls, config: dict[str, Any]) -> "frozenset[str] | None":
        if not config.get("split_key"):
            return None
        return frozenset({config["split_key"]})

    @classmethod
    def fields_written(cls, config: dict[str, Any]) -> "frozenset[str] | None":
        if not config.get("split_key"):
            return None
        name = config.get("name", "split")
        return frozenset(
            {f"{config['split_key']}_chunk", f"{name}_id", f"{name}_chunk_num"}
        )

    @classmethod
    def is_row_local(cls, config: dict[str, Any]) -> bool:
        return True

    @classmethod
    def preserves_order(cls, config: dict[str, Any]) -> bool:
        return True

    @classmethod
    def is_llm(cls, config: dict[str, Any]) -> bool:
        return config.get("method") == "llm"

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        split_key = self.config["split_key"]
        method = self.config["method"]
        method_kwargs = self.config["method_kwargs"]
        try:
            encoder = tiktoken.encoding_for_model(
                self.config["method_kwargs"]
                .get("model", self.default_model)
                .split("/")[-1]
            )
        except Exception:
            encoder = tiktoken.encoding_for_model("gpt-4o")

        results = []
        cost = 0.0

        if method == "llm":

            def process(item):
                content = lookup_field(item, split_key)
                criteria = strict_render(
                    method_kwargs["split_criteria_prompt"], {"input": item}
                )
                doc_cost = 0.0

                def call_fn(window_text, notes, cursor_marker):
                    nonlocal doc_cost
                    schema = {"split_phrases": "list[str]", "notes": "str"}
                    prompt = (
                        f"Split criteria: {criteria}\nPrevious notes: {notes}\n"
                        "Return split_phrases and notes. Each phrase must be the first "
                        "5-10 words of a NEW chunk copied verbatim, in reading order. "
                        "Only return confident boundaries after <CURSOR>. Carry context in notes.\n"
                        + window_text[:cursor_marker]
                        + "<CURSOR>"
                        + window_text[cursor_marker:]
                    )
                    response = self.runner.api.call_llm(
                        model=self.config["model"],
                        op_type="split",
                        messages=[{"role": "user", "content": prompt}],
                        output_schema=schema,
                        bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
                        litellm_completion_kwargs=self.config.get(
                            "litellm_completion_kwargs", {}
                        ),
                        op_config=self.config,
                    )
                    doc_cost += response.total_cost
                    try:
                        return self.runner.api.parse_llm_response(
                            response.response,
                            schema=schema,
                            manually_fix_errors=self.manually_fix_errors,
                        )[0]
                    except (InvalidOutputError, ValueError, IndexError) as e:
                        # None is treated as "no boundary" by scan_document.
                        logger.debug("Unparseable split response: %s", e)
                        return None

                offsets, _ = scan_document(
                    content,
                    call_fn,
                    {**method_kwargs, "encoder": encoder},
                )
                doc_id = str(uuid.uuid4())
                return [
                    dict(
                        item,
                        **{
                            f"{split_key}_chunk": content[start:end],
                            f"{self.name}_id": doc_id,
                            f"{self.name}_chunk_num": number,
                        },
                    )
                    for number, (start, end) in enumerate(
                        itertools.pairwise(offsets), 1
                    )
                ], doc_cost

            with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
                for rows, doc_cost in executor.map(process, input_data):
                    results.extend(rows)
                    cost += doc_cost
            return results, cost

        for item in input_data:
            try:
                content = lookup_field(item, split_key)
            except Exception:
                raise KeyError(f"Split key '{split_key}' not found in item")
            doc_id = str(uuid.uuid4())

            if method == "token_count":
                token_count = method_kwargs["num_tokens"]
                tokens = encoder.encode(content)

                for chunk_num, i in enumerate(
                    range(0, len(tokens), token_count), start=1
                ):
                    chunk_tokens = tokens[i : i + token_count]
                    chunk = encoder.decode(chunk_tokens)

                    result = item.copy()
                    result.update(
                        {
                            f"{split_key}_chunk": chunk,
                            f"{self.name}_id": doc_id,
                            f"{self.name}_chunk_num": chunk_num,
                        }
                    )
                    results.append(result)

            elif method == "delimiter":
                delimiter = method_kwargs["delimiter"]
                num_splits_to_group = method_kwargs.get("num_splits_to_group", 1)
                chunks = content.split(delimiter)

                # Get rid of empty chunks
                chunks = [chunk for chunk in chunks if chunk.strip()]

                for chunk_num, i in enumerate(
                    range(0, len(chunks), num_splits_to_group), start=1
                ):
                    grouped_chunks = chunks[i : i + num_splits_to_group]
                    joined_chunk = delimiter.join(grouped_chunks).strip()

                    result = item.copy()
                    result.update(
                        {
                            f"{split_key}_chunk": joined_chunk,
                            f"{self.name}_id": doc_id,
                            f"{self.name}_chunk_num": chunk_num,
                        }
                    )
                    results.append(result)

        return results, cost
