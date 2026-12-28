import uuid
from collections.abc import Iterator
from typing import Any

import tiktoken
from pydantic import field_validator, model_validator

from docetl.operations.base import BaseOperation, Cardinality
from docetl.operations.utils.validation import lookup_field


def _decode_token_chunks(
    tokens: list[int], encoder: tiktoken.Encoding, num_tokens: int
) -> Iterator[str]:
    """Decode bounded token chunks without splitting UTF-8 characters."""
    start = 0
    while start < len(tokens):
        end = min(start + num_tokens, len(tokens))
        while end > start:
            try:
                chunk = encoder.decode(tokens[start:end], errors="strict")
            except UnicodeDecodeError:
                end -= 1
            else:
                break
        else:
            raise ValueError(
                "num_tokens is too small to preserve a Unicode character; "
                "increase the token limit"
            )
        yield chunk
        start = end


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
            if v not in ["token_count", "delimiter"]:
                raise ValueError(
                    f"Invalid method '{v}'. Must be 'token_count' or 'delimiter'"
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

        for item in input_data:
            try:
                content = lookup_field(item, split_key)
            except Exception:
                raise KeyError(f"Split key '{split_key}' not found in item")
            doc_id = str(uuid.uuid4())

            if method == "token_count":
                token_count = method_kwargs["num_tokens"]
                tokens = encoder.encode(content, disallowed_special=())

                for chunk_num, chunk in enumerate(
                    _decode_token_chunks(tokens, encoder, token_count), start=1
                ):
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
