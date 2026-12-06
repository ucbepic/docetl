"""
The `EquijoinOperation` class is a subclass of `BaseOperation` that performs an equijoin operation on two datasets. It uses a combination of blocking techniques and LLM-based comparisons to efficiently join the datasets.
"""

import asyncio
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, cpu_count
from typing import Any, Optional

import numpy as np
from litellm import model_cost
from pydantic import Field, field_validator, model_validator
from rich.console import Console
from rich.prompt import Confirm

from docetl.operations.base import BaseOperation
from docetl.operations.utils import strict_render
from docetl.operations.utils.api import (
    decision_noul_options,
    uses_decision_model,
)
from docetl.operations.utils.blocking import RuntimeBlockingOptimizer
from docetl.operations.utils.cascade_runner import CascadeConfig, CascadeMixin
from docetl.operations.utils.progress import RichLoopBar
from docetl.utils import (
    completion_cost,
    ensure_non_jinja_prompt_confirmed,
    has_jinja_syntax,
)

# Global variables to store shared data
_right_data = None
_blocking_conditions = None


def init_worker(right_data, blocking_conditions):
    global _right_data, _blocking_conditions
    _right_data = right_data
    _blocking_conditions = blocking_conditions


def is_match(left_item: dict[str, Any], right_item: dict[str, Any]) -> bool:
    return any(
        eval(condition, {"left": left_item, "right": right_item})
        for condition in _blocking_conditions
    )


# LLM-based comparison for blocked pairs
def get_hashable_key(item: dict) -> str:
    return json.dumps(item, sort_keys=True)


def process_left_item(
    left_item: dict[str, Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    return [
        (left_item, right_item)
        for right_item in _right_data
        if is_match(left_item, right_item)
    ]


class EquijoinOperation(BaseOperation, CascadeMixin):
    class schema(BaseOperation.schema):
        type: str = "equijoin"
        comparison_prompt: str
        output: dict[str, Any] | None = None
        blocking_threshold: float | None = None
        blocking_target_recall: float | None = None
        blocking_conditions: list[str] | None = None
        limits: dict[str, int] | None = None
        comparison_model: str | None = None
        cascade: Optional[CascadeConfig] = None
        decision_model: bool | None = None
        decision_instructions: str | None = None
        decision_threshold: float | None = Field(None, ge=0.0, le=1.0)
        optimize: bool | None = None
        embedding_model: str | None = None
        embedding_batch_size: int | None = None
        compare_batch_size: int | None = None
        limit_comparisons: int | None = None
        blocking_keys: dict[str, list[str]] | None = None
        timeout: int | None = None
        litellm_completion_kwargs: dict[str, Any] = {}

        @model_validator(mode="after")
        def validate_decision_model_constraints(self) -> Any:
            if uses_decision_model(
                {"decision_model": self.decision_model}, self.comparison_model
            ) and self.gleaning is not None:
                raise ValueError(
                    "Decision models do not support 'gleaning' on equijoin."
                )
            return self

        @field_validator("blocking_keys")
        def validate_blocking_keys(cls, v):
            if v is not None:
                if "left" not in v or "right" not in v:
                    raise ValueError(
                        "Both 'left' and 'right' must be specified in 'blocking_keys'"
                    )
            return v

        @field_validator("limits")
        def validate_limits(cls, v):
            if v is not None:
                if "left" not in v or "right" not in v:
                    raise ValueError(
                        "Both 'left' and 'right' must be specified in 'limits'"
                    )
            return v

        @field_validator("comparison_prompt")
        def validate_comparison_prompt(cls, v):
            # Check if it has Jinja syntax
            if not has_jinja_syntax(v):
                # This will be handled during initialization with user confirmation
                return v
            # If it has Jinja syntax, validate it's a valid template
            from jinja2 import Template

            try:
                Template(v)
            except Exception as e:
                raise ValueError(
                    f"Invalid Jinja2 template in 'comparison_prompt': {str(e)}"
                )
            return v

    # ── plan traits ────────────────────────────────────────────────
    # Two-input join: rewrite rules treat it as an immovable boundary,
    # so only the cost trait matters. The single-input fields_read/
    # fields_written contracts don't apply; both stay None.

    @classmethod
    def is_llm(cls, config):
        return True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Note: equijoin uses left and right; strict_render appends both.
        ensure_non_jinja_prompt_confirmed(
            self.config,
            "comparison_prompt",
            "_append_document_to_comparison_prompt",
            console=self.console,
            status=self.status,
        )

    def compare_pair(
        self,
        comparison_prompt: str,
        model: str,
        item1: dict,
        item2: dict,
        timeout_seconds: int = 120,
        max_retries_per_timeout: int = 2,
    ) -> tuple[bool, float]:
        """
        Compares two items using an LLM model to determine if they match.

        Args:
            comparison_prompt (str): The prompt template for comparison.
            model (str): The LLM model to use for comparison.
            item1 (dict): The first item to compare.
            item2 (dict): The second item to compare.
            timeout_seconds (int): The timeout for the LLM call in seconds.
            max_retries_per_timeout (int): The maximum number of retries per timeout.

        Returns:
            tuple[bool, float]: A tuple containing a boolean indicating whether the items match and the cost of the comparison.
        """

        try:
            prompt = strict_render(comparison_prompt, {"left": item1, "right": item2})
        except Exception as e:
            self.console.log(f"[red]Error rendering prompt: {e}[/red]")
            return False, 0
        if uses_decision_model(self.config, model):
            if self.config.get("gleaning") is not None:
                raise ValueError(
                    "Decision models do not support 'gleaning' on equijoin."
                )
            decision_instructions, decision_threshold = decision_noul_options(
                self.config
            )
            is_match, _prob, cost = (
                self.runner.api.classify_with_decision_model_with_cost(
                    model,
                    prompt,
                    instructions=decision_instructions,
                    positive_label=True,
                    negative_label=False,
                    threshold=decision_threshold,
                    timeout_seconds=timeout_seconds,
                    bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
                    extra_kwargs=self.config.get("litellm_completion_kwargs", {}),
                )
            )
            return bool(is_match), cost
        response = self.runner.api.call_llm(
            model,
            "compare",
            [{"role": "user", "content": prompt}],
            {"is_match": "bool"},
            timeout_seconds=timeout_seconds,
            max_retries_per_timeout=max_retries_per_timeout,
            bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
            litellm_completion_kwargs=self.config.get("litellm_completion_kwargs", {}),
            op_config=self.config,
        )
        cost = 0
        try:
            cost = response.total_cost
            output = self.runner.api.parse_llm_response(
                response.response, {"is_match": "bool"}
            )[0]
        except Exception as e:
            self.console.log(f"[red]Error parsing LLM response: {e}[/red]")
            return False, cost
        return output["is_match"], cost

    def _cascade_match_pairs(self, pair_items: list) -> "tuple[list[bool], float]":
        """Decide ``is_match`` for each candidate pair via the model cascade.

        ``pair_items`` is the list of ``(left, right)`` dict tuples (in
        ``blocked_pairs`` order). Returns per-pair match decisions and total
        cost. Proxy is a single-token logprob compare; oracle is the existing
        :meth:`compare_pair`. Default guarantee is ``precision``.
        """
        if not pair_items:
            return [], 0.0

        comparison_prompt = self.config["comparison_prompt"]
        oracle_model = self.config.get("comparison_model") or self.default_model

        def render_messages(pair: tuple) -> list[dict[str, str]]:
            left_item, right_item = pair
            rendered = strict_render(
                comparison_prompt, {"left": left_item, "right": right_item}
            )
            return [{"role": "user", "content": rendered}]

        def oracle_predict(pair: tuple) -> tuple[bool, float]:
            if self.runner.is_cancelled:
                raise asyncio.CancelledError("Operation was cancelled")
            left_item, right_item = pair
            is_match_label, cost = self.compare_pair(
                comparison_prompt,
                oracle_model,
                left_item,
                right_item,
                self.config.get("timeout") or 120,
                self.config.get("max_retries_per_timeout", 2),
            )
            return bool(is_match_label), cost

        result, cost = self._run_binary_cascade(
            items=pair_items,
            render_messages=render_messages,
            proxy_labels=[True, False],
            oracle_predict=oracle_predict,
            default_guarantee="precision",
            op_label="equijoin",
        )
        return [bool(lbl) for lbl in result.labels], cost

    def execute(
        self, left_data: list[dict], right_data: list[dict]
    ) -> tuple[list[dict], float]:
        """
        Executes the equijoin operation on the provided datasets.

        Args:
            left_data (list[dict]): The left dataset to join.
            right_data (list[dict]): The right dataset to join.

        Returns:
            tuple[list[dict], float]: A tuple containing the joined results and the total cost of the operation.

        Usage:
        ```python
        from docetl.operations import EquijoinOperation

        config = {
            "blocking_keys": {
                "left": ["id"],
                "right": ["user_id"]
            },
            "limits": {
                "left": 1,
                "right": 1
            },
            "comparison_prompt": "Compare {{left}} and {{right}} and determine if they match.",
            "blocking_threshold": 0.8,
            "blocking_conditions": ["left['id'] == right['user_id']"],
            "limit_comparisons": 1000
        }
        equijoin_op = EquijoinOperation(config)
        left_data = [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]
        right_data = [{"user_id": 1, "age": 30}, {"user_id": 2, "age": 25}]
        results, cost = equijoin_op.execute(left_data, right_data)
        print(f"Joined results: {results}")
        print(f"Total cost: {cost}")
        ```

        This method performs the following steps:
        1. Initial blocking based on specified conditions (if any)
        2. Embedding-based blocking (if threshold is provided)
        3. LLM-based comparison for blocked pairs
        4. Result aggregation and validation

        The method also calculates and logs statistics such as comparisons saved by blocking and join selectivity.
        """

        blocking_keys = self.config.get("blocking_keys", {})
        left_keys = blocking_keys.get(
            "left", list(left_data[0].keys()) if left_data else []
        )
        right_keys = blocking_keys.get(
            "right", list(right_data[0].keys()) if right_data else []
        )
        limits = self.config.get(
            "limits", {"left": float("inf"), "right": float("inf")}
        )
        left_limit = limits["left"]
        right_limit = limits["right"]
        blocking_threshold = self.config.get("blocking_threshold")
        blocking_conditions = self.config.get("blocking_conditions", [])
        limit_comparisons = self.config.get("limit_comparisons")
        total_cost = 0

        if len(left_data) == 0 or len(right_data) == 0:
            return [], 0

        if self.status:
            self.status.stop()

        # Track pre-computed embeddings from auto-optimization
        precomputed_left_embeddings = None
        precomputed_right_embeddings = None

        # Small joins: comparing every pair is cheap and reliable, whereas
        # auto-blocking estimates a similarity threshold from a tiny random
        # sample and can pick an unstable value that drops true matches. Skip
        # blocking and compare all pairs.
        if (
            not blocking_threshold
            and not blocking_conditions
            and not limit_comparisons
            and len(left_data) * len(right_data) <= 100
        ):
            blocking_conditions = ["True"]
            self.console.log(
                f"[yellow]Small join ({len(left_data) * len(right_data)} pairs); "
                "comparing all pairs without blocking.[/yellow]"
            )

        # Auto-compute blocking threshold if no blocking configuration is provided
        if not blocking_threshold and not blocking_conditions and not limit_comparisons:
            # Get target recall from operation config (default 0.95)
            target_recall = self.config.get("blocking_target_recall", 0.95)
            self.console.log(
                f"[yellow]No blocking configuration. Auto-computing threshold (target recall: {target_recall:.0%})...[/yellow]"
            )

            # Create comparison function for threshold optimization
            def compare_fn_for_optimization(left_item, right_item):
                return self.compare_pair(
                    self.config["comparison_prompt"],
                    self.config.get("comparison_model") or self.default_model,
                    left_item,
                    right_item,
                    timeout_seconds=self.config.get("timeout") or 120,
                    max_retries_per_timeout=self.config.get(
                        "max_retries_per_timeout", 2
                    ),
                )

            # Run threshold optimization
            optimizer = RuntimeBlockingOptimizer(
                runner=self.runner,
                config=self.config,
                default_model=self.default_model,
                max_threads=self.max_threads,
                console=self.console,
                target_recall=target_recall,
                sample_size=min(100, len(left_data) * len(right_data) // 4),
            )
            (
                blocking_threshold,
                precomputed_left_embeddings,
                precomputed_right_embeddings,
                optimization_cost,
            ) = optimizer.optimize_equijoin(
                left_data,
                right_data,
                compare_fn_for_optimization,
                left_keys=left_keys,
                right_keys=right_keys,
            )
            total_cost += optimization_cost
            self.console.log(
                f"[green]Using auto-computed blocking threshold: {blocking_threshold}[/green]"
            )

        # Initial blocking using multiprocessing
        num_processes = min(cpu_count(), len(left_data))

        self.console.log(
            f"Starting to run code-based blocking rules for {len(left_data)} left and {len(right_data)} right rows ({len(left_data) * len(right_data)} total pairs) with {num_processes} processes..."
        )

        with Pool(
            processes=num_processes,
            initializer=init_worker,
            initargs=(right_data, blocking_conditions),
        ) as pool:
            blocked_pairs_nested = pool.map(process_left_item, left_data)

        # Flatten the nested list of blocked pairs
        blocked_pairs = [pair for sublist in blocked_pairs_nested for pair in sublist]

        # Check if we have exceeded the pairwise comparison limit
        if limit_comparisons is not None and len(blocked_pairs) > limit_comparisons:
            # Sample pairs based on cardinality and length
            sampled_pairs = stratified_length_sample(
                blocked_pairs, limit_comparisons, sample_size=1000, console=self.console
            )

            # Calculate number of dropped pairs
            dropped_pairs = len(blocked_pairs) - limit_comparisons

            # Prompt the user for confirmation
            if self.status:
                self.status.stop()
            if not Confirm.ask(
                f"[yellow]Warning: {dropped_pairs} pairs will be dropped due to the comparison limit. "
                f"Proceeding with {limit_comparisons} randomly sampled pairs. "
                f"Do you want to continue?[/yellow]",
                console=self.console,
            ):
                raise ValueError("Operation cancelled by user due to pair limit.")

            if self.status:
                self.status.start()

            blocked_pairs = sampled_pairs

        self.console.log(
            f"Number of blocked pairs after initial blocking: {len(blocked_pairs)}"
        )

        if blocking_threshold is not None:
            # Use precomputed embeddings if available from auto-optimization
            if (
                precomputed_left_embeddings is not None
                and precomputed_right_embeddings is not None
            ):
                left_embeddings = precomputed_left_embeddings
                right_embeddings = precomputed_right_embeddings
            else:
                # Never fall back to the chat default_model here — embedding
                # endpoints reject chat models.
                embedding_model = self.config.get(
                    "embedding_model", "text-embedding-3-small"
                )
                model_input_context_length = model_cost.get(embedding_model, {}).get(
                    "max_input_tokens", 8192
                )
                batch_size = 2000

                def get_embeddings(
                    input_data: list[dict[str, Any]], keys: list[str], name: str
                ) -> tuple[list[list[float]], float]:
                    texts = [
                        " ".join(str(item[key]) for key in keys if key in item)[
                            : model_input_context_length * 4
                        ]
                        for item in input_data
                    ]
                    embeddings = []
                    embedding_cost = 0
                    num_batches = (len(texts) + batch_size - 1) // batch_size

                    for batch_idx, i in enumerate(range(0, len(texts), batch_size)):
                        batch = texts[i : i + batch_size]
                        if num_batches > 1:
                            self.console.log(
                                f"[dim]Creating {name} embeddings: batch {batch_idx + 1}/{num_batches} "
                                f"({min(i + batch_size, len(texts))}/{len(texts)} items)[/dim]"
                            )
                        response = self.runner.api.gen_embedding(
                            model=embedding_model,
                            input=batch,
                        )
                        embeddings.extend(
                            [data["embedding"] for data in response["data"]]
                        )
                        embedding_cost += completion_cost(response)
                    return embeddings, embedding_cost

                self.console.log(
                    f"[cyan]Creating embeddings for {len(left_data)} left + {len(right_data)} right items...[/cyan]"
                )
                left_embeddings, left_cost = get_embeddings(
                    left_data, left_keys, "left"
                )
                right_embeddings, right_cost = get_embeddings(
                    right_data, right_keys, "right"
                )
                total_cost += left_cost + right_cost

            # Compute all cosine similarities in one call
            from sklearn.metrics.pairwise import cosine_similarity

            similarities = cosine_similarity(left_embeddings, right_embeddings)

            # Additional blocking based on embeddings
            # Find indices where similarity is above threshold
            above_threshold = np.argwhere(similarities >= blocking_threshold)
            self.console.log(
                f"There are {above_threshold.shape[0]} pairs above the threshold."
            )
            block_pair_set = set(
                (get_hashable_key(left_item), get_hashable_key(right_item))
                for left_item, right_item in blocked_pairs
            )

            # If limit_comparisons is set, take only the top pairs
            if limit_comparisons is not None:
                # First, get all pairs above threshold
                above_threshold_pairs = [(int(i), int(j)) for i, j in above_threshold]

                # Sort these pairs by their similarity scores
                sorted_pairs = sorted(
                    above_threshold_pairs,
                    key=lambda pair: similarities[pair[0], pair[1]],
                    reverse=True,
                )

                # Take the top 'limit_comparisons' pairs
                top_pairs = sorted_pairs[:limit_comparisons]

                # Create new blocked_pairs based on top similarities and existing blocked pairs
                new_blocked_pairs = []
                remaining_limit = limit_comparisons - len(blocked_pairs)

                # First, include all existing blocked pairs
                final_blocked_pairs = blocked_pairs.copy()

                # Then, add new pairs from top similarities until we reach the limit
                for i, j in top_pairs:
                    if remaining_limit <= 0:
                        break
                    left_item, right_item = left_data[i], right_data[j]
                    left_key = get_hashable_key(left_item)
                    right_key = get_hashable_key(right_item)
                    if (left_key, right_key) not in block_pair_set:
                        new_blocked_pairs.append((left_item, right_item))
                        block_pair_set.add((left_key, right_key))
                        remaining_limit -= 1

                final_blocked_pairs.extend(new_blocked_pairs)
                blocked_pairs = final_blocked_pairs

                self.console.log(
                    f"Limited comparisons to top {limit_comparisons} pairs, including {len(blocked_pairs) - len(new_blocked_pairs)} from code-based blocking and {len(new_blocked_pairs)} based on cosine similarity. Lowest cosine similarity included: {similarities[top_pairs[-1]]:.4f}"
                )
            else:
                # Add new pairs to blocked_pairs
                for i, j in above_threshold:
                    left_item, right_item = left_data[i], right_data[j]
                    left_key = get_hashable_key(left_item)
                    right_key = get_hashable_key(right_item)
                    if (left_key, right_key) not in block_pair_set:
                        blocked_pairs.append((left_item, right_item))
                        block_pair_set.add((left_key, right_key))

        # If there are no blocking conditions or embedding threshold, use all pairs
        if not blocking_conditions and blocking_threshold is None:
            blocked_pairs = [
                (left_item, right_item)
                for left_item in left_data
                for right_item in right_data
            ]

        # If there's a limit on the number of comparisons, randomly sample pairs
        if limit_comparisons is not None and len(blocked_pairs) > limit_comparisons:
            self.console.log(
                f"Randomly sampling {limit_comparisons} pairs out of {len(blocked_pairs)} blocked pairs."
            )
            blocked_pairs = random.sample(blocked_pairs, limit_comparisons)

        self.console.log(
            f"Total pairs to compare after blocking and sampling: {len(blocked_pairs)}"
        )

        # Calculate and print statistics
        total_possible_comparisons = len(left_data) * len(right_data)
        comparisons_made = len(blocked_pairs)
        comparisons_saved = total_possible_comparisons - comparisons_made
        self.console.log(
            f"[green]Comparisons saved by blocking: {comparisons_saved} "
            f"({(comparisons_saved / total_possible_comparisons) * 100:.2f}%)[/green]"
        )

        left_match_counts = defaultdict(int)
        right_match_counts = defaultdict(int)
        results = []
        comparison_costs = 0

        if self.status:
            self.status.stop()

        if self.config.get("cascade"):
            # Run the cascade over the candidate pairs (already (left, right)
            # dict tuples): proxy on all, oracle on a calibrated subset
            # (precision guarantee by default). Emit joins for matched pairs,
            # then empty the work list so the per-pair loop below no-ops.
            labels, comparison_costs = self._cascade_match_pairs(blocked_pairs)
            for (left_item, right_item), is_match_label in zip(blocked_pairs, labels):
                if not is_match_label:
                    continue
                left_key_hash = get_hashable_key(left_item)
                right_key_hash = get_hashable_key(right_item)
                if (
                    left_match_counts[left_key_hash] >= left_limit
                    or right_match_counts[right_key_hash] >= right_limit
                ):
                    continue
                joined_item = {}
                for key, value in left_item.items():
                    joined_item[f"{key}_left" if key in right_item else key] = value
                for key, value in right_item.items():
                    joined_item[f"{key}_right" if key in left_item else key] = value
                if self.runner.api.validate_output(
                    self.config, joined_item, self.console
                ):
                    results.append(joined_item)
                    left_match_counts[left_key_hash] += 1
                    right_match_counts[right_key_hash] += 1
            blocked_pairs = []

        with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            future_to_pair = {
                executor.submit(
                    self.compare_pair,
                    self.config["comparison_prompt"],
                    self.config.get("comparison_model") or self.default_model,
                    left,
                    right,
                    self.config.get("timeout") or 120,
                    self.config.get("max_retries_per_timeout", 2),
                ): (left, right)
                for left, right in blocked_pairs
            }

            pbar = RichLoopBar(
                range(len(future_to_pair)),
                desc="Comparing pairs",
                console=self.console,
            )

            for i in pbar:
                future = list(future_to_pair.keys())[i]
                pair = future_to_pair[future]
                is_match, cost = future.result()
                comparison_costs += cost

                if is_match:
                    joined_item = {}
                    left_item, right_item = pair
                    left_key_hash = get_hashable_key(left_item)
                    right_key_hash = get_hashable_key(right_item)
                    if (
                        left_match_counts[left_key_hash] >= left_limit
                        or right_match_counts[right_key_hash] >= right_limit
                    ):
                        continue

                    for key, value in left_item.items():
                        joined_item[f"{key}_left" if key in right_item else key] = value
                    for key, value in right_item.items():
                        joined_item[f"{key}_right" if key in left_item else key] = value
                    if self.runner.api.validate_output(
                        self.config, joined_item, self.console
                    ):
                        results.append(joined_item)
                        left_match_counts[left_key_hash] += 1
                        right_match_counts[right_key_hash] += 1

                    # TODO: support retry in validation failure

        total_cost += comparison_costs

        if self.status:
            self.status.start()

        # Calculate and print the join selectivity
        join_selectivity = (
            len(results) / (len(left_data) * len(right_data))
            if len(left_data) * len(right_data) > 0
            else 0
        )
        self.console.log(f"Equijoin selectivity: {join_selectivity:.4f}")

        if self.status:
            self.status.start()

        return results, total_cost


def estimate_length(items: list[dict], sample_size: int = 1000) -> float:
    """
    Estimates average document length in the relation.
    Returns a normalized score (0-1) representing relative document size.

    Args:
        items: List of dictionary items to analyze
        sample_size: Number of items to sample for estimation

    Returns:
        float: Normalized score based on average document length
    """
    if not items:
        return 0.0

    sample_size = min(len(items), sample_size)
    sample = random.sample(items, sample_size)

    def get_doc_length(doc: dict) -> int:
        """Calculate total length of all string values in document"""
        total_len = 0
        for value in doc.values():
            if isinstance(value, str):
                total_len += len(value)
            elif isinstance(value, (list, dict)):
                # For nested structures, use their string representation
                total_len += len(str(value))
        return total_len

    lengths = [get_doc_length(item) for item in sample]
    if not lengths:
        return 0.0

    avg_length = sum(lengths) / len(lengths)
    return avg_length


def stratified_length_sample(
    blocked_pairs: list[tuple[dict, dict]],
    limit_comparisons: int,
    sample_size: int = 1000,
    console: Console = None,
) -> list[tuple[dict, dict]]:
    """
    Samples pairs stratified by the smaller cardinality relation,
    prioritizing longer matches within each stratum.
    """
    # Extract left and right items
    left_items = [left for left, _ in blocked_pairs]
    right_items = [right for _, right in blocked_pairs]

    # Estimate length for both relations
    left_length = estimate_length(left_items, sample_size)
    right_length = estimate_length(right_items, sample_size)

    # Group by the relation with estimated lower length
    use_left_as_key = left_length > right_length
    if console:
        longer_length = max(left_length, right_length)
        longer_side = "left" if left_length > right_length else "right"
        console.log(
            f"Longer length is {longer_length:.2f} ({longer_side} side). Using {longer_side} to sample matches."
        )
    groups = defaultdict(list)

    for left, right in blocked_pairs:
        key = get_hashable_key(left if use_left_as_key else right)
        value = (left, right)
        groups[key].append(value)

    # Sort each group by length of the other relation's item
    for key in groups:
        groups[key].sort(
            key=lambda x: len(x[1 if use_left_as_key else 0]),
            reverse=True,  # Prioritize longer matches
        )

    # Calculate samples per group
    n_groups = len(groups)
    base_samples_per_group = limit_comparisons // n_groups
    extra_samples = limit_comparisons % n_groups

    # Sample from each group
    sampled_pairs = []
    for i, (key, pairs) in enumerate(groups.items()):
        # Add one extra sample to early groups if we have remainder
        group_sample_size = min(
            len(pairs), base_samples_per_group + (1 if i < extra_samples else 0)
        )
        sampled_pairs.extend(pairs[:group_sample_size])

    return sampled_pairs
