from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from jinja2 import Template
from rich.prompt import Confirm
from sklearn.metrics.pairwise import cosine_similarity

from docetl.operations.base import BaseOperation
from docetl.operations.utils import RichLoopBar, lookup_field, strict_render
from docetl.utils import ensure_non_jinja_prompt_confirmed

from .clustering_utils import get_embeddings_for_clustering


class LinkResolveOperation(BaseOperation):
    class schema(BaseOperation.schema):
        type: str = "link_resolve"
        comparison_prompt: str
        id_key: str = "title"
        link_key: str = "related_to"
        blocking_threshold: float | None = None
        blocking_conditions: list[str] | None = None
        embedding_model: str | None = None
        comparison_model: str | None = None
        compare_batch_size: int | None = None
        validate: list[str] | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        ensure_non_jinja_prompt_confirmed(
            self.config,
            "comparison_prompt",
            "_append_document_to_comparison_prompt",
            console=self.console,
            status=self.status,
        )

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        """
        Executes the resolve links operation on the provided dataset.

        Args:
            input_data (list[dict]): The dataset to resolve.

        Returns:
            tuple[list[dict], float]: A tuple containing the resolved results and the total cost of the operation.

        """
        if len(input_data) == 0:
            return [], 0

        self.prompt_template = Template(self.config["comparison_prompt"])

        id_key = self.config.get("id_key", "title")
        link_key = self.config.get("link_key", "related_to")
        blocking_threshold = self.config.get("blocking_threshold")

        # Note: We don't want to use text-embedding-3-small as it has bad performance on short texts...
        embedding_model = self.config.get("embedding_model", "text-embedding-ada-002")

        item_by_id = {lookup_field(item, id_key): item for item in input_data}

        id_values = set([lookup_field(item, id_key) for item in input_data])

        link_values = set()
        for item in input_data:
            link_values.update(lookup_field(item, link_key))

        to_resolve = list(link_values - id_values)
        id_values = list(id_values)

        if not to_resolve:
            # Every link already points at a canonical id — nothing to do
            # (and the embedding/similarity path below requires non-empty
            # inputs).
            return input_data, 0

        if blocking_threshold is None:
            # Prompt the user for confirmation
            if not Confirm.ask(
                "[yellow]Warning: No blocking threshold specified. "
                "This may result in a large number of comparisons. "
                "We recommend specifying `blocking_threshold`. "
                "Do you want to continue without blocking?[/yellow]",
            ):
                raise ValueError("Operation cancelled by user.")

        total_cost = 0.0
        if blocking_threshold is None:
            acceptable = np.ones((len(to_resolve), len(id_values)), dtype=bool)
        else:
            id_embeddings, id_embedding_cost = get_embeddings_for_clustering(
                [{"key": value} for value in id_values],
                {"embedding_model": embedding_model, "embedding_keys": ["key"]},
                self.runner.api,
            )
            link_embeddings, link_embedding_cost = get_embeddings_for_clustering(
                [{"key": value} for value in to_resolve],
                {"embedding_model": embedding_model, "embedding_keys": ["key"]},
                self.runner.api,
            )
            total_cost += id_embedding_cost + link_embedding_cost

            similarity_matrix = cosine_similarity(link_embeddings, id_embeddings)
            acceptable = similarity_matrix >= blocking_threshold

        total_possible_comparisons = acceptable.shape[0] * acceptable.shape[1]
        comparisons_saved = total_possible_comparisons - acceptable.sum().sum()

        self.console.log(
            f"[green]Comparisons saved by blocking: {comparisons_saved} "
            f"({(comparisons_saved / total_possible_comparisons) * 100:.2f}%)[/green]"
        )

        self.replacements = {}

        batch_size = self.config.get("compare_batch_size", 100)
        with ThreadPoolExecutor(max_workers=batch_size) as executor:

            futures = []
            for link_idx in range(acceptable.shape[0]):
                for id_idx in range(acceptable.shape[1]):
                    if not acceptable[link_idx, id_idx]:
                        continue

                    id_value = id_values[id_idx]
                    link_value = to_resolve[link_idx]
                    item = item_by_id[id_value]

                    futures.append(
                        executor.submit(
                            self.compare,
                            link_idx=link_idx,
                            id_idx=id_idx,
                            link_value=link_value,
                            id_value=id_value,
                            item=item,
                        )
                    )

            pbar = RichLoopBar(
                range(len(futures)),
                desc=f"Processing {self.config['name']} (map) on all documents",
                console=self.console,
            )
            for i in pbar:
                total_cost += futures[i].result()
                pbar.update(i)

        self.console.log(
            f"[green]Number of replacements found: {len(self.replacements)} "
            f"({(len(self.replacements) / total_possible_comparisons) * 100:.2f}% of all comparisons)[/green]"
        )

        for item in input_data:
            item[link_key] = [
                self.replacements.get(value, value)
                for value in lookup_field(item, link_key)
            ]

        return input_data, total_cost

    def compare(self, link_idx, id_idx, link_value, id_value, item):
        prompt = strict_render(
            self.prompt_template,
            {"link_value": link_value, "id_value": id_value, "item": item},
        )

        schema = {"is_same": "bool"}

        def validation_fn(response: dict[str, Any]):
            output = self.runner.api.parse_llm_response(
                response,
                schema=schema,
                manually_fix_errors=self.manually_fix_errors,
            )[0]
            if self.runner.api.validate_output(self.config, output, self.console):
                return output, True
            return output, False

        response = self.runner.api.call_llm(
            model=self.config.get("comparison_model", self.default_model),
            op_type="link_resolve",
            messages=[{"role": "user", "content": prompt}],
            output_schema=schema,
            timeout_seconds=self.config.get("timeout", 120),
            bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
            max_retries_per_timeout=self.config.get("max_retries_per_timeout", 2),
            validation_config=(
                {
                    "num_retries": self.num_retries_on_validate_failure,
                    "val_rule": self.config.get("validate", []),
                    "validation_fn": validation_fn,
                }
                if self.config.get("validate", None)
                else None
            ),
            verbose=self.config.get("verbose", False),
            litellm_completion_kwargs=self.config.get("litellm_completion_kwargs", {}),
            op_config=self.config,
        )

        if response.validated:
            output = self.runner.api.parse_llm_response(
                response.response,
                schema=schema,
                manually_fix_errors=self.manually_fix_errors,
            )[0]
            if output["is_same"]:
                self.replacements[link_value] = id_value

        return response.total_cost
