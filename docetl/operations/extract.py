"""
The `ExtractOperation` class is a subclass of `BaseOperation` that performs extraction operations on document text fields.
This operation helps to identify and extract specific sections of text from documents based on provided criteria.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from jinja2 import Template
from pydantic import Field, field_validator

from docetl.operations.base import BaseOperation, Cardinality
from docetl.operations.utils import RichLoopBar, lookup_field, strict_render
from docetl.utils import ensure_non_jinja_prompt_confirmed, has_jinja_syntax


class ExtractOperation(BaseOperation):
    class schema(BaseOperation.schema):
        type: str = "extract"
        prompt: str
        document_keys: list[str] = Field(..., min_items=1)
        model: str | None = None
        format_extraction: bool = True
        extraction_key_suffix: str | None = None
        extraction_method: Literal["line_number", "regex"] = "line_number"
        timeout: int | None = None
        skip_on_error: bool = False
        litellm_completion_kwargs: dict[str, Any] = Field(default_factory=dict)
        limit: int | None = Field(None, gt=0)

        @field_validator("prompt")
        def validate_prompt(cls, v):
            # Check if it has Jinja syntax
            if not has_jinja_syntax(v):
                # This will be handled during initialization with user confirmation
                return v
            try:
                Template(v)
            except Exception as e:
                raise ValueError(
                    f"Invalid Jinja2 template in 'prompt': {str(e)}"
                ) from e
            return v

    @classmethod
    def transform_schema(cls, schema, config):
        result = super().transform_schema(schema, config)
        suffix = config.get("extraction_key_suffix") or (
            f"_extracted_{config.get('name', '')}"
        )
        value_type = (
            "string" if config.get("format_extraction", True) else "list[string]"
        )
        for doc_key in config.get("document_keys") or []:
            result[f"{doc_key}{suffix}"] = value_type
        return result

    # ── plan traits ────────────────────────────────────────────────

    @classmethod
    def cardinality(cls, config):
        # execute() reads skip_on_error with a *True* default (unlike the
        # schema's declared False — a pre-existing discrepancy), and under
        # it rows whose document_keys are missing/non-string are dropped
        # entirely. The trait must mirror what execute() does: only an
        # explicit skip_on_error=False yields at-most-one-output-per-row.
        if config.get("skip_on_error", True) or config.get("limit"):
            return Cardinality.MANY_TO_MANY
        return Cardinality.ONE_TO_ONE

    @classmethod
    def fields_read(cls, config):
        from docetl.utils import extract_input_field_reads

        if config.get("retriever"):
            return None
        reads = extract_input_field_reads(config.get("prompt"))
        if reads is None:
            return None  # non-Jinja prompts get the document appended
        return reads | frozenset(config.get("document_keys") or [])

    @classmethod
    def fields_written(cls, config):
        suffix = config.get("extraction_key_suffix") or (
            f"_extracted_{config.get('name', '')}"
        )
        return frozenset(
            f"{doc_key}{suffix}" for doc_key in config.get("document_keys") or []
        )

    @classmethod
    def is_llm(cls, config):
        return True

    @classmethod
    def is_row_local(cls, config):
        return True

    @classmethod
    def preserves_order(cls, config):
        return True

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # Set the extraction key suffix if not provided
        if not self.config.get("extraction_key_suffix"):
            self.extraction_key_suffix = f"_extracted_{self.config['name']}"
        else:
            self.extraction_key_suffix = self.config["extraction_key_suffix"]
        ensure_non_jinja_prompt_confirmed(
            self.config,
            "prompt",
            "_append_document_to_prompt",
            console=self.console,
            status=self.status,
        )

    def _wrap_text(
        self, text: str, line_width: int = 80
    ) -> tuple[list[str], set[int]]:
        """
        Wraps text into lines of at most the specified width.

        Args:
            text (str): The original text to wrap.
            line_width (int): The maximum width for each line. Defaults to 80.

        Returns:
            tuple[list[str], set[int]]: The lines, and the 0-based indices of
            the lines that continue a word cut at the end of the previous line.
        """
        words = text.split()
        lines: list[str] = []
        word_continuations: set[int] = set()
        current_line: list[str] = []
        current_length = 0

        for word in words:
            # Check if adding this word exceeds the line width
            if current_length + len(word) + (1 if current_line else 0) > line_width:
                # If current line is not empty, add it to lines
                if current_line:
                    lines.append(" ".join(current_line))
                    current_line = []
                    current_length = 0

                # If the word itself is longer than line_width, we need to split it
                if len(word) > line_width:
                    # Split the word into chunks of line_width or less
                    for i in range(0, len(word), line_width):
                        chunk = word[i : i + line_width]
                        if i > 0:
                            word_continuations.add(len(lines))
                        lines.append(chunk)
                else:
                    current_line.append(word)
                    current_length = len(word)
            else:
                # Add word to current line
                if current_line:
                    current_length += 1 + len(word)  # +1 for the space
                else:
                    current_length = len(word)
                current_line.append(word)

        # Add any remaining words in the current line
        if current_line:
            lines.append(" ".join(current_line))

        return lines, word_continuations

    def _reformat_text_with_line_numbers(self, text: str, line_width: int = 80) -> str:
        """
        Reformats text into lines of specified width and adds line numbers as prefixes.

        Args:
            text (str): The original text to reformat.
            line_width (int): The maximum width for each line. Defaults to 80.

        Returns:
            str: The reformatted text with line numbers.
        """
        if not text:
            return ""

        lines, _ = self._wrap_text(text, line_width)

        # Add line numbers
        numbered_lines = [f"{i+1:4d}: {line}" for i, line in enumerate(lines)]
        return "\n".join(numbered_lines)

    def _execute_line_number_strategy(
        self, item: dict, doc_key: str
    ) -> tuple[list[str], float, str]:
        """
        Executes the line number extraction strategy for a single document key.

        Args:
            item (dict): The input document.
            doc_key (str): The key of the document text to process.

        Returns:
            tuple[list[dict[str, Any]], float]: A tuple containing the extraction results and the cost.
        """
        # Get the text content from the document
        try:
            text_content = lookup_field(item, doc_key)
            if not isinstance(text_content, str):
                raise TypeError("not a string")
        except Exception:
            if self.config.get("skip_on_error", True):
                self.console.log(
                    f"[yellow]Warning: Key '{doc_key}' not found or not a string in document. Skipping.[/yellow]"
                )
                return [], 0.0
            else:
                raise ValueError(
                    f"Key '{doc_key}' not found or not a string in document"
                )

        # Reformat the text with line numbers
        formatted_text = self._reformat_text_with_line_numbers(text_content)
        _, word_continuations = self._wrap_text(text_content)

        # Render the prompt
        # Retrieval context
        retrieval_context = self._maybe_build_retrieval_context({"input": item})
        extraction_instructions = strict_render(
            self.config["prompt"],
            {"input": item, "retrieval_context": retrieval_context},
        )
        augmented_prompt_template = """
You are extracting specific content from text documents. Extract information according to these instructions: {{ extraction_instructions }}

Extra context (may be helpful):
{{ retrieval_context }}

The text is formatted with line numbers as follows:
{{ formatted_text }}

INSTRUCTIONS:
1. Analyze the text carefully and identify the exact line ranges that contain the requested information
2. Return ONLY line ranges as a JSON list of objects with 'start_line' and 'end_line' properties
3. Each range should be as precise as possible, including only relevant text
4. If multiple separate sections match the criteria, return multiple range objects
5. If no matching content is found, return an empty list

EXPECTED OUTPUT FORMAT:
{
  "line_ranges": [
    {"start_line": 12, "end_line": 15},
    {"start_line": 28, "end_line": 32}
  ]
}

Do not include explanatory text in your response, only the JSON object.
"""

        rendered_prompt = strict_render(
            augmented_prompt_template,
            {
                "extraction_instructions": extraction_instructions,
                "formatted_text": formatted_text,
                "retrieval_context": retrieval_context,
            },
        )

        # Prepare messages for LLM
        messages = [{"role": "user", "content": rendered_prompt}]

        # Define the output schema for line number strategy
        line_number_schema = {
            "line_ranges": "list[{'start_line': int, 'end_line': int}]",
        }

        # Call the LLM
        llm_result = self.runner.api.call_llm(
            model=self.config.get("model", self.default_model),
            op_type="extract",
            messages=messages,
            output_schema=line_number_schema,
            timeout_seconds=self.config.get("timeout", 120),
            max_retries_per_timeout=self.config.get("max_retries_per_timeout", 2),
            bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
            litellm_completion_kwargs=self.config.get("litellm_completion_kwargs", {}),
            op_config=self.config,
        )

        # Parse the response
        try:
            parsed_output = self.runner.api.parse_llm_response(
                llm_result.response,
                schema=line_number_schema,
                manually_fix_errors=self.manually_fix_errors,
            )[0]

            # Extract the text based on line numbers
            extracted_texts = []
            lines = formatted_text.split("\n")

            if isinstance(parsed_output, str):
                self.console.log(
                    f"[bold red]Error parsing LLM response: {llm_result.response}. Skipping.[/bold red]"
                )
                return [], llm_result.total_cost, retrieval_context

            for line_range in parsed_output.get("line_ranges", []):
                start_line = line_range.get("start_line", 0)
                end_line = line_range.get("end_line", 0)

                # Validate line numbers
                if start_line < 1 or end_line < start_line or end_line > len(lines):
                    if self.config.get("skip_on_error", True):
                        self.console.log(
                            f"[yellow]Warning: Invalid line numbers {start_line}-{end_line} for document with {len(lines)} lines. Skipping this extraction.[/yellow]"
                        )
                        continue
                    else:
                        start_line = max(1, min(start_line, len(lines)))
                        end_line = max(start_line, min(end_line, len(lines)))

                # Extract the actual text from the specified lines without line numbers
                extracted_content: list[str] = []
                for i in range(start_line - 1, end_line):
                    # Lines were wrapped between words: put the space back,
                    # unless the line continues a long word cut in two.
                    if extracted_content and i not in word_continuations:
                        extracted_content.append(" ")
                    line = lines[i]
                    # Remove the line number prefix (e.g., "123: ")
                    if ": " in line:
                        line = line.split(": ", 1)[1]
                    extracted_content.append(line)

                extracted_texts.append("".join(extracted_content))

            return extracted_texts, llm_result.total_cost, retrieval_context

        except Exception as e:
            if self.config.get("skip_on_error", True):
                self.console.log(
                    f"[bold red]Error parsing LLM response: {str(e)}. Skipping.[/bold red]"
                )
                return [], llm_result.total_cost, retrieval_context
            else:
                raise RuntimeError(f"Error parsing LLM response: {str(e)}") from e

    def _execute_regex_strategy(
        self, item: dict, doc_key: str
    ) -> tuple[list[str], float, str]:
        """
        Executes the regex extraction strategy for a single document key.

        Args:
            item (dict): The input document.
            doc_key (str): The key of the document text to process.

        Returns:
            tuple[list[str], float, str]: A tuple containing the extraction results, cost, and retrieval context.
        """
        import re

        # Get the text content from the document
        try:
            text_content = lookup_field(item, doc_key)
            if not isinstance(text_content, str):
                raise TypeError("not a string")
        except Exception:
            if self.config.get("skip_on_error", True):
                self.console.log(
                    f"[yellow]Warning: Key '{doc_key}' not found or not a string in document. Skipping.[/yellow]"
                )
                return [], 0.0, ""
            else:
                raise ValueError(
                    f"Key '{doc_key}' not found or not a string in document"
                )

        # Prepare the context for prompt rendering
        retrieval_context = self._maybe_build_retrieval_context({"input": item})
        context = {
            "input": item,
            "text_content": text_content,
            "retrieval_context": retrieval_context,
        }

        # Render the prompt
        extraction_instructions = strict_render(self.config["prompt"], context)
        augmented_prompt_template = """
You are creating regex patterns to extract specific content from text. Extract information according to these instructions: {{ extraction_instructions }}

Extra context (may be helpful):
{{ retrieval_context }}

The text to analyze is:
{{ text_content }}

INSTRUCTIONS:
1. Create precise regex patterns that will extract ONLY the requested information
2. Return a JSON object with a list of regex patterns
3. Each pattern should:
   - Use proper regex syntax compatible with Python's re module
   - Include capture groups to isolate the exact text needed
   - Handle potential variations in formatting
   - Account for multi-line content where appropriate using (?s) or other flags
4. Test your patterns mentally against the sample text to verify they work

EXPECTED OUTPUT FORMAT:
{
  "patterns": [
    "pattern1",
    "pattern2"
  ]
}

EXAMPLE REGEX PATTERNS:
- Simple extraction: "Name: ([\\w\\s]+)"
- With flags for multiline: "(?s)Abstract:\\s*(.+?)\\n\\n"
- For structured data: "<title>(.*?)</title>"

Return only the JSON object with your patterns, no explanatory text.
"""

        rendered_prompt = strict_render(
            augmented_prompt_template,
            {
                "extraction_instructions": extraction_instructions,
                "text_content": text_content,
                "retrieval_context": retrieval_context,
            },
        )
        # Prepare messages for LLM
        messages = [{"role": "user", "content": rendered_prompt}]

        # Define the output schema for regex strategy
        regex_schema = {"patterns": "list[string]"}

        # Call the LLM
        llm_result = self.runner.api.call_llm(
            model=self.config.get("model", self.default_model),
            op_type="extract",
            messages=messages,
            output_schema=regex_schema,
            timeout_seconds=self.config.get("timeout", 120),
            max_retries_per_timeout=self.config.get("max_retries_per_timeout", 2),
            bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
            litellm_completion_kwargs=self.config.get("litellm_completion_kwargs", {}),
            op_config=self.config,
        )

        # Parse the response
        try:
            parsed_output = self.runner.api.parse_llm_response(
                llm_result.response,
                schema=regex_schema,
                manually_fix_errors=self.manually_fix_errors,
            )[0]

            patterns = parsed_output.get("patterns", [])
            extracted_texts = []

            for pattern in patterns:
                try:
                    matches = re.findall(pattern, text_content, re.DOTALL)
                    # A pattern with several groups yields a tuple per match
                    for match in matches:
                        if isinstance(match, tuple):
                            extracted_texts.extend(match)
                        else:
                            extracted_texts.append(match)
                except re.error as e:
                    if self.config.get("skip_on_error", True):
                        self.console.log(
                            f"[yellow]Warning: Invalid regex pattern '{pattern}': {str(e)}. Skipping.[/yellow]"
                        )
                    else:
                        raise ValueError(f"Invalid regex pattern '{pattern}': {str(e)}")

            return extracted_texts, llm_result.total_cost, retrieval_context

        except Exception as e:
            if self.config.get("skip_on_error", True):
                self.console.log(
                    f"[bold red]Error parsing LLM response: {str(e)}. Skipping.[/bold red]"
                )
                return [], llm_result.total_cost, retrieval_context
            else:
                raise RuntimeError(f"Error parsing LLM response: {str(e)}") from e

    def execute(self, input_data: list[dict]) -> tuple[list[dict], float]:
        """
        Execute the extraction operation on the input data.

        Args:
            input_data (list[dict]): List of input data items.

        Returns:
            tuple[list[dict], float]: A tuple containing the processed data and the total cost of the operation.
        """
        limit_value = self.config.get("limit")
        if limit_value is not None:
            input_data = input_data[:limit_value]

        if not input_data:
            return [], 0.0

        results = []
        total_cost = 0.0
        extraction_method = self.config.get("extraction_method", "line_number")

        # Process each document
        with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            futures = []

            for item in input_data:
                output_item = item.copy()

                # Process each document key in the item
                for doc_key in self.config["document_keys"]:
                    try:
                        val = lookup_field(item, doc_key)
                        if not isinstance(val, str):
                            raise TypeError("not a string")
                    except Exception:
                        if self.config.get("skip_on_error", True):
                            self.console.log(
                                f"[yellow]Warning: Key '{doc_key}' not found or not a string in document. Skipping.[/yellow]"
                            )
                            continue
                        else:
                            raise ValueError(
                                f"Key '{doc_key}' not found or not a string in document"
                            )

                    # Submit the appropriate extraction strategy based on config
                    if extraction_method == "line_number":
                        future = executor.submit(
                            self._execute_line_number_strategy, item, doc_key
                        )
                    elif extraction_method == "regex":
                        future = executor.submit(
                            self._execute_regex_strategy, item, doc_key
                        )
                    else:
                        raise ValueError(
                            f"Unsupported extraction method: {extraction_method}"
                        )

                    futures.append((doc_key, future, output_item))

            # Process results as they complete
            pbar = RichLoopBar(
                range(len(futures)),
                desc=f"Processing {self.config['name']} (extract) on all documents",
                console=self.console,
            )

            for i in pbar:
                doc_key, future, output_item = futures[i]

                try:
                    extracted_texts_duped, cost, retrieval_context = future.result()

                    # Remove duplicates and empty strings
                    extracted_texts_duped = [
                        text for text in extracted_texts_duped if text
                    ]
                    extracted_texts = []
                    for text in extracted_texts_duped:
                        if text not in extracted_texts:
                            extracted_texts.append(text)

                    total_cost += cost

                    # Generate the output key name
                    output_key = f"{doc_key}{self.extraction_key_suffix}"

                    # Format the extraction based on the config
                    if self.config.get("format_extraction", True):
                        output_item[output_key] = "\n\n".join(extracted_texts)
                    else:
                        output_item[output_key] = extracted_texts

                    # Save retrieved context if enabled
                    if self.config.get("save_retriever_output", False):
                        output_item[f"_{self.config['name']}_retrieved_context"] = (
                            retrieval_context if retrieval_context else ""
                        )

                except Exception as e:
                    if self.config.get("skip_on_error", True):
                        self.console.log(
                            f"[bold red]Error in extraction for document key '{doc_key}': {str(e)}. Skipping.[/bold red]"
                        )
                        # Set empty result
                        output_key = f"{doc_key}{self.extraction_key_suffix}"
                        output_item[output_key] = (
                            "" if self.config.get("format_extraction", True) else []
                        )
                    else:
                        raise RuntimeError(
                            f"Error in extraction for document key '{doc_key}': {str(e)}"
                        ) from e

                # Add to results if this is the last doc_key for this item
                if i == len(futures) - 1 or futures[i + 1][2] is not output_item:
                    results.append(output_item)

        return results, total_cost
