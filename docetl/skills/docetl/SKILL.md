---
name: docetl
description: Build and run LLM- and decision-model-powered data processing pipelines with DocETL. Use when users say "docetl", want to analyze unstructured data, process documents, extract information, classify/route/score rows with decision models (like TypeSafe Jev), or run ETL tasks on text. Helps with data collection, pipeline creation, execution, and optimization.
---

# DocETL Pipeline Development

DocETL is a system for creating LLM- and decision-model-powered data processing pipelines. This skill helps you build end-to-end pipelines: from data preparation to execution and optimization.

## Workflow Overview: Iterative Data Analysis

Work like a data analyst: **write → run → inspect → iterate**. Never write all scripts at once and run them all at once. Each phase should be completed and validated before moving to the next.

### Phase 1: Data Collection
1. Write data collection script
2. **Run it immediately** (with user permission)
3. **Inspect the dataset** - show the user:
   - Total document count
   - Keys/fields in each document
   - Sample documents (first 3-5)
   - Length distribution (avg chars, min/max)
   - Any other relevant statistics
4. Iterate if needed (e.g., collect more data, fix parsing issues)

### Phase 2: Pipeline Development
1. Read sample documents to understand format
2. Write pipeline YAML with `sample: 10-20` on the first operation (or use `frame.show(max=10)` in Python) for testing
3. Optionally inspect the query plan and automatic rewrites (`frame.explain(optimized=True)` in Python)
4. **Run the test pipeline**
5. **Inspect intermediate results** - show the user:
   - Extraction / classification quality on samples
   - Domain/category distributions (and confidence/probability distributions for decision models)
   - Any validation failures
6. Iterate on prompts/instructions/schema based on results
7. Remove `sample` parameter and run full pipeline
8. **Show final results** - distributions, trends, key insights

### Phase 3: Visualization & Presentation
1. Write visualization script based on actual output structure
2. **Run and show the report** to the user
3. Iterate on charts/tables if needed

**Visualization Aesthetics:**
- **Clean and minimalist** - no clutter, generous whitespace
- **Warm and elegant color theme** - 1-2 accent colors max
- **Subtle borders** - not too rounded (border-radius: 8-10px max)
- **Sans-serif fonts** - system fonts like -apple-system, Segoe UI, Roboto
- **"Created by DocETL"** - add subtitle after the main title
- **Mix of charts and tables** - charts for distributions, tables for detailed summaries
- **Light background** - off-white (#f5f5f5) with white cards for content

**Report Structure:**
1. Title + "Created by DocETL" subtitle
2. Key stats cards (document count, categories, etc.)
3. Distribution charts (bar charts, pie charts)
4. Summary table with detailed analysis
5. Minimal footer

**Interactive Tables:**
- **All truncated content must be expandable** - never use static "..." truncation
- Long text: Show first ~250 chars with "(show more)" toggle
- Long lists: Show first 4-6 items with "(+N more)" toggle
- Use JavaScript to toggle visibility, not page reloads

**Source Document Links:**
- **Link aggregated results to source documents** - users should be able to drill down
- Clickable links that open a modal/popup with source content
- Modal should show: extracted fields + original source text
- Original text can be collapsed by default with "Show original" toggle
- Embed source data as JSON in the page for JavaScript access

**Key principle:** The user should see results at every step. Don't proceed to the next phase until the current phase produces good results.

## Step 1: Data Preparation

DocETL datasets can be **JSON arrays**, **CSV files**, **Parquet files**, or **directories of documents** (`docetl.read_dir("folder/")`, which recursively reads PDF, Word `.docx`, PowerPoint `.pptx`, Excel `.xlsx`, and UTF-8 text files into rows with `text`, `filename`, and `path`).

### JSON Format
```json
[
  {"id": 1, "text": "First document content...", "metadata": "value"},
  {"id": 2, "text": "Second document content...", "metadata": "value"}
]
```

### CSV Format
```csv
id,text,metadata
1,"First document content...","value"
2,"Second document content...","value"
```

### Data Collection Scripts

If the user needs to collect data, write a Python script:

```python
import json

# Collect/transform data
documents = []
for source in sources:
    documents.append({
        "id": source.id,
        "text": source.content,  # DO NOT truncate text
        # Add relevant fields
    })

# Save as DocETL dataset
with open("dataset.json", "w", encoding="utf-8") as f:
    json.dump(documents, f, indent=2)
```

**Important:** Never truncate document text in collection scripts. DocETL operations like `split` and `gather` handle long documents properly. Truncation loses information.

### After Running Data Collection

**Always run the collection script and inspect results before proceeding.** Show the user:

```python
import json

with open("dataset.json", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total documents: {len(data)}")
print(f"Keys: {list(data[0].keys())}")
print(f"Avg length: {sum(len(str(d)) for d in data) // len(data)} chars")

# Show sample
print("\nSample document:")
print(json.dumps(data[0], indent=2)[:500])
```

Only proceed to pipeline development once the data looks correct.

## Step 2: Read and Understand the Data

**CRITICAL**: Before writing any prompts or decision criteria, READ the actual input data to understand:
- The structure and format of documents
- The vocabulary and terminology used
- What information is present vs. absent
- Edge cases and variations

```python
import json

with open("dataset.json", encoding="utf-8") as f:
    data = json.load(f)
# Examine several examples
for doc in data[:5]:
    print(doc)
```

This understanding is essential for writing specific, effective prompts and decision rubrics.

## Step 3: Pipeline Structure

DocETL supports two equivalent approaches. Use whichever the user prefers:

### Option A: YAML (low-code)

Create a YAML file with this structure:

```yaml
default_model: gpt-6-luna

system_prompt:
  dataset_description: <describe the data based on what you observed>
  persona: <role for the LLM to adopt>

datasets:
  input_data:
    type: file
    path: "dataset.json"  # or dataset.csv / dataset.parquet

operations:
  - name: <operation_name>
    type: <operation_type>
    prompt: |
      <Detailed, specific prompt based on the actual data>
    output:
      schema:
        <field_name>: <type>

pipeline:
  steps:
    - name: process
      input: input_data
      operations:
        - <operation_name>
  output:
    type: file
    path: "output.json"
    intermediate_dir: "intermediates"  # ALWAYS set this for debugging
```

### Option B: Python Frame API

The same pipeline as chainable Python calls:

```python
import docetl

docetl.default_model = "gpt-6-luna"
docetl.intermediate_dir = "intermediates"

frame = (
    docetl.read_json("dataset.json")          # or read_csv(), read_parquet(), read_dir(), from_list()
    .map(
        prompt="...",
        output={"schema": {"field": "type"}},
    )
    .reduce(
        reduce_key="category",
        prompt="...",
        fold_prompt="...",
        fold_batch_size=100,
        output={"schema": {"summary": "string"}},
    )
)

results = frame.collect()                     # returns list[dict]; .to_pandas() for a DataFrame

# Cost and token tracking
print(f"Cost: ${frame.total_cost:.4f}")
print(f"Tokens: {frame.token_usage}")
```

**Key Frame API methods:**
- Readers: `docetl.read_json()`, `docetl.read_csv()`, `docetl.read_parquet()`, `docetl.read_dir()`, `docetl.from_list()`, `docetl.Frame.from_yaml()`
- Operations: `.decide()`, `.map()`, `.parallel_map()`, `.filter()`, `.reduce()`, `.resolve()`, `.equijoin()`, `.extract()`, `.split()`, `.gather()`, `.unnest()`, `.cluster()`, `.sample()`, `.code_map()`, `.code_filter()`, `.code_reduce()`
- Terminal actions: `.show(max=5)` (run on sample, print DataFrame), `.collect()` (list of dicts), `.to_pandas()` (DataFrame with `df.attrs["_total_cost"]` and `df.attrs["_token_usage"]`), `.write_json()`, `.write_csv()`, `.write_parquet()`
- Inspection (no execution): `.schema()` (output schema), `.plan()` (typed logical plan DAG), `.explain(schemas=True, optimized=False)` (render logical plan tree; set `optimized=True` to see applied plan rewrites), `.count()` (input doc count on bare datasets), `.to_yaml()`, `.to_python()`
- Config globals: `docetl.default_model`, `docetl.max_threads`, `docetl.bypass_cache`, `docetl.rate_limits`, `docetl.intermediate_dir`, `docetl.agent_model`, `docetl.fallback_models`, `docetl.fallback_embedding_models`, `docetl.system_prompt`, `docetl.plan_rewrites`

All operation parameters are the same between YAML and Python — pass them as keyword arguments (e.g., `validate=["len(output['items']) >= 1"]`, `fold_prompt="..."`, `fold_batch_size=100`, `cascade={...}`).

### Tool-Equipped Agents (Python API only)

Use `agent=docetl.Agent(...)` on `.map()`, `.filter()`, or `.reduce()` when an operation needs tools before returning structured output:

```python
@docetl.tool
def lookup_sla(customer_tier: str) -> dict[str, str | int]:
    """Return support entitlements for a customer tier."""
    return {
        "enterprise": {"response_hours": 1, "escalation": "page-on-call"},
        "growth": {"response_hours": 4, "escalation": "queue-lead"},
        "free": {"response_hours": 48, "escalation": "self-serve"},
    }.get(customer_tier.lower(), {"response_hours": 24, "escalation": "standard"})

agent = docetl.Agent(tools=[lookup_sla], max_turns=5, max_tool_calls=3)
rows = (
    docetl.from_list([{"ticket": "Production API latency is above SLO", "customer_tier": "enterprise"}])
    .map(
        prompt="Use lookup_sla to classify this ticket: {{ input.ticket }} / {{ input.customer_tier }}",
        output={"schema": {"priority": "str", "next_action": "str"}},
        model="gpt-6-luna",
        agent=agent,
    )
    .collect()
)
```

**Keyless web research with Parallel Search MCP:**
Add `docetl.tools.parallel_search(timeout=30)` to `Agent(tools=[...])` for any LiteLLM function-calling model. It provides `parallel_search` and `parallel_fetch` with no Parallel account, API key, or browser setup (each row gets an isolated session preserved across retries; intended for exploration/light use; only send queries/URLs appropriate for an external service):

```python
rows = (
    docetl.from_list([{"company": "Databricks"}])
    .map(
        prompt="Research {{ input.company }}. Search for its official website, fetch a relevant page, and summarize its products with source URLs.",
        output={"schema": {"summary": "str", "sources": "list[str]"}},
        model="gpt-6-luna",
        agent=docetl.Agent(tools=[docetl.tools.parallel_search(timeout=30)]),
    )
    .collect()
)
```

Key points:
- Agents are **Python-only**; do not put `agent` configs in YAML and do not export them with `.to_yaml()` / `.to_python()`.
- `agent=` cannot be combined with `cascade` or decision models.
- The operation `model=` selects the model. Python tools wrapped with `@docetl.tool` and `docetl.tools.parallel_search()` are provider-portable across LiteLLM function-calling models.
- OpenAI-hosted tools (`WebSearchTool`, hosted `ShellTool`, `docetl.tools.bash(...)`, `docetl.tools.Sandbox.create(...)`) require an OpenAI hosted-tool path. `docetl.tools.Sandbox.create(...)` creates a persistent OpenAI hosted container; `sandbox.bash()` binds a shell tool to that container.
- Specialist subagents can be exposed as manager-agent tools with `specialist.as_tool(name=..., description=...)`.
- For richer examples and provider caveats, read:
  - `docs/api-reference/python.md#tool-equipped-mapfilterreduce`
  - `docs/operators/map.md#tool-equipped-map-agents`
  - `docs/operators/filter.md#tool-equipped-filter-agents`
  - `docs/operators/reduce.md#tool-equipped-reduce-agents`
  - `docs/examples/tool-equipped-research-agents.md`

### Key Configuration

- **`default_model`**: Use `gpt-6-luna` for generative extraction, summarization, and synthesis, and override `model:` per operation when using dedicated decision models (e.g., `typesafe/jev-latest`)
- **`intermediate_dir`**: Always set to log intermediate results
- **`system_prompt`**: Describe the data based on what you actually observed

### Model Selection: Decision Models vs. Generative LLMs

DocETL natively supports **System One / decision models** (such as TypeSafe Jev `typesafe/jev-latest`, OpenAI `openai/gpt-6-luna`, Gemini Decision 1 `gemini/gemini-decision-1`, Cloudflare Clef `cloudflare/clef-flash`, self-hosted `vllm/...` / `laya/...` / `bespoke/...`, or LiteLLM gateway `litellm_proxy/<deployment>`) via LiteLLM's `litellm.systemone()` API (requires `litellm>=1.112.0`).

Unlike generative LLMs, decision models return **calibrated probabilities and confidence scores** without free-form text generation — making them much faster and cheaper for classification, routing, scoring, filtering, and pairwise matching.

| Operation Type | Recommended Model | Rationale |
|---|---|---|
| Decide (classify / route / score / tag) | `typesafe/jev-latest` (or `openai/gpt-6-luna`, `gemini/gemini-decision-1`, `cloudflare/clef-flash`) | Parallel typed questions (`noul`/`choice`/`score`) with calibrated probabilities |
| Filter (binary keep/drop) | `typesafe/jev-latest` directly, `openai/gpt-6-luna` (`decision_model: true`), or `cascade` (`typesafe/jev-latest` proxy → `gpt-6-luna` oracle) | Decision models excel at fast binary checks; cascades give statistical quality guarantees at a fraction of oracle cost |
| Map (open-ended extraction) | `gpt-6-luna` | Fast, low-cost, 922k context for high-volume free-form/structured extraction |
| Reduce (summarization / synthesis) | `gpt-6-luna` (or `anthropic/claude-sonnet-4-6`) | Strong synthesis across large contexts with low cost |
| Resolve / Equijoin (pairwise matching) | `typesafe/jev-latest` (`comparison_model`) or `cascade` (`typesafe/jev-latest` proxy → `gpt-6-luna` oracle); `gpt-6-luna` for `resolution_model` | Fast calibrated pairwise comparisons; generative LLM only for canonicalization or escalated pairs |

**Rule of thumb:**
- Prefer a **decision model** (`decide`, decision-model `filter`/`resolve`/`equijoin`, or decision-model `cascade` proxy) whenever the task is **yes/no, closed-set classification, rubric scoring, routing, or pairwise matching** and the user has a decision model configured (e.g., `TYPESAFE_API_KEY` or LiteLLM gateway).
- Prefer a **generative LLM** (`map`, `reduce`, `extract`, `agent`) for **open-ended extraction, free-text summarization, multi-field structured parsing, or tool/retriever/PDF workflows**.
- **Hybrid pattern:** Run `decide` with `include_scores: true` and route low-confidence rows (`code_filter` on `<q>_confidence < 0.8`) to a generative LLM, OR use a **BARGAIN model cascade (`cascade:`)** on `filter`/`resolve`/`equijoin` to escalate uncertain items automatically with statistical guarantees.

## Step 4: Writing Effective Prompts & Decision Criteria

**Prompts must be specific to the data, not generic.** After reading the input data:

### Bad (Generic) Prompt
```yaml
prompt: |
  Extract key information from this document.
  {{ input.text }}
```

### Good (Specific) Prompt
```yaml
prompt: |
  You are analyzing a medical transcript from a doctor-patient visit.

  The transcript follows this format:
  - Doctor statements are prefixed with "DR:"
  - Patient statements are prefixed with "PT:"
  - Timestamps appear in brackets like [00:05:23]

  From the following transcript, extract:
  1. All medications mentioned (brand names or generic)
  2. Dosages if specified
  3. Patient-reported side effects or concerns

  Transcript:
  {{ input.transcript }}

  Be thorough - patients often mention medication names informally.
  If a medication is unclear, include it with a note.
```

### Prompt & Criteria Writing Guidelines

1. **Describe the data format** you observed
2. **Be specific about what to extract** - list exact fields
3. **Mention edge cases** you noticed in the data
4. **Provide examples** if the task is ambiguous
5. **Set expectations** for handling missing/unclear information
6. **For `decide` and decision-model cascades**: separate raw document data (`state_keys` or `state`) from the judgment criterion (`instructions` / `proxy_instructions`). Make `choice` criteria mutually exclusive with crisp descriptions and `score` criteria strictly ordered from low to high.

## Step 5: Choosing Operations

Many tasks only need a **single `map` or `decide` operation**. Use good judgment:

| Task | Recommended Approach |
|---|---|
| Classify, route, score, or multi-tag each doc | Single `decide` (with a decision model like `typesafe/jev-latest`) |
| Confidence-based routing (cheap model + LLM fallback) | `decide` (`include_scores: true`) → `code_filter` (low confidence) → `map` |
| High-volume binary filter with quality guarantee | `filter` with `cascade` (decision/embedding/chat proxy → oracle LLM) or direct decision-model `filter` |
| Extract open-ended info from each doc | Single `map` |
| Multiple extractions | Multiple `map` operations chained (or `parallel_map`) |
| Extract then summarize | `map` → `reduce` |
| Filter then extract | `filter` → `map` (plan rewriter also pushes independent filters below `map`/`decide` automatically) |
| Split long docs (with neighbor context) | `split` → `gather` → `map` → `reduce` |
| Deduplicate entities | `map` → `unnest` → `resolve` |
| Semantically join two datasets | `equijoin` (supports decision models & `cascade`) |
| Subset / stratify / rank top rows | `sample` |

## Operation Reference

### Decide Operation (Decision / System One Models)

Evaluates one or more typed decision questions (`noul`, `choice`, or `score`) per document in a single parallel pass via `litellm.systemone()`. Fast, inexpensive, and returns calibrated probabilities and confidence scores.

**YAML:**
```yaml
- name: triage_tickets
  type: decide
  model: typesafe/jev-latest
  state_keys:
    - subject
    - body
  include_scores: true
  skip_on_error: true
  questions:
    is_billing:
      type: noul
      instructions: "Is this ticket about billing, refunds, or subscriptions?"
      threshold: 0.5
    department:
      type: choice
      instructions: "Which team should handle this ticket?"
      criteria:
        billing: "Invoices, payments, refunds, cancellations"
        engineering: "Bugs, crashes, outages, API issues"
        product: "Feature requests, UX suggestions"
    urgency:
      type: score
      instructions: "How urgent is this ticket?"
      criteria:
        - "can wait"
        - "this week"
        - "immediate / production outage"
```

**Python:**
```python
rows = (
    docetl.read_json("tickets.json")
    .decide(
        "triage_tickets",
        model="typesafe/jev-latest",
        state_keys=["subject", "body"],
        include_scores=True,
        questions={
            "is_billing": {
                "type": "noul",
                "instructions": "Is this ticket about billing, refunds, or subscriptions?",
                "threshold": 0.5,
            },
            "department": {
                "type": "choice",
                "instructions": "Which team should handle this ticket?",
                "criteria": {
                    "billing": "Invoices, payments, refunds, cancellations",
                    "engineering": "Bugs, crashes, outages, API issues",
                    "product": "Feature requests, UX suggestions",
                },
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this ticket?",
                "criteria": ["can wait", "this week", "immediate / production outage"],
            },
        },
    )
    .collect()
)
```

**Question types:**

| Type | Purpose | `criteria` | Primary output column | Extra columns (`include_scores: true`) |
|---|---|---|---|---|
| `noul` | Yes/no probability | Optional (`dict`) | `float` in `[0, 1]`, or `bool` if `threshold` is set | `<name>_prob` (when `threshold` is set) |
| `choice` | Pick one option from a closed set | Required (`dict` of `{option: description}` or `list[str]`) | `string` (selected option) | `<name>_confidence`, `<name>_probabilities` |
| `score` | Rate on an ordered rubric | Required (`list` of ≥2 ordered levels) | `float` (expected score) | `<name>_confidence`, `<name>_probabilities` |

**Key parameters & caveats:**
- `questions` (required): non-empty dict of `{output_col: {type, instructions, criteria?, threshold?}}`. `threshold` is only valid for `noul`.
- `model`: decision model ID (e.g., `typesafe/jev-latest`, `typesafe/jev-1.14.0`, `openai/gpt-6-luna`, `gemini/gemini-decision-1`, `litellm_proxy/<alias>`, `vllm/...`, `laya/...`, `bespoke/...`). Defaults to `default_model`.
- `state_keys` vs `state`: mutually exclusive (omitting both sends the entire row).
  - `state_keys`: list of field paths (supports dot/index paths like `meta.title` or `items[0].text`) sent as structured JSON. Missing/misspelled keys raise `ValueError` rather than silently sending `null`.
  - `state`: Jinja2 template rendered as text state (uses `{{ input.field }}`).
- `include_scores`: when `true`, emits flat sibling columns (`<q>_prob`, `<q>_confidence`, `<q>_probabilities`) so downstream `code_filter` or Jinja prompts can inspect confidence directly (e.g., `doc["department_confidence"] < 0.8`). Question names must not collide with generated score column names.
- `drop_keys`, `timeout` (default `120`), `limit` (max input rows to evaluate), `skip_on_error`, `litellm_completion_kwargs` (for `api_base`, `api_key`, `extra_headers`).
- **No `output.schema` needed**: `decide` derives its flat output schema statically from `questions` and `include_scores`.
- **Unsupported generative options**: `decide` does NOT support `gleaning`, `retriever`, or `validate`.
- **Plan rewrites**: `decide` declares static `ONE_TO_ONE` traits (when `skip_on_error` and `limit` are unset), so independent downstream filters are automatically pushed below `decide`.

### Map Operation

Applies a generative LLM transformation to each document independently.

```yaml
- name: extract_info
  type: map
  prompt: |
    Analyze this document:
    {{ input.text }}

    Extract the main topic and 3 key points.
  output:
    schema:
      topic: string
      key_points: list[string]
  model: gpt-6-luna  # optional, uses default_model if not set
  skip_on_error: true  # recommended for large-scale runs
  validate:  # optional
    - len(output["key_points"]) == 3
  num_retries_on_validate_failure: 2  # optional
```

**Key parameters:**
- `prompt`: Jinja2 template, use `{{ input.field }}` to reference fields
- `output.schema`: Define output structure
- `skip_on_error`: Set `true` to continue on LLM errors (recommended at scale)
- `validate`: Python expressions to validate output
- `sample`: Process only N input documents (for testing)
- `limit`: Stop after producing N outputs
- `drop_keys`: Remove specified keys from output rows
- `pdf_url_key`: Pass PDF URLs/paths directly to vision-capable models
- `batch_prompt` / `max_batch_size`: Process multiple rows per LLM call

Also available: `parallel_map` (run multiple independent prompts per row in parallel) and `extract` (extract verbatim spans/quotes from documents).

### Filter Operation

Keeps or removes documents based on boolean criteria. Output schema must have exactly one boolean field (which is dropped from kept rows).

**Generative LLM filter:**
```yaml
- name: filter_relevant
  type: filter
  skip_on_error: true
  prompt: |
    Document: {{ input.text }}

    Is this document relevant to climate change?
    Respond true or false.
  output:
    schema:
      is_relevant: boolean
```

**Direct Decision Model filter:**
Setting `model` to a decision model dispatches the filter directly to `litellm.systemone()` as a `noul` question instead of a chat completion:

```yaml
- name: billing_only
  type: filter
  model: typesafe/jev-latest
  prompt: "Is this ticket about billing? {{ input.text }}"
  output:
    schema:
      keep: bool
  decision_threshold: 0.5          # optional, default 0.5
  decision_instructions: "Is this ticket about billing?"  # optional
```

- Decision-only provider prefixes (`typesafe/`, `laya/`, `bespoke/`, `strands_decider/`, `nace/`, including behind `litellm_proxy/`) and LiteLLM registry decision models are auto-detected.
- For dual-mode chat/decision models (like `openai/gpt-6-luna`) or custom gateway aliases (`litellm_proxy/decision/jev`), set `decision_model: true` explicitly.
- **Important:** Decision-model filters reject generative-only options at validation: `validate`, `gleaning`, `agent`, `tools`, `pdf_url_key`, `retriever`, `enable_observability`, `batch_prompt`, `calibrate`, and `_short_explanation` in `output.schema`. Do not add `validate` to a decision-model filter!
- For multi-question classification or keeping probabilities/confidence scores on rows, use `decide` instead.
- `limit` on `filter` counts only retained (`true`) documents and stops early once `limit` matches are found.
- For high-volume filters needing frontier-LLM quality at lower cost, add a `cascade:` block (see below).

### Model Cascades with BARGAIN (`cascade:`)

For binary operators (`filter`, `resolve`, `equijoin`) and a `map` with one enum output (2 to 9 labels, chat-model proxy, `accuracy` guarantee only), an opt-in `cascade:` block runs a cheap **proxy** on all items, calibrates a confidence threshold on `<= label_budget` **oracle** labels (the operator's `model` or `comparison_model`), trusts confident proxy predictions, and escalates only uncertain items — preserving a **statistical guarantee** with probability `1 - delta`.

**YAML (decision model proxy → frontier LLM oracle):**
```yaml
- name: is_relevant
  type: filter
  model: gpt-6-luna                # oracle model
  prompt: |
    Is this ticket about billing or refunds?
    Subject: {{ input.subject }}
    Body: {{ input.body }}
  output:
    schema:
      keep: bool
  cascade:
    proxy_model: typesafe/jev-latest
    proxy_instructions: "Is this ticket about billing or refunds?"
    state_keys: [subject, body]
    guarantee: recall              # default for filter (resolve/equijoin default: precision)
    target: 0.95                   # strictly in (0, 1); target: 1.0 is rejected
    delta: 0.05                    # guarantee holds w.p. 1 - delta
    label_budget: 300              # max oracle calls for threshold calibration
```

**Python:**
```python
frame = frame.filter(
    name="is_relevant",
    model="gpt-6-luna",
    prompt="Is this ticket about billing or refunds?\nSubject: {{ input.subject }}\nBody: {{ input.body }}",
    output={"schema": {"keep": "bool"}},
    cascade={
        "proxy_model": "typesafe/jev-latest",
        "proxy_instructions": "Is this ticket about billing or refunds?",
        "state_keys": ["subject", "body"],
        "guarantee": "recall",
        "target": 0.95,
    },
)
```

**Three proxy backends (`proxy_mode: auto | decision | embedding | logprob`):**
1. **Decision model proxy** (e.g., `typesafe/jev-latest`, `gemini/gemini-decision-1`, or `openai/gpt-6-luna` / `litellm_proxy/<alias>` with `proxy_mode: decision`): returns calibrated `noul` probabilities directly via `litellm.systemone()`, avoiding provider logprob limitations. Supports `proxy_instructions`, `state_keys` (requires `proxy_instructions`), and `proxy_completion_kwargs` (for proxy `api_base`/`api_key`/`extra_headers`).
2. **Embedding model proxy** (e.g., `text-embedding-3-small`): embeds all items and fits a logistic regression on half of `label_budget` oracle labels — very cheap for topical high-volume filters.
3. **Chat model proxy** (any logprobs-capable chat model, e.g., `gpt-4o-mini`): scores via single-token logprobs (provider must support `logprobs`).

**Guarantees:**

| Guarantee | Meaning | Default for |
|---|---|---|
| `recall` | Keeps ≥ `target` fraction of truly-positive items | `filter` |
| `precision` | ≥ `target` fraction of positive outputs are truly positive | `resolve`, `equijoin` |
| `accuracy` | Matches oracle on ≥ `target` fraction of all items | Any binary op |
| `precision+recall` | Both precision and recall ≥ `target` jointly (adaptive oracle usage; ignores `label_budget`) | High-stakes filters/joins |

**Limitations:** Binary operators only (`filter`, `resolve`, `equijoin`). Cannot be combined with `agent`, `retriever`, or `pdf_url_key` (rejected at validation).

### Reduce Operation

Aggregates documents by a key using an LLM.

**Always include `fold_prompt` and `fold_batch_size`** for reduce operations. This handles cases where a group is too large to fit in context.

```yaml
- name: summarize_by_category
  type: reduce
  reduce_key: category  # use "_all" to aggregate everything
  skip_on_error: true
  prompt: |
    Summarize these {{ inputs | length }} items for category "{{ inputs[0].category }}":

    {% for item in inputs %}
    - {{ item.title }}: {{ item.description }}
    {% endfor %}

    Provide a 2-3 sentence summary of the key themes.
  fold_prompt: |
    You have a summary based on previous items, and new items to incorporate.

    Previous summary (based on {{ output.item_count }} items):
    {{ output.summary }}

    New items ({{ inputs | length }} more):
    {% for item in inputs %}
    - {{ item.title }}: {{ item.description }}
    {% endfor %}

    Write a NEW summary that covers ALL items (previous + new).

    IMPORTANT: Output a clean, standalone summary as if describing the entire dataset.
    Do NOT mention "updated", "added", "new items", or reference the incremental process.
  fold_batch_size: 100
  output:
    schema:
      summary: string
      item_count: int
  validate:
    - len(output["summary"].strip()) > 0
  num_retries_on_validate_failure: 2
```

**Critical: Writing Good Fold Prompts**

The `fold_prompt` is called repeatedly as batches are processed. Its output must:
1. **Reflect ALL data seen so far**, not just the latest batch
2. **Be a clean, standalone output** - no "updated X" or "added Y items" language
3. **Match the same schema** as the initial `prompt` output

Bad fold_prompt output: "Added 50 new projects. The updated summary now includes..."
Good fold_prompt output: "Developers are building privacy-focused tools and local-first apps..."

**Estimating `fold_batch_size`:**
- **Use 100+ for most cases** - larger batches = fewer LLM calls = lower cost
- For very long documents, reduce to 50-75
- For short documents (tweets, titles), can use 150-200
- Models like `gpt-6-luna` have very large contexts (922k tokens), so batch size is rarely the bottleneck

**Key parameters:**
- `reduce_key`: Field to group by (or list of fields, or `_all`)
- `fold_prompt`: Template for incrementally adding items to existing output (recommended/required for large groups)
- `fold_batch_size`: Number of items per fold iteration (use 100+)
- `merge_prompt` / `merge_batch_size`: Optional parallel tree-merge for associative reductions
- `associative`: Set to `false` if order matters
- `retriever`: `{{ retrieval_context }}` is available in initial, fold, and merge prompts
- `persist_intermediates`: Safely persists fold and fold-and-merge intermediate states

### Split & Gather Operations

**Split** divides long text into smaller chunks (no LLM call; token chunking preserves Unicode boundaries):

```yaml
- name: split_document
  type: split
  split_key: content
  method: token_count  # or "delimiter"
  method_kwargs:
    num_tokens: 500
    model: gpt-6-luna
```

**Split output adds:**
- `{split_key}_chunk`: The chunk content
- `{op_name}_id`: Original document ID
- `{op_name}_chunk_num`: Chunk number

**Gather** complements `split` by attaching surrounding peripheral chunks and inherited section headers (no LLM call):

```yaml
- name: gather_context
  type: gather
  content_key: content_chunk
  doc_id_key: split_document_id
  order_key: split_document_chunk_num
  peripheral_chunks:
    previous:
      tail:
        count: 1
    next:
      head:
        count: 1
```

### Unnest Operation

Flattens list (or nested dict) fields into separate rows. No LLM call.

```yaml
- name: unnest_items
  type: unnest
  unnest_key: items  # field containing the list
  keep_empty: false  # optional
  # expand_fields: ["name", "value"]  # optional, for list of dicts
  # recursive: true                   # optional, for nested lists
```

**Example:** If a document has `items: ["a", "b", "c"]`, unnest creates 3 documents, each with `items: "a"`, `items: "b"`, `items: "c"`.

### Sample Operation

Selects a subset of rows using deterministic or embedding/FTS-ranked sampling (no generative LLM call):

```yaml
- name: sample_rows
  type: sample
  method: uniform  # uniform | first | outliers | custom | top_embedding | top_fts
  samples: 50      # count or fraction (e.g., 0.1)
  stratify_key: category       # optional, string or list of keys
  samples_per_group: false     # false = proportional total budget; true = N per group
```

Note: `sample` with `method: first` can be pushed below upstream 1:1 ops by automatic `limit_pushdown` plan rewrites.

### Resolve & Equijoin Operations

**Resolve** deduplicates and canonicalizes entities via pairwise comparison (`input1`, `input2`) and group resolution (`inputs`):

```yaml
- name: dedupe_names
  type: resolve
  skip_on_error: true
  comparison_model: typesafe/jev-latest  # fast decision model (or LLM + cascade)
  decision_instructions: "Do these two records refer to the same person?"
  comparison_prompt: |
    Person 1: {{ input1.name }} ({{ input1.email }})
    Person 2: {{ input2.name }} ({{ input2.email }})
  resolution_model: gpt-6-luna
  resolution_prompt: |
    Standardize this person's name:

    {% for entry in inputs %}
    - {{ entry.name }}
    {% endfor %}

    Return the canonical name.
  output:
    schema:
      name: string
```

- **Automatic blocking**: If you omit `blocking_threshold`, `blocking_conditions`, and `limit_comparisons`, DocETL automatically computes an embedding-based blocking threshold at runtime (targeting 95% recall by default; configurable via `blocking_target_recall`). You can also specify `blocking_keys`, `blocking_threshold`, and `blocking_conditions` explicitly.
- **Decision models & cascades**: `comparison_model` supports direct decision models (`typesafe/jev-latest`, or dual-mode/gateway models with `decision_model: true`, plus `decision_instructions` / `decision_threshold`; `gleaning` is unsupported with decision models) as well as `cascade:` (default `guarantee: precision`).

**Equijoin** semantically joins two datasets (`left` and `right` in `comparison_prompt`):

```yaml
- name: match_companies
  type: equijoin
  comparison_model: gpt-6-luna
  comparison_prompt: |
    Are these the same company?
    Left: {{ left.company_name }} ({{ left.domain }})
    Right: {{ right.org }} ({{ right.website }})
  blocking_threshold: 0.8
  cascade:
    proxy_model: typesafe/jev-latest
    proxy_instructions: "Are these two records the same company?"
    target: 0.9   # default guarantee: precision
```

In Python: `left_frame.equijoin(right_frame, comparison_prompt=..., comparison_model=..., cascade={...})`. Supports direct decision models on `comparison_model` and `cascade:` just like `resolve`.

### Code Operations

Deterministic Python transformations without LLM calls.

**code_map:**
```yaml
- name: compute_stats
  type: code_map
  code: |
    def transform(doc) -> dict:
        return {
            "word_count": len(doc["text"].split()),
            "char_count": len(doc["text"])
        }
```

**code_reduce:**
```yaml
- name: aggregate
  type: code_reduce
  reduce_key: category
  code: |
    def transform(items) -> dict:
        total = sum(item["value"] for item in items)
        return {"total": total, "count": len(items)}
```

**code_filter (also great for confidence routing after `decide`):**
```yaml
- name: route_uncertain
  type: code_filter
  code: |
    def transform(doc) -> bool:
        return doc["department_confidence"] < 0.8
```

### Web Search Operation (YAML)

Enriches rows with web search results. Supports keyless Parallel Search with `search_engine: parallel` (no API key or browser needed):

```yaml
- name: find_sources
  type: web_search
  search_engine: parallel
  query_template: "{{ input.company }} official website"
  output_field: search_results
  max_results: 5
```

### Retrievers (LanceDB)

Augment generative LLM operations with retrieved context from a LanceDB index. Useful for:
- Finding related documents to compare against
- Providing additional context for extraction/classification
- Cross-referencing facts across a dataset

**Define a retriever:**
```yaml
retrievers:
  facts_index:
    type: lancedb
    dataset: extracted_facts  # dataset to index
    index_dir: workloads/wiki/lance_index
    build_index: if_missing  # if_missing | always | never
    index_types: ["fts", "embedding"]  # or "hybrid"
    fts:
      index_phrase: "{{ input.fact }}: {{ input.source }}"
      query_phrase: "{{ input.fact }}"
    embedding:
      model: openai/text-embedding-3-small
      index_phrase: "{{ input.fact }}"
      query_phrase: "{{ input.fact }}"
    query:
      mode: hybrid
      top_k: 5
```

**Use in operations:**
```yaml
- name: find_conflicts
  type: map
  retriever: facts_index
  prompt: |
    Check if this fact conflicts with any retrieved facts:

    Current fact: {{ input.fact }} (from {{ input.source }})

    Related facts from other articles:
    {{ retrieval_context }}

    Return whether there's a genuine conflict.
  output:
    schema:
      has_conflict: boolean
```

**Python API** — create a `docetl.Retriever` object and pass it to operations:
```python
retriever = docetl.Retriever(
    dataset="facts",  # the frame's input dataset (basename of facts.json)
    index_dir="workloads/wiki/lance_index",
    index_types=["fts", "embedding"],
    fts={"index_phrase": "{{ input.fact }}", "query_phrase": "{{ input.fact }}"},
    embedding={
        "model": "openai/text-embedding-3-small",
        "index_phrase": "{{ input.fact }}",
        "query_phrase": "{{ input.fact }}",
    },
    query={"mode": "hybrid", "top_k": 5},
)

results = (
    docetl.read_json("facts.json")
    .map(
        prompt="Check conflicts: {{ input.fact }}\n{{ retrieval_context }}",
        output={"schema": {"has_conflict": "boolean"}},
        retriever=retriever,
    )
    .collect()
)
```
The `retriever` parameter is available on `.map()`, `.filter()` (generative only), `.reduce()` (including fold and merge calls), and `.extract()`. It is **not** supported on `decide`, decision-model `filter`, or `cascade` operations.

In the Python API, pass the data to index directly with `data=` (a file path or list of dicts — use this for external knowledge bases), or reference an existing pipeline dataset with `dataset=`: the frame's own input (file basename, or `from_list`'s `name=`, default `"data"`) or a previous step's output (`step_<operation_name>`).

**Key points:**
- `{{ retrieval_context }}` is injected into prompts automatically (including `reduce` fold and merge calls)
- Index is built on first use (when `build_index: if_missing`)
- Supports full-text (`fts`), vector (`embedding`), or `hybrid` search
- Use `save_retriever_output: true` to debug what was retrieved
- **Can index intermediate outputs**: Retriever can index the output of a previous pipeline step, enabling patterns like "extract facts → index facts → retrieve similar facts for each"

## Documentation Reference

For detailed parameters, advanced features, and more examples, read the repo docs:
- **Operations**: `docs/operators/` (`decide.md`, `map.md`, `reduce.md`, `filter.md`, `resolve.md`, `equijoin.md`, `split.md`, `gather.md`, `sample.md`, `unnest.md`, `code.md`, `extract.md`, `cluster.md`)
- **Python API**: `docs/api-reference/python.md`
- **Concepts**: `docs/concepts/` (`pipelines.md`, `operators.md`, `schemas.md`)
- **Optimization**: `docs/optimization/` (`cascades.md`, `plan-rewrites.md`, `moar.md`, `fallback-models.md`)
- **MOAR extensibility**: `docs/developer-reference/moar-extensibility.md`
- **Examples**: `docs/examples/` (including `tool-equipped-research-agents.md`)

## Step 6: Environment Setup

Before running, verify API keys exist:

```bash
# Check for .env file
cat .env
```

Required keys depend on the models used:
- **OpenAI** (chat, embeddings, and `openai/gpt-6-luna` decisions): `OPENAI_API_KEY`
- **TypeSafe Jev** (`typesafe/jev-latest`, `typesafe/jev-1.14.0`): `TYPESAFE_API_KEY`
- **Anthropic**: `ANTHROPIC_API_KEY`
- **Google Gemini** (chat and `gemini/gemini-decision-1`): `GEMINI_API_KEY`
- **Azure**: `AZURE_API_KEY`
- **LiteLLM Proxy / Gateway** (`litellm_proxy/<deployment>`): `LITELLM_PROXY_API_BASE`, `LITELLM_PROXY_API_KEY` (or YAML `default_lm_api_base`)
- **Parallel Search** (`docetl.tools.parallel_search()` / `web_search` with `search_engine: parallel`): keyless (no API key needed)

**Decision model version requirement:** `litellm>=1.112.0` is required for `litellm.systemone()` (`decide`, decision-model `filter`/`resolve`/`equijoin`, and decision-model cascades).

If missing, prompt user to create `.env`:
```
OPENAI_API_KEY=sk-...
TYPESAFE_API_KEY=...
```

## Step 7: Execution

**Always test on a sample first, then run full pipeline.**

### Test Run (Required)

Add `sample: 10-20` to your first operation in YAML, or call `frame.show(max=10)` / pass `sample=10` in Python:

**YAML:**
```bash
docetl run pipeline.yaml
```

**Python:**
```python
frame = (
    docetl.read_json("dataset.json")
    .map(prompt="...", output={"schema": {"field": "type"}}, sample=10)
)
print(frame.explain(optimized=True))  # inspect plan & automatic rewrites before running
results = frame.collect()
print(f"Test cost: ${frame.total_cost:.4f}")
```

**Inspect the test results before proceeding:**
```python
import json
from collections import Counter

# Load intermediate results
with open("intermediates/step_name/operation_name.json", encoding="utf-8") as f:
    data = json.load(f)

print(f"Processed: {len(data)} docs")

# Check distributions
if data and "domain" in data[0]:
    print("Domain distribution:")
    for k, v in Counter(d["domain"] for d in data).most_common():
        print(f"  {k}: {v}")

# Show sample outputs
print("\nSample output:")
print(json.dumps(data[0], indent=2))
```

### Full Run
Once test results look good:
1. Remove the `sample` parameter from the pipeline
2. Ask user for permission (estimate cost based on test run)
3. Run full pipeline
4. **Show final results** - distributions, key insights, trends

Options:
- `--max_threads N` - Control parallelism

Check intermediate results in the `intermediate_dir` folder to debug each step.

## Step 8: Optimization

DocETL provides three complementary optimization layers:

### 1. Automatic Plan Rewrites (On by Default)

Before execution, DocETL lifts every pipeline into a typed relational logical plan and applies equivalence-preserving rewrites automatically:
- **`selection_pushdown`**: pushes an independent filter below 1:1 ops (including `map` and `decide`) when the filter doesn't read any fields the upstream op writes.
- **`limit_pushdown`**: pushes `sample` (`method: first`) below 1:1 ops so upstream LLM calls run only on kept rows.

Inspect applied rewrites with `frame.explain(optimized=True)` (or `frame.plan()`). To disable or select specific rules:

```yaml
# YAML
plan_rewrites: false                      # off entirely
# or:
plan_rewrites: ["selection_pushdown"]     # disable limit pushdown
```

```python
# Python (in-process runs)
docetl.plan_rewrites = False
```

Note: checkpoint hashes are computed over the rewritten plan, so toggling `plan_rewrites` invalidates old checkpoints once.

### 2. Model Cascades (`cascade:`)

For binary operations (`filter`, `resolve`, `equijoin`), add a `cascade:` block (see Operation Reference above) to pair a cheap proxy (like `typesafe/jev-latest`, `text-embedding-3-small`, or a logprobs-capable chat model) with a stronger oracle LLM (e.g., `gpt-6-luna`) under a BARGAIN statistical guarantee.

### 3. MOAR Optimizer (Offline Pareto Search)

Use MOAR to search the Pareto frontier of **cost vs. accuracy** tradeoffs across pipeline rewrites and models.

**YAML approach** — add `optimizer_config` to the pipeline:

```yaml
optimizer_config:
  evaluation_file: evaluate.py    # required: file with @docetl.register_eval function
  metric_key: score               # required: key returned by eval function
  save_dir: ./optimization_results
  max_iterations: 20
  # available_models:             # optional: auto-detected from API keys if omitted
  #   - gpt-6-luna
  #   - anthropic/claude-sonnet-4-6
  # rewrite_agent_model: gpt-6-luna
```

```bash
docetl build pipeline.yaml
```

(MOAR is the default/only optimizer for `docetl build` — no `--optimizer` flag needed.)

**Python approach** — call `.optimize()` on the Frame:

```python
@docetl.register_eval
def evaluate(results):
    correct = sum(1 for o in results if is_correct(o))
    return {"score": correct / len(results)}

optimized = frame.optimize(
    eval_fn=evaluate,
    metric_key="score",
    models=["gpt-6-luna", "anthropic/claude-sonnet-4-6"],
    max_iterations=20,
    save_dir="./optimization_results",
)

rows = optimized.collect()
print(optimized.search_results.to_df())  # Pareto frontier
```

Set `DOCETL_MOAR_PLAN_SUMMARY=1` to include the typed logical plan summary in MOAR's rewrite agent context. See `docs/developer-reference/moar-extensibility.md` for adding custom MOAR rewrite directives.

## Output Schemas

**Keep schemas minimal and simple** unless the user explicitly requests more fields. Default to 1-3 output fields per operation. Only add more fields if the user specifically asks for them.

Note: `decide` operations do not use `output.schema` — their output columns are derived automatically from `questions` (plus `<q>_prob` / `<q>_confidence` / `<q>_probabilities` when `include_scores: true`).

**Nesting limit:** Maximum 2 levels deep (e.g., `list[{field: str}]` is allowed, but no deeper).

```yaml
# Good - minimal, focused on the core task
output:
  schema:
    summary: string

# Good - a few fields when task requires it
output:
  schema:
    topic: string
    keywords: list[string]

# Acceptable - 2 levels of nesting (list of objects)
output:
  schema:
    items: "list[{name: str, value: int}]"

# Bad - too many fields (unless user explicitly requested all of these)
output:
  schema:
    conflicts_found: bool
    num_conflicts: int
    conflicts: "list[{claim_a: str, source_a: str, claim_b: str, source_b: str}]"
    analysis_summary: str

# Bad - more than 2 levels of nesting (not supported)
output:
  schema:
    data: "list[{nested: {too: {deep: str}}}]"
```

**Guidelines:**
- Start with the minimum fields needed to answer the user's question
- Avoid complex nested objects unless explicitly requested
- If you need structured data, prefer multiple simple operations over one complex schema
- Complex schemas increase LLM failures and costs

Supported types: `string`, `int`, `float`, `bool`, `list[type]`, `enum`

## Validation

**Always add validation to generative LLM operations** (`map`, `reduce`, generative `filter`, generative `resolve`). Validation catches malformed outputs and retries automatically.

**Do NOT add `validate:` to `decide` or decision-model `filter` operations** — decision models return calibrated probabilities and closed-set choices directly, and DocETL raises a validation error if `validate` is set on a decision-model filter.

```yaml
- name: extract_keywords
  type: map
  prompt: |
    Extract 3-5 keywords from: {{ input.text }}
  output:
    schema:
      keywords: list[string]
  validate:
    - len(output["keywords"]) >= 3
    - len(output["keywords"]) <= 5
  num_retries_on_validate_failure: 2
```

Common validation patterns:
```yaml
# List length constraints
- len(output["items"]) >= 1
- len(output["items"]) <= 10

# Enum/allowed values
- output["sentiment"] in ["positive", "negative", "neutral"]

# String not empty
- len(output["summary"].strip()) > 0

# Numeric ranges
- output["score"] >= 0
- output["score"] <= 100
```

## Jinja2 Templating

For `map`, `filter`, and `decide` (`state:` template), use `input`:
```yaml
prompt: |
  Document: {{ input.text }}
  {% if input.metadata %}
  Context: {{ input.metadata }}
  {% endif %}
```

For `reduce` and `resolve` (`resolution_prompt`), use `inputs` (list):
```yaml
prompt: |
  Summarize these {{ inputs | length }} items:
  {% for item in inputs %}
  - {{ item.summary }}
  {% endfor %}
```

For `resolve` (`comparison_prompt`), use `input1` and `input2`. For `equijoin` (`comparison_prompt`), use `left` and `right`.

## Troubleshooting

### Pipeline won't run
- Check `.env` has the right API keys (`OPENAI_API_KEY`, `TYPESAFE_API_KEY`, `LITELLM_PROXY_API_KEY`, etc.)
- Verify dataset file exists and is valid JSON/CSV/Parquet
- Check YAML syntax
- If using decision models (`decide` / decision-model `filter` / decision `cascade`), verify `litellm>=1.112.0` is installed

### Decision model errors
- **Gateway alias or dual-mode model treated as chat model**: set `decision_model: true` on `filter`/`resolve`/`equijoin`, or `proxy_mode: decision` inside `cascade:` (required for dual-mode models like `openai/gpt-6-luna` and custom `litellm_proxy/<alias>` routes)
- **Rejected options on decision-model `filter` / `decide`**: remove generative-only options (`validate`, `gleaning`, `retriever`, `agent`, `tools`, `pdf_url_key`, `batch_prompt`, `calibrate`, `_short_explanation`)
- **Missing `state_keys` error**: `state_keys` uses strict lookup (`ValueError` on missing/misspelled keys); verify the exact keys in your input rows
- **Score column name collision**: when `include_scores: true` on `decide`, ensure no question is named `<other_q>_prob`, `<other_q>_confidence`, or `<other_q>_probabilities`
- **Cascade `target: 1.0` rejected**: `target` must be strictly in `(0, 1)` — use e.g. `0.99`

### Bad outputs
- Read more input data examples to improve prompt/criteria specificity
- Add `validate` rules with retries (for generative LLM operations)
- Simplify output schema
- Add concrete examples to prompt (or sharper `criteria` descriptions for `decide`)

### High costs
- Replace generative classification/filtering/scoring `map`/`filter` steps with a **decision model** (`decide` or decision-model `filter`/`resolve`/`equijoin`)
- Add a **BARGAIN `cascade:`** on `filter`/`resolve`/`equijoin` (e.g., `typesafe/jev-latest` or `text-embedding-3-small` proxy → frontier LLM oracle)
- Use `gpt-6-luna` for high-volume extraction and synthesis
- Add `sample: 10` (or `frame.show(max=10)`) to test on a subset first
- Check `frame.explain(optimized=True)` to verify `selection_pushdown` is pushing filters ahead of expensive ops
- Run MOAR optimizer (`docetl build pipeline.yaml`) to find cost-efficient rewrites

### Check intermediate results
Look in `intermediate_dir` folder to debug each step.

## Quick Reference

```bash
# Run pipeline
docetl run pipeline.yaml

# Run with more parallelism
docetl run pipeline.yaml --max_threads 16

# Optimize pipeline with MOAR (cost/accuracy Pareto frontier)
docetl build pipeline.yaml

# Clear LLM / decision-model cache
docetl clear-cache

# Install / uninstall Claude Code skill
docetl install-skill
docetl install-skill --uninstall

# Check version
docetl version
```
