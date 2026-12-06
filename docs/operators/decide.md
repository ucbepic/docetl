# Decide Operation

The Decide operation evaluates one or more typed decision questions (`noul`, `choice`, or `score`) per document in a single parallel pass using a **System One / decision model** (such as TypeSafe Jev, OpenAI `gpt-6-luna`, Gemini Decision 1, Cloudflare Clef, or self-hosted vLLM/Laya/Nimble) via LiteLLM's unified `litellm.systemone` API.

Unlike generative LLM operators (`map`, `reduce`), decision models return calibrated probabilities and confidence scores rather than free-form text, making `decide` fast and inexpensive for classification, routing, scoring, and multi-attribute tagging.

```mermaid
flowchart LR
    d["doc (state)"] --> m["Decision Model<br/>(parallel questions)"]
    m --> q1["is_billing: true (0.99)"]
    m --> q2["department: 'billing'"]
    m --> q3["urgency: 0.88"]
```

## Example: Multi-Question Support Ticket Triage

=== "YAML"

    ```yaml
    - name: triage_tickets
      type: decide
      model: typesafe/jev-latest
      state_keys:
        - subject
        - body
      include_scores: true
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

=== "Python"

    ```python
    import docetl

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

??? example "Sample Input and Output"

    **Input:**
    ```json
    [
      {
        "id": 1,
        "subject": "Double charge",
        "body": "I was billed twice for my October invoice. Please refund one."
      }
    ]
    ```

    **Output (`include_scores: true`):**
    ```json
    [
      {
        "id": 1,
        "subject": "Double charge",
        "body": "I was billed twice for my October invoice. Please refund one.",
        "is_billing": true,
        "is_billing_prob": 0.99,
        "department": "billing",
        "department_confidence": 1.0,
        "department_probabilities": {"billing": 1.0, "engineering": 0.0, "product": 0.0},
        "urgency": 0.88,
        "urgency_confidence": 0.91,
        "urgency_probabilities": {"0": 0.12, "1": 0.88, "2": 0.0}
      }
    ]
    ```

## Question Types

| Type | Purpose | `criteria` | Primary output column | Extra columns (`include_scores: true`) |
|---|---|---|---|---|
| `noul` | Yes/no probability | Optional | `float` in `[0, 1]`, or `bool` if `threshold` is set | `<name>_prob` (when `threshold` is set) |
| `choice` | Pick one option from a closed set | Required (`dict` of `{option: description}` or `list[str]`) | `string` (selected option) | `<name>_confidence`, `<name>_probabilities` |
| `score` | Rate on an ordered rubric | Required (`list` of ≥2 ordered levels) | `float` (expected score) | `<name>_confidence`, `<name>_probabilities` |

!!! note "Flat Output Columns"
    Score and confidence metadata are written as flat sibling columns so downstream `code_filter` and Jinja prompts can reference them directly (e.g., `doc["department_confidence"] < 0.8` to route uncertain rows to a generative LLM). Question names must not collide with generated score column names when `include_scores: true`.

## Configuration

### Required Parameters

| Parameter | Type | Description |
|---|---|---|
| `name` | string | Unique operation name. |
| `type` | string | Must be `"decide"`. |
| `questions` | dict | Non-empty mapping of output column name to question spec (`type`, `instructions`, and optional `criteria` / `threshold`). |

### Optional Parameters

| Parameter | Type | Description | Default |
|---|---|---|---|
| `model` | string | Decision model ID (e.g. `typesafe/jev-latest`, `openai/gpt-6-luna`, or `litellm_proxy/<alias>`). | `default_model` |
| `state_keys` | list[str] | Row field paths (supports dot/index notation like `meta.title` or `items[0].text`) sent as structured JSON `state`. Mutually exclusive with `state`. | Entire row |
| `state` | string | Jinja2 template rendered as the text `state`. Mutually exclusive with `state_keys`. | — |
| `include_scores` | bool | Emit flat `<q>_prob`, `<q>_confidence`, and `<q>_probabilities` columns alongside primary answers. | `false` |
| `drop_keys` | list[str] | Keys to remove from each output row. | `[]` |
| `timeout` | int | Per-request timeout in seconds. | `120` |
| `limit` | int | Maximum number of input rows to evaluate. | — |
| `skip_on_error` | bool | Drop rows that fail instead of raising. | `false` |
| `litellm_completion_kwargs` | dict | Extra keyword arguments forwarded to `litellm.systemone(...)` (such as `api_base`, `api_key`, or `extra_headers`). | `{}` |

## Providers & LiteLLM Gateway

`decide` uses `litellm.systemone()` (requires `litellm>=1.112.0`), so any decision provider supported by LiteLLM works out of the box:

- **TypeSafe Jev**: `model: typesafe/jev-latest` (or pinned `typesafe/jev-1.14.0`) with `TYPESAFE_API_KEY`.
- **OpenAI Decisions**: `model: openai/gpt-6-luna` with `OPENAI_API_KEY`.
- **LiteLLM Proxy**: `model: litellm_proxy/<deployment>` with `LITELLM_PROXY_API_BASE` and `LITELLM_PROXY_API_KEY` (or `default_lm_api_base`).
- **Self-hosted**: vLLM (`vllm/...`), Laya (`laya/...`), Bespoke Nimble (`bespoke/...`).

## Plan Rewrites

`decide` declares static plan traits (`ONE_TO_ONE`, row-local, order-preserving, and static `fields_read` / `fields_written`), so DocETL's [plan rewriter](../optimization/plan-rewrites.md) can push independent filters below `decide` automatically.
