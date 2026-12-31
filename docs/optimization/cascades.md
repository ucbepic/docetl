# Model Cascades with BARGAIN

Some DocETL operators issue an LLM call whose output is a single **label**:
`filter` (keep/drop), `resolve` / `equijoin` (match/no-match on candidate pairs),
and `map` with one enum output (a category). For these, a cheap "proxy" model is usually right, and only
the hard cases need the expensive "oracle" (the operator's existing `model` or
`comparison_model`).

A **model cascade** runs the proxy on everything, learns a confidence
threshold from a small oracle-labeled sample, trusts the proxy above the
threshold, and escalates the rest — while preserving a **statistical
guarantee** that holds with probability `1 - delta`.

```mermaid
flowchart LR
    A[All items] --> B["Proxy scores<br/>every item"]
    B --> C["BARGAIN learns a<br/>confidence threshold from<br/>≤ label_budget oracle labels"]
    C -->|"confident"| D["Proxy's answer"]
    C -->|"uncertain"| E["Oracle's answer"]
    D --> F["Output:<br/>guarantee ≥ target<br/>w.p. 1 − delta"]
    E --> F
```

The statistical core is **BARGAIN**: Sepanta Zeighami, Shreya Shankar, Aditya
Parameswaran. ["Cut Costs, Not Accuracy: LLM-Powered Data Processing with
Guarantees."](https://arxiv.org/abs/2509.02896) *ACM SIGMOD 2026.*
([code](https://github.com/ucbepic/BARGAIN)) DocETL depends on the BARGAIN
library for threshold learning and guarantee certification, and wraps it with
thin adapters for each operator.

## Enabling a cascade

Add an opt-in `cascade:` block to a supported operator:

=== "YAML"

    ```yaml
    - name: is_relevant
      type: filter
      model: gpt-4o                  # oracle (unchanged)
      prompt: "Is this document about climate policy? {{ input.text }}"
      output: { schema: { keep: "bool" } }
      cascade:
        proxy_model: gpt-4o-mini     # the cheap model
        guarantee: recall            # default for filter
        target: 0.95                 # keep >= 95% of truly-relevant docs
        delta: 0.05                  # guarantee holds w.p. 1 - delta
        label_budget: 300            # max oracle calls to learn the threshold
    ```

=== "Python"

    ```python
    pipeline = pipeline.filter(
        name="is_relevant",
        model="gpt-4o",
        prompt="Is this document about climate policy? {{ input.text }}",
        output={"schema": {"keep": "bool"}},
        cascade={
            "proxy_model": "gpt-4o-mini",
            "guarantee": "recall",
            "target": 0.95,
            "delta": 0.05,
            "label_budget": 300,
        },
    )
    ```

Everything else about the pipeline is unchanged — run it with `docetl run
pipeline.yaml` or `.collect()` as usual.

## Parameters

| Parameter | Type | Description | Default |
|---|---|---|---|
| `proxy_model` | string | The cheap model for the proxy pass (required). A chat model, an embedding model, or a decision model (e.g. `typesafe/jev-latest`) — see below | — |
| `proxy_mode` | string | Override proxy backend detection: `auto`, `logprob`, `embedding`, or `decision`. Use `decision` for custom LiteLLM gateway aliases (e.g. `litellm_proxy/decision/jev`) or dual-mode chat/decision models (e.g. `openai/gpt-6-luna`) | `auto` |
| `proxy_completion_kwargs` | dict | Request options for the decision proxy, such as `api_base`, `api_key`, or `extra_headers`. Put oracle options in the operation’s `litellm_completion_kwargs`. | `{}` |
| `proxy_instructions` | string | Explicit yes/no question sent to a decision-model proxy (required when `state_keys` is set; only valid for decision proxies) | Generic truth check over rendered prompt |
| `state_keys` | list[str] | Row field paths sent as structured `state` to a decision-model proxy instead of the rendered prompt (requires `proxy_instructions`; only valid for decision proxies) | — |
| `guarantee` | string | `accuracy`, `precision`, `recall`, or `precision+recall` (see [Guarantees](#guarantees)) | operator-specific |
| `target` | float | Target value for the guarantee metric, strictly inside `(0, 1)` (required) | — |
| `delta` | float | Failure probability; the guarantee holds with probability `1 - delta` | `0.05` |
| `label_budget` | int | Maximum oracle calls spent learning the confidence threshold (`precision` / `recall` only; `precision+recall` adapts its oracle usage and ignores this) | `400` |

`target` must be strictly between 0 and 1; `target: 1.0` is rejected at
validation. A target of exactly 100% cannot be certified from a finite oracle
sample — use `0.99` instead.

### Embedding models as the proxy

`proxy_model` can be an embedding model (e.g. `text-embedding-3-small`),
detected from litellm's model registry. The cascade then:

- embeds every item (in batches),
- oracle-labels a training sample (half of `label_budget`, at most 200) and
  fits a logistic regression on those embeddings,
- uses the regression's probabilities as the proxy scores,
- runs the threshold search with the remaining budget, on rows disjoint from
  the training sample.

Training rows keep their oracle answers in the output. If all training labels
come back the same class, the regression cannot be fit and every item goes to
the oracle.

=== "YAML"

    ```yaml
    - name: is_relevant
      type: filter
      model: gpt-4o
      prompt: "Is this review about shipping problems? {{ input.text }}"
      output: { schema: { keep: "bool" } }
      cascade:
        proxy_model: text-embedding-3-small
        target: 0.95
        label_budget: 200   # half is used to fit the regression
    ```

=== "Python"

    ```python
    pipeline = pipeline.filter(
        name="is_relevant",
        model="gpt-4o",
        prompt="Is this review about shipping problems? {{ input.text }}",
        output={"schema": {"keep": "bool"}},
        cascade={
            "proxy_model": "text-embedding-3-small",
            "target": 0.95,
            "label_budget": 200,  # half is used to fit the regression
        },
    )
    ```

### Decision models as the proxy

`proxy_model` can also be a **decision / System One model** (such as `typesafe/jev-latest`, `gemini/gemini-decision-1`, or `openai/gpt-6-luna` / a LiteLLM proxy alias with `proxy_mode: decision`). Decision-only providers are auto-detected; dual-mode models registered as chat models in LiteLLM (such as `openai/gpt-6-luna`) and custom gateway aliases require `proxy_mode: decision`. Decision models return calibrated `noul` probabilities directly via `litellm.systemone()`, avoiding provider `logprobs` restrictions and producing well-calibrated scores for BARGAIN's threshold search.

By default, the rendered operation prompt is passed as `state`. For cleaner separation, set `state_keys` and `proxy_instructions` so raw document fields go into `state` and the criterion goes into `instructions`:

=== "YAML"

    ```yaml
    - name: is_relevant
      type: filter
      model: gpt-4o
      prompt: "Is this ticket about billing or refunds?\nSubject: {{ input.subject }}\nBody: {{ input.body }}"
      output: { schema: { keep: "bool" } }
      cascade:
        proxy_model: typesafe/jev-latest
        proxy_instructions: "Is this ticket about billing or refunds?"
        state_keys: [subject, body]
        guarantee: recall
        target: 0.95
    ```

=== "Python"

    ```python
    pipeline = pipeline.filter(
        name="is_relevant",
        model="gpt-4o",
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

## Guarantees

| Guarantee | What it means | Best for | BARGAIN procedure |
|---|---|---|---|
| `accuracy` | Output matches the oracle on ≥ `target` fraction of items | `map` with an enum; any binary operator | BARGAIN_A |
| `precision` | Of items returned positive, ≥ `target` are truly positive | `resolve` / `equijoin` (don't over-merge) | BARGAIN_P |
| `recall` | Of truly-positive items, ≥ `target` are returned | `filter` (don't drop relevant docs) | BARGAIN_R |
| `precision+recall` | Both precision and recall ≥ `target`, jointly | When neither error direction is acceptable | BARGAIN_PR |

### Guaranteeing both at once

`guarantee: precision+recall` enforces both metrics at `target`
simultaneously. It learns two thresholds — items above the precision
threshold take the proxy's positive answer, items below the recall threshold
take the proxy's negative answer, and the oracle labels the band in between.
Oracle usage adapts to how well the proxy separates the data (`label_budget`
is ignored).

=== "YAML"

    ```yaml
    - name: is_relevant
      type: filter
      model: gpt-4o
      prompt: "Is this document about climate policy? {{ input.text }}"
      output: { schema: { keep: "bool" } }
      cascade:
        proxy_model: gpt-4o-mini
        guarantee: precision+recall
        target: 0.9     # precision >= 0.9 AND recall >= 0.9, w.p. 1 - delta
    ```

=== "Python"

    ```python
    pipeline = pipeline.filter(
        name="is_relevant",
        model="gpt-4o",
        prompt="Is this document about climate policy? {{ input.text }}",
        output={"schema": {"keep": "bool"}},
        cascade={
            "proxy_model": "gpt-4o-mini",
            "guarantee": "precision+recall",
            "target": 0.9,  # precision >= 0.9 AND recall >= 0.9, w.p. 1 - delta
        },
    )
    ```

When `guarantee` is omitted, the operator's natural default applies:
`filter` → `recall`, `map` → `accuracy`, `resolve` / `equijoin` → `precision`. Quality is always
measured against the oracle's answers, treated as ground truth.

If the oracle sample is too small to certify the `target` at the chosen
`delta`, the engine errs toward the guarantee — escalating or keeping more
items — rather than silently violating it. Give `label_budget` enough room
for a meaningful sample on small datasets.

### resolve / equijoin

For pair operators, the cascade runs over the candidate pairs produced by
**existing blocking**: proxy on all pairs, oracle on a calibrated subset.
Matched pairs feed the existing clustering (resolve) / join (equijoin)
unchanged.

=== "YAML"

    ```yaml
    - name: dedupe
      type: resolve
      comparison_model: gpt-4o
      comparison_prompt: "Are these the same entity? {{ input1.name }} / {{ input2.name }}"
      blocking_threshold: 0.8
      cascade: { proxy_model: gpt-4o-mini, target: 0.9 }    # guarantee=precision
    ```

=== "Python"

    ```python
    pipeline = pipeline.resolve(
        name="dedupe",
        comparison_model="gpt-4o",
        comparison_prompt="Are these the same entity? {{ input1.name }} / {{ input2.name }}",
        blocking_threshold=0.8,
        cascade={"proxy_model": "gpt-4o-mini", "target": 0.9},  # guarantee=precision
    )
    ```

### map with an enum output

A map whose output schema is exactly one `enum[...]` can run as a cascade. The
proxy picks one label from the menu, and BARGAIN learns how confident it must be.
Every row is kept and gets a label.

=== "YAML"

    ```yaml
    - name: triage
      type: map
      model: gpt-4o
      prompt: "What is this support ticket about? {{ input.text }}"
      output: { schema: { topic: "enum[billing, bug, feature request, other]" } }
      cascade: { proxy_model: gpt-4o-mini, target: 0.95 }    # guarantee=accuracy
    ```

=== "Python"

    ```python
    pipeline = pipeline.map(
        name="triage",
        model="gpt-4o",
        prompt="What is this support ticket about? {{ input.text }}",
        output={"schema": {"topic": "enum[billing, bug, feature request, other]"}},
        cascade={"proxy_model": "gpt-4o-mini", "target": 0.95},  # guarantee=accuracy
    )
    ```

- `accuracy` is the only guarantee: precision and recall need a positive class. It
  covers all rows together, so a rare label can do worse than `target`.
- The enum needs 2 to 9 labels, because the proxy answers with a single digit.
- The proxy must be a chat model. The embedding and decision proxies answer yes/no
  questions only.
- `label_budget` does not apply. As many rows go to the oracle as the target needs.
- If the oracle answers with something outside the enum, it is asked again
  `num_retries_on_validate_failure` times. Then the run stops, because the guarantee
  needs a label for every row. An oracle call that times out stops the run, too.
- Options that the cascade path does not honor are rejected at config validation:
  `agent`, `batch_prompt`, `calibrate`, `enable_observability`,
  `flush_partial_results`, `gleaning`, `manually_fix_errors`, `optimize`, `output.n`, `pdf_url_key`, `retriever`, `skip_on_error` and `validate`.

## Reading the output

While the operator runs, the cascade logs what it did:

```text
Cascade filter 'is_relevant'
           proxy     gpt-4o-mini · 1000 scored · $0.0200
           oracle    gpt-4o · 137 sampled for calibration (budget 300) · $0.4000
           guarantee recall ≥ 95%  δ=0.05
           threshold 0.847 proxy confidence
           result    863 proxy-accepted + 137 calibration samples → 1000 items
           total cost $0.4200
```

All 1000 items were proxy-scored; 137 oracle calls learned the threshold, and
the remaining 863 were decided by the proxy alone — versus 1000 oracle calls
without the cascade. The same numbers are available programmatically as
`op.cascade_stats` (`n_items`, `proxy_calls`, `oracle_calls`,
`escalation_rate`, `guarantee`, `target`, `delta`).

Results are cached, keyed on the operation's config and a signature of the
input items: an identical re-run replays the recorded result without new
model calls. Set `bypass_cache: true` to force recomputation.

## Limitations

- **One label per item** — `filter`, `resolve`, `equijoin`, and `map` with a single
  enum output. A map with other outputs is not supported.
- Chat-model proxies score via **single-token logprobs**, so the provider
  must return logprobs (a clear error is raised otherwise). Embedding-model
  proxies don't have this requirement.
- Retrieval context and PDF inputs are not wired into the cascade path;
  combining `cascade` with a `retriever` or `pdf_url_key` is **rejected at
  config validation** rather than silently dropping context.
