"""Shared plumbing for running a model cascade inside an operator.

The statistical engine lives in ``cascade.py``; this module provides the
operator-facing pieces reused by filter / map / resolve / equijoin:

- :class:`CascadeConfig` -- the opt-in ``cascade:`` config block.
- :class:`CascadeMixin` -- builds the proxy/oracle adapters around an
  operator's prompt, runs the engine, and accumulates cost.

An operator supplies only: how to enumerate items, how to render an item's
prompt, the candidate label set, and an oracle callable. The guarantee default
is operator-dependent (filter->recall, map->accuracy,
resolve/equijoin->precision) and is passed in at call time. Binary predictions
support the accuracy, precision and recall guarantees via BARGAIN; map with an
enum output has no positive class and supports accuracy only.
"""

import asyncio
import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Optional

from litellm.utils import ModelResponse
from pydantic import BaseModel, Field, model_validator

from docetl.operations.utils.api import (
    DEFAULT_DECISION_NOUL_INSTRUCTIONS,
    OutputMode,
    decision_noul_options,
    endpoint_kwargs,
    is_decision_model,
)
from docetl.operations.utils.cache import cache
from docetl.operations.utils.validation import lookup_field_strict
from docetl.progress.tracker import active_tracker

if TYPE_CHECKING:
    from docetl.operations.utils.progress import RichLoopBar

_GUARANTEES = ("accuracy", "precision", "recall", "precision+recall")
_PROXY_MODES = ("auto", "logprob", "embedding", "decision")

# Default guarantee when the cascade block omits ``guarantee`` (per operator).
CASCADE_DEFAULT_GUARANTEE: dict[str, str] = {
    "filter": "recall",
    "map": "accuracy",
    "resolve": "precision",
    "equijoin": "precision",
}


def format_cascade_plan_lines(
    cascade: dict[str, Any],
    *,
    op_type: str,
    oracle_model: str,
) -> list[str]:
    """Rich-markup lines for the cascade block in the query-plan panel."""
    cfg = cascade
    guarantee = cfg.get("guarantee") or CASCADE_DEFAULT_GUARANTEE.get(op_type, "recall")
    target = cfg["target"]
    delta = cfg.get("delta", 0.05)
    budget = cfg.get("label_budget", 400)
    if guarantee in ("recall", "precision"):
        oracle_hint = f"≤{budget} oracle labels"
    elif guarantee == "precision+recall":
        oracle_hint = "adaptive oracle labels"
    else:
        oracle_hint = "escalated items"
    return [
        "[bold magenta]Cascade[/bold magenta]",
        f"  [dim]proxy[/dim]     [cyan]{cfg['proxy_model']}[/cyan]  [dim]· all items[/dim]",
        f"  [dim]oracle[/dim]    [cyan]{oracle_model}[/cyan]  [dim]· {oracle_hint}[/dim]",
        (
            f"  [dim]guarantee[/dim] [yellow]{guarantee}[/yellow] "
            f"[dim]≥[/dim][yellow]{target:.0%}[/yellow]  [dim]δ={delta}[/dim]"
        ),
    ]


def cascade_oracle_model(
    config: dict[str, Any], default: str | None = None
) -> str | None:
    """The model a cascade escalates to: comparison_model (resolve/equijoin)
    first, then model, then the pipeline default. Single source of truth —
    the runtime report, the token table, and the query plan all use this."""
    return config.get("comparison_model") or config.get("model") or default


def _is_embedding_model(model: str) -> bool:
    """Whether *model* names an embedding model (per litellm's registry).

    Used to pick the cascade proxy implementation: embedding models get a
    fitted logistic-regression scorer, chat models get single-token logprob
    classification. Unknown models default to the chat path.
    """
    try:
        import litellm

        return litellm.get_model_info(model).get("mode") == "embedding"
    except Exception:
        return False


def _resolve_proxy_mode(cfg: dict[str, Any]) -> str:
    """Resolve which proxy backend to use: ``embedding``, ``decision``, or ``logprob``."""
    mode = cfg.get("proxy_mode")
    if mode and mode != "auto":
        return str(mode)
    proxy_model = cfg["proxy_model"]
    if _is_embedding_model(proxy_model):
        return "embedding"
    if is_decision_model(proxy_model):
        return "decision"
    return "logprob"


def _extract_decision_state(
    item: Any,
    msgs: list[dict[str, str]],
    state_keys: list[str] | None,
) -> Any:
    """Build the ``state`` payload for a decision-model proxy call.

    When ``state_keys`` is omitted, passes the rendered prompt text as ``state``
    (zero-config default). When ``state_keys`` is provided, extracts those keys
    from the record (or from each side of a pair tuple) so raw structured state
    is cleanly separated from ``proxy_instructions``.

    A key that cannot be resolved raises ``ValueError`` instead of being sent
    as a null (or dropped), so a misspelled key cannot make the proxy score
    an empty state. For a pair, the two sides may have different schemas, so
    a key only has to resolve on one side and is omitted from the other.
    """
    if not state_keys:
        return "\n".join(m.get("content", "") for m in msgs)

    def _pick(rec: Any) -> tuple[Any, set[str]]:
        if not isinstance(rec, dict):
            return rec, set(state_keys)
        out = {}
        for k in state_keys:
            try:
                out[k] = lookup_field_strict(rec, k)
            except KeyError:
                pass
        return out, set(out)

    if isinstance(item, tuple) and len(item) == 2:
        left, left_found = _pick(item[0])
        right, right_found = _pick(item[1])
        state: Any = {"left": left, "right": right}
        found = left_found | right_found
        where = "either record of the pair"
    else:
        state, found = _pick(item)
        where = "the input row"
    missing = [k for k in state_keys if k not in found]
    if missing:
        raise ValueError(
            f"cascade.state_keys {missing!r} could not be resolved in {where}"
        )
    return state


def _build_score_hist(scores: list[float], n_bins: int = 20) -> list[int]:
    """Bucket proxy confidence scores into a fixed-width histogram."""
    hist = [0] * n_bins
    for s in scores:
        b = min(int(s * n_bins), n_bins - 1)
        hist[b] += 1
    return hist


def describe_cascade_stats(info: dict) -> dict[str, str]:
    """Produce human-readable description strings from a cascade info dict.

    Returns a dict with keys:
        oracle_desc:     what the oracle did ("15 sampled for calibration (budget 300)")
        threshold_desc:  threshold line ("0.847 proxy confidence" or "n/a — proxy not confident enough")
        result_desc:     result/escalation line ("450 proxy-accepted + 50 calibration samples → 500 items")

    Both the Rich console log (_report_cascade) and the TUI detail pane
    (_render_cascade_info) use this so the wording stays in sync.
    """
    guarantee = info.get("guarantee", "")
    is_calibrated = guarantee in ("precision", "recall", "precision+recall")
    oracle_calls = info.get("oracle_calls", 0)
    n_items = info.get("n_items", 0)
    served_by_proxy = info.get("served_by_proxy", n_items - oracle_calls)
    budget = info.get("label_budget", "?")
    threshold = info.get("threshold")

    # Oracle description
    if is_calibrated:
        oracle_desc = f"{oracle_calls} sampled for calibration (budget {budget})"
    else:
        oracle_desc = f"{oracle_calls} escalated"

    # Threshold description
    if threshold is not None and threshold >= 0.01:
        threshold_desc = f"{threshold:.3f} proxy confidence"
    elif is_calibrated:
        threshold_desc = "n/a — proxy not confident enough"
    else:
        threshold_desc = "n/a"

    # Result description
    if is_calibrated:
        result_desc = (
            f"{served_by_proxy} proxy-accepted "
            f"+ {oracle_calls} calibration samples → {n_items} items"
        )
    else:
        esc_rate = info.get("escalation_rate", 0)
        result_desc = (
            f"{esc_rate:.0%} escalation · {served_by_proxy}/{n_items} served by proxy"
        )

    return {
        "oracle_desc": oracle_desc,
        "threshold_desc": threshold_desc,
        "result_desc": result_desc,
    }


class CascadeConfig(BaseModel):
    """Opt-in model-cascade configuration for an operator.

    Runs a cheap ``proxy_model`` on every item, learns a confidence threshold
    on a small oracle-labeled sample, trusts the proxy above it and escalates
    the rest to the operation's existing model (the oracle) -- preserving the
    chosen statistical ``guarantee`` w.p. ``1 - delta``. See
    ``docs/design/model-cascade.md``.

    ``proxy_model`` may be a chat model (scored by single-token logprobs) or
    an embedding model (detected via litellm; scored by a logistic head
    fitted on an oracle-labeled slice of ``label_budget``).

    ``guarantee`` defaults to ``None`` so each operator can apply its own
    natural default when the user omits it.
    """

    proxy_model: str
    guarantee: Optional[str] = None
    target: float = Field(..., gt=0, lt=1)
    delta: float = Field(0.05, gt=0, lt=1)
    label_budget: int = Field(400, gt=0)
    proxy_mode: Optional[str] = None
    proxy_completion_kwargs: dict[str, Any] = Field(default_factory=dict)
    proxy_instructions: Optional[str] = None
    state_keys: Optional[list[str]] = None

    @model_validator(mode="after")
    def _check_guarantee(self):
        if self.guarantee is not None and self.guarantee not in _GUARANTEES:
            raise ValueError(
                f"cascade.guarantee must be one of {_GUARANTEES}; "
                f"got '{self.guarantee}'"
            )
        if self.proxy_mode is not None and self.proxy_mode not in _PROXY_MODES:
            raise ValueError(
                f"cascade.proxy_mode must be one of {_PROXY_MODES}; "
                f"got '{self.proxy_mode}'"
            )
        if (
            self.state_keys is not None
            or self.proxy_instructions is not None
            or bool(self.proxy_completion_kwargs)
        ):
            resolved = _resolve_proxy_mode(
                {"proxy_mode": self.proxy_mode, "proxy_model": self.proxy_model}
            )
            if resolved != "decision":
                # These only feed a decision-model proxy; elsewhere they
                # would be silently ignored.
                raise ValueError(
                    "cascade.state_keys, cascade.proxy_instructions and "
                    "cascade.proxy_completion_kwargs only apply "
                    f"to a decision-model proxy, but '{self.proxy_model}' resolves "
                    f"to proxy_mode '{resolved}'. Set proxy_mode: decision or "
                    "remove them."
                )
        if self.state_keys is not None and not self.state_keys:
            raise ValueError("cascade.state_keys cannot be empty when specified")
        if self.state_keys and not (
            self.proxy_instructions and self.proxy_instructions.strip()
        ):
            # state_keys replaces the rendered prompt with raw fields, so the
            # criterion must come from proxy_instructions or the proxy would
            # score an unrelated generic question.
            raise ValueError(
                "cascade.state_keys requires cascade.proxy_instructions: with "
                "state_keys the proxy sees only the raw fields, not the "
                "operation prompt, so the question must be given explicitly."
            )
        return self


class _CascadeProgress:
    """Proxy/oracle phase progress for model cascades.

    Each dot in the TUI grid = one input item. The proxy phase fills dots
    as responses arrive (one tick per item scored). When the oracle phase
    starts, the phase label changes but the grid keeps its state — oracle
    calls don't reset the grid. The console path uses separate tqdm bars
    for proxy and oracle since tqdm doesn't support label changes cleanly.
    """

    def __init__(
        self,
        console,
        *,
        n_items: int,
        proxy_model: str,
        oracle_model: str,
        label_budget: int,
        guarantee: str,
        status=None,
        proxy_scores: list[float] | None = None,
    ) -> None:
        import threading

        self._lock = threading.Lock()
        self.console = console
        self.n_items = n_items
        self.proxy_model = proxy_model
        self.oracle_model = oracle_model
        self.label_budget = label_budget
        self.guarantee = guarantee
        self._status = status
        self._proxy_scores = proxy_scores
        self._bar: RichLoopBar | None = None
        self._oracle_started = False
        self._proxy_ticks = 0
        self._tracker = active_tracker()
        if self._tracker is None and self._status is not None:
            self._status.stop()
        self._start_proxy()

    def _start_proxy(self) -> None:
        label = f"proxy ({self.proxy_model})"
        if self._tracker is not None:
            self._tracker.set_phase(self.n_items, label=label)
        else:
            from docetl.operations.utils.progress import RichLoopBar

            self._bar = RichLoopBar(
                total=self.n_items,
                desc=f"Cascade {label}",
                console=self.console,
                leave=False,
            )
            self._bar.__enter__()

    def tick_proxy(self) -> None:
        """Advance the grid by one item as a proxy response arrives."""
        with self._lock:
            if self._oracle_started:
                return
            self._proxy_ticks += 1
            if self._proxy_ticks <= self.n_items:
                self._tick()

    def tick_oracle(self) -> None:
        """Signal an oracle call.

        On first call, freezes the grid (dots stay green from proxy) and
        starts a new phase for the ops-list progress counter. Each
        subsequent call advances the oracle progress.
        """
        with self._lock:
            if not self._oracle_started:
                self._oracle_started = True
                label = f"oracle ({self.oracle_model})"
                oracle_total = self.n_items
                if self.guarantee != "accuracy":
                    oracle_total = min(oracle_total, self.label_budget)
                if self._tracker is not None:
                    self._tracker.freeze_grid()
                    info = {
                        "proxy_model": self.proxy_model,
                        "oracle_model": self.oracle_model,
                        "proxy_calls": self._proxy_ticks,
                        "label_budget": self.label_budget,
                        "guarantee": self.guarantee,
                    }
                    if self._proxy_scores:
                        info["score_hist"] = _build_score_hist(self._proxy_scores)
                        info["item_proxy_scores"] = list(self._proxy_scores)
                    self._tracker.set_cascade_info(info)
                    self._tracker.set_phase(oracle_total, label=label)
                else:
                    self._close_bar()
                    from docetl.operations.utils.progress import RichLoopBar

                    self._bar = RichLoopBar(
                        total=oracle_total,
                        desc=f"Cascade {label}",
                        console=self.console,
                        leave=False,
                    )
                    self._bar.__enter__()
            self._tick()

    def _tick(self) -> None:
        if self._tracker is not None:
            self._tracker.tick()
        elif self._bar is not None:
            self._bar.update()

    def _close_bar(self) -> None:
        if self._bar is not None:
            self._bar.__exit__(None, None, None)
            self._bar = None

    def finish(self) -> None:
        if self._tracker is not None:
            self._tracker.clear_phase()
        self._close_bar()
        if self._tracker is None and self._status is not None:
            self._status.start()


class CascadeMixin:
    """Mixin giving an operation a ``_run_cascade`` helper.

    Relies on attributes provided by ``BaseOperation``: ``self.config``,
    ``self.runner`` (with ``.api``), and ``self.console``.
    """

    config: dict[str, Any]
    runner: Any
    bypass_cache: bool
    num_retries_on_validate_failure: int

    def _oracle_model_name(self) -> str:
        """The oracle model name, checking comparison_model (resolve/equijoin) first."""
        return cascade_oracle_model(self.config, getattr(self, "default_model", "?"))

    def _cascade_cfg(self) -> dict[str, Any]:
        """The cascade block as a plain dict (it may arrive as a dict or a
        validated :class:`CascadeConfig`)."""
        cfg = self.config["cascade"]
        if isinstance(cfg, BaseModel):
            return cfg.model_dump()
        return cfg

    def _cascade_cache_key(
        self,
        items: list,
        proxy_labels: list,
        guarantee: str,
        positive_label: Any,
        negative_label: Any,
    ) -> str:
        """Stable key over op identity + config + dataset signature.

        Calibration (threshold learning) and labeling are deterministic given
        the same operation config and items, so an identical re-run can reuse
        the cached result without re-paying the proxy/oracle calls.
        """
        op_cfg = self.config
        decision_instructions, decision_threshold = decision_noul_options(op_cfg)
        oracle_kwargs = op_cfg.get("litellm_completion_kwargs") or {}
        cascade_cfg = dict(self._cascade_cfg())
        if isinstance(cascade_cfg.get("proxy_completion_kwargs"), dict):
            cascade_cfg["proxy_completion_kwargs"] = {
                k: v
                for k, v in cascade_cfg["proxy_completion_kwargs"].items()
                if k != "api_key"
            }
        default_base = self.runner.config.get("default_lm_api_base")
        material = {
            "v": 1,
            "name": op_cfg.get("name"),
            "cascade": cascade_cfg,
            "guarantee": guarantee,
            "labels": [str(x) for x in proxy_labels],
            "positive": str(positive_label),
            "negative": str(negative_label),
            "prompt": op_cfg.get("prompt"),
            "comparison_prompt": op_cfg.get("comparison_prompt"),
            "model": op_cfg.get("model"),
            "comparison_model": op_cfg.get("comparison_model"),
            "oracle_model": self._oracle_model_name(),
            "oracle_endpoint": endpoint_kwargs(
                self._oracle_model_name(), oracle_kwargs, default_base
            ),
            "proxy_endpoint": endpoint_kwargs(
                cascade_cfg["proxy_model"],
                cascade_cfg.get("proxy_completion_kwargs") or {},
                default_base,
            ),
            "decision_model": op_cfg.get("decision_model"),
            "decision_threshold": decision_threshold,
            "decision_instructions": decision_instructions,
            "output": op_cfg.get("output"),
            "items": items,
        }
        blob = json.dumps(material, sort_keys=True, default=str)
        return "cascade:" + hashlib.sha256(blob.encode()).hexdigest()

    def _report_cascade(
        self,
        op_label: str,
        stats,
        cost: float,
        cached_hit: bool,
        *,
        proxy_cost: float = 0.0,
        oracle_cost: float = 0.0,
        proxy_scores: list[float] | None = None,
        escalated: list[bool] | None = None,
        proxy_labels: list | None = None,
        is_binary: bool = True,
    ) -> None:
        """Log a cost/escalation summary and stash stats for programmatic use."""
        self.cascade_stats = stats
        served_by_proxy = stats.n_items - stats.oracle_calls
        tag = " [dim](cached)[/dim]" if cached_hit else ""

        cfg = self._cascade_cfg()
        proxy_model = cfg["proxy_model"]
        oracle_model = self._oracle_model_name()

        score_hist = _build_score_hist(proxy_scores) if proxy_scores else None

        tracker = active_tracker()
        if tracker is not None:
            info = {
                "proxy_model": proxy_model,
                "oracle_model": oracle_model,
                "guarantee": stats.guarantee,
                "target": stats.target,
                "delta": stats.delta,
                "label_budget": stats.label_budget,
                "proxy_calls": stats.proxy_calls,
                "oracle_calls": stats.oracle_calls,
                "escalation_rate": stats.escalation_rate,
                "served_by_proxy": served_by_proxy,
                "proxy_cost": proxy_cost,
                "oracle_cost": oracle_cost,
                "threshold": stats.threshold,
                "score_hist": score_hist,
                "cached": cached_hit,
            }
            if escalated is not None:
                info["item_escalated"] = escalated
            if proxy_scores is not None:
                info["item_proxy_scores"] = proxy_scores
            if proxy_labels is not None:
                info["item_proxy_labels"] = proxy_labels
            info["is_binary"] = is_binary
            tracker.set_cascade_info(info)

        name = self.config.get("name", "?")
        target_pct = f"{stats.target:.0%}"

        descs = describe_cascade_stats(
            {
                "guarantee": stats.guarantee,
                "oracle_calls": stats.oracle_calls,
                "n_items": stats.n_items,
                "served_by_proxy": served_by_proxy,
                "label_budget": stats.label_budget,
                "threshold": stats.threshold,
                "escalation_rate": stats.escalation_rate,
            }
        )

        lines = [
            f"[bold magenta]Cascade[/bold magenta] {op_label} "
            f"[bold]'{name}'[/bold]{tag}",
        ]
        lines.append(
            f"           [dim]proxy[/dim]     [cyan]{proxy_model}[/cyan] "
            f"· {stats.proxy_calls} scored · [green]${proxy_cost:.4f}[/green]"
        )
        lines.append(
            f"           [dim]oracle[/dim]    [cyan]{oracle_model}[/cyan] "
            f"· {descs['oracle_desc']} · [green]${oracle_cost:.4f}[/green]"
        )
        lines.append(
            f"           [dim]guarantee[/dim] [yellow]{stats.guarantee} "
            f"≥ {target_pct}[/yellow]  [dim]δ={stats.delta}[/dim]"
        )
        lines.append(
            f"           [dim]threshold[/dim] [yellow]{descs['threshold_desc']}[/yellow]"
            if descs["threshold_desc"] != "n/a" and "n/a" not in descs["threshold_desc"]
            else f"           [dim]threshold[/dim] [dim]{descs['threshold_desc']}[/dim]"
        )
        is_calibrated = stats.guarantee in ("precision", "recall")
        if is_calibrated:
            lines.append(f"           [dim]result[/dim]   {descs['result_desc']}")
        else:
            lines.append(f"           [dim]escalation[/dim] {descs['result_desc']}")
        lines.append(f"           [dim]total cost[/dim] [green]${cost:.4f}[/green]")
        self.console.log("\n".join(lines))

        if stats.escalation_rate >= 0.95 and stats.n_items > 10:
            if is_calibrated:
                self.console.log(
                    f"           [bold yellow]⚠ calibration used {stats.oracle_calls} "
                    f"of {stats.label_budget} budget — threshold may be unreliable"
                    f"[/bold yellow]"
                )
            else:
                self.console.log(
                    f"           [bold yellow]⚠ escalated "
                    f"{stats.escalation_rate:.0%} of items to oracle — "
                    f"proxy saved almost no cost[/bold yellow]"
                )

    def _finish_cascade(
        self,
        *,
        key: str,
        op_label: str,
        result,
        proxy_cost: float,
        oracle_cost: float,
        proxy_scores: "list[float] | None" = None,
        proxy_labels: "list | None" = None,
        is_binary: bool = True,
    ) -> "tuple[Any, float]":
        """Report a finished cascade and persist it — the one place that
        knows the cache-tuple shape."""
        total = proxy_cost + oracle_cost
        self._report_cascade(
            op_label,
            result.stats,
            total,
            False,
            proxy_cost=proxy_cost,
            oracle_cost=oracle_cost,
            proxy_scores=proxy_scores,
            escalated=result.escalated,
            proxy_labels=proxy_labels,
            is_binary=is_binary,
        )
        with cache as c:
            c.set(
                key,
                (
                    result,
                    total,
                    proxy_cost,
                    oracle_cost,
                    proxy_scores,
                    proxy_labels,
                    is_binary,
                ),
            )
        return result, total

    def _call_oracle(
        self,
        op_type: str,
        model: str,
        messages: list[dict[str, str]],
        is_valid: Callable[[dict[str, Any]], bool] | None = None,
    ) -> "tuple[dict[str, Any], float]":
        """The operation's own full-quality call for one item, as
        ``(parsed output, cost)``. An output that is not valid is asked for again
        ``num_retries_on_validate_failure`` times."""
        if self.runner.is_cancelled:
            raise asyncio.CancelledError("Operation was cancelled")
        output = self.config["output"]

        def parse(response: Any) -> dict[str, Any]:
            if isinstance(response, ModelResponse):
                response = self.runner.api.parse_llm_response(
                    response,
                    schema=output["schema"],
                    use_structured_output=output.get("mode")
                    == OutputMode.STRUCTURED_OUTPUT.value,
                )[0]
            if response is None:
                raise ValueError(f"The cascade oracle {model} did not answer in time")
            return dict(response)

        def validation_fn(response: Any) -> "tuple[dict[str, Any], bool]":
            parsed = parse(response)
            return parsed, is_valid is None or is_valid(parsed)

        llm_result = self.runner.api.call_llm(
            model,
            op_type,
            messages,
            output["schema"],
            timeout_seconds=self.config.get("timeout", 120),
            max_retries_per_timeout=self.config.get("max_retries_per_timeout", 2),
            bypass_cache=self.config.get("bypass_cache", self.bypass_cache),
            litellm_completion_kwargs=self.config.get("litellm_completion_kwargs", {}),
            op_config=self.config,
            validation_config=(
                None
                if is_valid is None
                else {
                    "num_retries": self.num_retries_on_validate_failure,
                    "validation_fn": validation_fn,
                }
            ),
        )
        return parse(llm_result.response), llm_result.total_cost

    def _run_cascade(
        self,
        *,
        items: list,
        render_messages: Callable[[Any], list[dict[str, str]]],
        proxy_labels: list,
        oracle_predict: Callable[[Any], "tuple[Any, float]"],
        default_guarantee: str,
        positive_label: Any = True,
        negative_label: Any = False,
        op_label: str = "cascade",
    ) -> "tuple[Any, float]":
        """Run the engine over ``items`` and return ``(CascadeResult, cost)``.

        Caches the result (keyed on op identity + config + dataset signature)
        so identical re-runs skip calibration/labeling. Honors the operation's
        ``bypass_cache``. Args:
            items: opaque items the adapters understand (records or pairs).
            render_messages: item -> chat messages for the proxy.
            proxy_labels: candidate labels rendered as the proxy's menu.
            oracle_predict: item -> ``(label, cost)`` using the operator's
                existing full-quality call.
            default_guarantee: applied when the config omits ``guarantee``.
            positive_label / negative_label: label space for precision/recall.
                ``positive_label=None`` for more than two labels (accuracy only).
            op_label: short string for the summary log line.
        """
        # Imported lazily so numpy is only required when a cascade actually runs.
        from docetl.operations.utils.cascade import CascadeSpec, CategoricalCascade

        cfg = self._cascade_cfg()
        guarantee = cfg.get("guarantee") or default_guarantee

        bypass = self.config.get("bypass_cache", getattr(self, "bypass_cache", False))
        key = self._cascade_cache_key(
            items, proxy_labels, guarantee, positive_label, negative_label
        )
        if not bypass:
            with cache as c:
                cached = c.get(key)
            if cached is not None:
                result, total_cost, pc, oc, pscores, plabels, is_binary = cached
                self._report_cascade(
                    op_label,
                    result.stats,
                    total_cost,
                    True,
                    proxy_cost=pc,
                    oracle_cost=oc,
                    proxy_scores=pscores,
                    escalated=result.escalated,
                    proxy_labels=plabels,
                    is_binary=is_binary,
                )
                return result, total_cost

        spec = CascadeSpec(
            proxy_model=cfg["proxy_model"],
            guarantee=guarantee,
            target=cfg["target"],
            delta=cfg.get("delta", 0.05),
            label_budget=cfg.get("label_budget", 400),
            positive_label=positive_label,
            negative_label=negative_label,
        )
        if guarantee in ("precision", "recall") and spec.label_budget < 50:
            fallback = (
                "keep everything (no filtering)"
                if guarantee == "recall"
                else "return only oracle-confirmed positives (very few results)"
            )
            self.console.log(
                f"[bold yellow]Warning:[/bold yellow] cascade label_budget="
                f"{spec.label_budget} is very small. With fewer than ~50 oracle "
                f"samples the {guarantee} threshold search may not reach "
                f"confidence, causing the cascade to {fallback}. Consider "
                f"label_budget ≥ 100."
            )
        elif (
            guarantee in ("precision", "recall")
            and spec.label_budget < len(items) * 0.05
        ):
            self.console.log(
                f"[bold yellow]Warning:[/bold yellow] cascade label_budget="
                f"{spec.label_budget} is small relative to {len(items)} items "
                f"({spec.label_budget / len(items):.0%}). The {guarantee} "
                f"guarantee may degrade — consider increasing label_budget."
            )

        proxy_mode = _resolve_proxy_mode(cfg)
        if proxy_mode == "embedding":
            return self._run_embedding_binary_cascade(
                items=items,
                render_messages=render_messages,
                spec=spec,
                oracle_predict=oracle_predict,
                key=key,
                op_label=op_label,
            )

        use_decision_proxy = proxy_mode == "decision"
        proxy_instructions = (
            cfg.get("proxy_instructions") or DEFAULT_DECISION_NOUL_INSTRUCTIONS
        )
        proxy_state_keys = cfg.get("state_keys")

        import threading

        cost = {"proxy": 0.0, "oracle": 0.0}
        _lock = threading.Lock()
        proxy_scores_live: list[float] = []
        proxy_labels_live: list = []
        oracle_model = self._oracle_model_name()
        progress = _CascadeProgress(
            self.console,
            n_items=len(items),
            proxy_model=spec.proxy_model,
            oracle_model=oracle_model,
            label_budget=spec.label_budget,
            guarantee=guarantee,
            status=getattr(self, "status", None),
            proxy_scores=proxy_scores_live,
        )
        try:
            _proxy_cache: dict[str, tuple] = {}

            def proxy_predict(item):
                if use_decision_proxy:
                    msgs = [] if proxy_state_keys else render_messages(item)
                    state = _extract_decision_state(item, msgs, proxy_state_keys)
                    cache_key = json.dumps(state, sort_keys=True, default=str)
                else:
                    msgs = render_messages(item)
                    cache_key = msgs[0]["content"] if msgs else ""
                with _lock:
                    cached = _proxy_cache.get(cache_key)
                if cached is not None:
                    return cached
                if use_decision_proxy:
                    lbl, p_pos, c = (
                        self.runner.api.classify_with_decision_model_with_cost(
                            spec.proxy_model,
                            state,
                            instructions=proxy_instructions,
                            positive_label=positive_label,
                            negative_label=negative_label,
                            timeout_seconds=self.config.get("timeout") or 120,
                            bypass_cache=bypass,
                            extra_kwargs=cfg.get("proxy_completion_kwargs", {}),
                        )
                    )
                    prob = p_pos if lbl == positive_label else (1.0 - p_pos)
                else:
                    lbl, prob, c = self.runner.api._classify_with_logprob_with_cost(
                        spec.proxy_model, msgs, proxy_labels
                    )
                    p_pos = prob if positive_label in (None, lbl) else (1.0 - prob)
                with _lock:
                    cost["proxy"] += c
                    proxy_labels_live.append(lbl)
                    proxy_scores_live.append(p_pos)
                    _proxy_cache[cache_key] = (lbl, prob)
                progress.tick_proxy()
                return lbl, prob

            def _oracle(item):
                lbl, c = oracle_predict(item)
                with _lock:
                    cost["oracle"] += c
                progress.tick_oracle()
                return lbl

            cascade = CategoricalCascade(
                spec,
                proxy_predict,
                _oracle,
                max_threads=getattr(self, "max_batch_size", None) or self.max_threads,
            )
            result = cascade.run(items)
        finally:
            progress.finish()

        return self._finish_cascade(
            key=key,
            op_label=op_label,
            result=result,
            proxy_cost=cost["proxy"],
            oracle_cost=cost["oracle"],
            proxy_scores=cascade.proxy_scores,
            proxy_labels=cascade.proxy_labels or proxy_labels_live,
            is_binary=positive_label is not None,
        )

    def _run_embedding_binary_cascade(
        self,
        *,
        items: list,
        render_messages: Callable[[Any], list[dict[str, str]]],
        spec,
        oracle_predict: Callable[[Any], "tuple[Any, float]"],
        key: str,
        op_label: str,
    ) -> "tuple[Any, float]":
        """Cascade with an embedding model + fitted logistic head as the proxy.

        Spends part of ``label_budget`` oracle-labeling a training slice to
        fit the head, scores every item from its embedding, then runs the
        normal threshold search with the remaining budget on disjoint rows
        (so the statistical bounds stay valid). Training rows keep their
        oracle answers in the output. If the training slice comes back
        single-class, the head can't be fit and everything escalates to the
        oracle.
        """
        import threading
        from concurrent.futures import ThreadPoolExecutor

        import numpy as np

        from docetl.operations.utils.cascade import (
            CascadeResult,
            CascadeStats,
            CategoricalCascade,
        )

        # 1. Embed every item (parallel batches; gen_embedding is itself
        # cached and rate-limited; completion_cost returns 0.0 on failure).
        from docetl.utils import completion_cost

        texts = [
            "\n".join(m.get("content", "") for m in render_messages(item))
            for item in items
        ]
        batch_size = 256
        batches = [
            texts[start : start + batch_size]
            for start in range(0, len(texts), batch_size)
        ]

        def _embed(batch: list) -> "tuple[list, float]":
            resp = self.runner.api.gen_embedding(spec.proxy_model, json.dumps(batch))
            data = resp["data"] if isinstance(resp, dict) else resp.data
            vecs = [
                d["embedding"] if isinstance(d, dict) else d.embedding for d in data
            ]
            return vecs, completion_cost(resp)

        vectors: list = []
        embed_cost = 0.0
        with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            for vecs, batch_cost in executor.map(_embed, batches):
                vectors.extend(vecs)
                embed_cost += batch_cost
        X = np.asarray(vectors, dtype=np.float32)

        # 2. Oracle-label a training slice out of the label budget.
        n = len(items)
        train_n = min(max(spec.label_budget // 2, 1), 200, n)
        rng = np.random.default_rng(spec.seed)
        train_idx = sorted(rng.choice(n, size=train_n, replace=False).tolist())
        self.console.log(
            f"[dim]Cascade: embedding proxy ({spec.proxy_model}) — fitting "
            f"logistic head on {train_n} oracle-labeled rows[/dim]"
        )

        idx_by_id = {id(item): i for i, item in enumerate(items)}
        oracle_labels: dict[int, Any] = {}
        oracle_cost = {"total": 0.0}
        _lock = threading.Lock()

        def oracle_mem(item):
            i = idx_by_id[id(item)]
            with _lock:
                if i in oracle_labels:
                    return oracle_labels[i]
            lbl, c = oracle_predict(item)
            with _lock:
                oracle_cost["total"] += c
                oracle_labels[i] = lbl
            return lbl

        with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            list(executor.map(oracle_mem, (items[i] for i in train_idx)))

        y = np.array(
            [1 if oracle_labels[i] == spec.positive_label else 0 for i in train_idx]
        )

        def _all_oracle_fallback(reason: str) -> "tuple[Any, float]":
            self.console.log(
                f"[bold yellow]Cascade:[/bold yellow] {reason} — escalating "
                f"all items to the oracle."
            )
            with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
                labels = list(executor.map(oracle_mem, items))
            result = CascadeResult(
                labels=labels,
                escalated=[True] * n,
                stats=CascadeStats(
                    n_items=n,
                    proxy_calls=n,
                    oracle_calls=n,
                    escalation_rate=1.0,
                    guarantee=spec.guarantee,
                    target=spec.target,
                    delta=spec.delta,
                    label_budget=spec.label_budget,
                ),
                positive_indices=[
                    i for i, lbl in enumerate(labels) if lbl == spec.positive_label
                ],
            )
            return self._finish_cascade(
                key=key,
                op_label=op_label,
                result=result,
                proxy_cost=embed_cost,
                oracle_cost=oracle_cost["total"],
            )

        if y.min() == y.max():
            return _all_oracle_fallback(
                f"all {train_n} training labels came back "
                f"{'positive' if y[0] else 'negative'}; can't fit the proxy head"
            )

        # 3. Fit the head and score everything.
        from sklearn.linear_model import LogisticRegression

        head = LogisticRegression(max_iter=1000, class_weight="balanced")
        head.fit(X[train_idx], y)
        p_pos = head.predict_proba(X)[:, list(head.classes_).index(1)]

        def proxy_predict(item):
            p = float(p_pos[idx_by_id[id(item)]])
            if p >= 0.5:
                return spec.positive_label, p
            return spec.negative_label, 1.0 - p

        # 4. Threshold search with the remaining budget (disjoint labels —
        # training rows are memoized, so re-draws cost nothing).
        remaining = max(spec.label_budget - train_n, 10)
        if spec.guarantee in ("precision", "recall") and remaining < 50:
            self.console.log(
                f"[bold yellow]Warning:[/bold yellow] after spending {train_n} "
                f"labels fitting the embedding proxy, only {remaining} remain "
                f"for the {spec.guarantee} threshold search — likely too few "
                f"to certify a threshold. Embedding proxies need roughly 2x "
                f"the label_budget of an LLM proxy (≥ 100 recommended)."
            )
        engine_spec = replace(spec, label_budget=remaining)
        cascade = CategoricalCascade(
            engine_spec, proxy_predict, oracle_mem, max_threads=self.max_threads
        )
        result = cascade.run(items)

        # 5. Training rows keep their oracle answers.
        positive_set = set(int(i) for i in (result.positive_indices or []))
        for i in train_idx:
            lbl = oracle_labels[i]
            result.labels[i] = lbl
            result.escalated[i] = True
            if lbl == spec.positive_label:
                positive_set.add(i)
            else:
                positive_set.discard(i)
        result.positive_indices = sorted(positive_set)

        scores = [float(p) for p in p_pos]
        return self._finish_cascade(
            key=key,
            op_label=op_label,
            result=result,
            proxy_cost=embed_cost,
            oracle_cost=oracle_cost["total"],
            proxy_scores=scores,
            proxy_labels=[
                spec.positive_label if p >= 0.5 else spec.negative_label for p in scores
            ],
        )
