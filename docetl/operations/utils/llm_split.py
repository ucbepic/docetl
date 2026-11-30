"""Forward-only topic boundary matching and window traversal."""

import itertools
import logging
import re
from bisect import bisect_right

from rapidfuzz.fuzz import partial_ratio_alignment

logger = logging.getLogger(__name__)

# Option -> (default, minimum). Shared by scan_document and the operation's validator.
LLM_SPLIT_OPTIONS = {
    "window_tokens": (4000, 1),
    "overlap_tokens": (200, 0),
    "max_chunk_tokens": (6000, 1),
    "max_calls_per_doc": (50, 1),
    "min_chunk_chars": (1, 1),
}


def option(kwargs, key):
    """Return kwargs[key], falling back to the option's default."""
    return kwargs.get(key, LLM_SPLIT_OPTIONS[key][0])


def _normalise(text):
    chars, indices = [], []
    for i, char in enumerate(text):
        if char.isspace():
            if chars and chars[-1] == " ":
                continue
            char = " "
        for folded in char.casefold():
            chars.append(folded)
            indices.append(i)
    return "".join(chars), indices


def locate_phrase(text, phrase, start, end):
    """Return a boundary in [start, end), or None when no match is confident."""
    if not isinstance(phrase, str) or not phrase.strip():
        return None
    fragment = text[start:end]
    position = fragment.find(phrase)
    if position < 0:
        normalised, indices = _normalise(fragment)
        needle = _normalise(phrase)[0].strip()
        position = normalised.find(needle)
        if position < 0:
            match = partial_ratio_alignment(needle, normalised, score_cutoff=90)
            if match is None or match.src_end - match.src_start < len(needle) * 0.9:
                return None
            position = match.dest_start
        position = indices[position]
    position += start
    while position > start and not text[position - 1].isspace():
        position -= 1
    return position


def token_chunk_offsets(text, encoder, limit):
    """Return character offsets where each `limit`-token piece after the first starts."""
    tokens = encoder.encode(text)
    if len(tokens) <= limit:
        return []
    _, positions = encoder.decode_with_offsets(tokens)
    return positions[limit::limit]


def scan_document(text, call_fn, cfg):
    """Return character offsets (including endpoints) and traversal statistics.

    cfg holds the tiktoken encoder plus the options in LLM_SPLIT_OPTIONS.
    cursor_marker is a character index in the window.
    """
    stats = {"calls": 0, "dropped_phrases": 0, "fallback_splits": 0}
    if not text:
        return [0, 0], stats
    encoder = cfg["encoder"]
    tokens = encoder.encode(text)
    _, positions = encoder.decode_with_offsets(tokens)
    positions.append(len(text))
    window = option(cfg, "window_tokens")
    overlap = option(cfg, "overlap_tokens")
    max_calls = option(cfg, "max_calls_per_doc")
    min_chunk = option(cfg, "min_chunk_chars")
    cursor, notes, boundaries = 0, "", [0]
    while cursor < len(text) and stats["calls"] < max_calls:
        token = bisect_right(positions, cursor) - 1
        start = positions[max(0, token - overlap)]
        end = positions[min(len(tokens), token + window)]
        stats["calls"] += 1
        output = call_fn(text[start:end], notes, cursor - start)
        if not (
            isinstance(output, dict)
            and isinstance(output.get("split_phrases"), list)
            and all(isinstance(p, str) for p in output["split_phrases"])
            and isinstance(output.get("notes"), str)
        ):
            logger.warning("Malformed split output at character %s", cursor)
            output = {"split_phrases": [], "notes": notes}
        notes = output["notes"]
        previous = cursor
        for phrase in output["split_phrases"]:
            offset = locate_phrase(text, phrase, previous + (previous > cursor), end)
            if offset is None or offset <= cursor + min_chunk or offset <= previous:
                stats["dropped_phrases"] += 1
                continue
            boundaries.append(offset)
            previous = offset
        if previous > cursor:
            cursor = previous
        elif end == len(text):
            cursor = end
        else:
            target = positions[min(len(tokens), token + window - overlap)]
            stops = list(re.finditer(r"\n|[.!?](?=\s)", text[cursor:target]))
            cursor = max(cursor + 1, cursor + stops[-1].end() if stops else target)
    # The final interval also covers any remainder after the call cap.
    boundaries.append(len(text))
    offsets = [0]
    limit = option(cfg, "max_chunk_tokens")
    for start, end in itertools.pairwise(boundaries):
        for relative in token_chunk_offsets(text[start:end], encoder, limit):
            offset = start + relative
            if offsets[-1] < offset < end:
                offsets.append(offset)
                stats["fallback_splits"] += 1
        offsets.append(end)
    return offsets, stats
