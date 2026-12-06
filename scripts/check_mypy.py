"""Run mypy against docetl/ and enforce a per-file error-count baseline ratchet.

This prevents mypy from silently breaking (e.g., fatal/config errors or duplicate
module collisions) and ensures type errors never grow:
- Any mypy fatal/config error (exit code not in {0, 1} or unnumbered/blocking error) fails.
- Any file not in the baseline (currently clean files and newly added files) must have 0 errors.
- Any file in the baseline cannot exceed its recorded error count.

Run `uv run python scripts/check_mypy.py --update` after fixing type errors to
ratchet the baseline down.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_PATH = REPO_ROOT / "mypy-baseline.json"

LINE_ERROR_RE = re.compile(r"^(?P<path>[^:\n]+):\d+:(?:\d+:)? error: ")
FATAL_ERROR_RE = re.compile(r"^(?:[^:\n]+: )?error: ")


@dataclass(frozen=True)
class MypyParseResult:
    errors_by_file: dict[str, list[str]]
    fatal_errors: list[str]

    @property
    def counts(self) -> dict[str, int]:
        return {
            path: len(lines)
            for path, lines in sorted(self.errors_by_file.items())
            if lines
        }


def parse_mypy_output(output: str) -> MypyParseResult:
    """Parse mypy stdout/stderr into per-file line errors and fatal/blocking errors."""
    errors_by_file: dict[str, list[str]] = defaultdict(list)
    fatal_errors: list[str] = []

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "errors prevented further checking" in line:
            fatal_errors.append(line)
            continue
        match = LINE_ERROR_RE.match(line)
        if match:
            normalized_path = Path(match.group("path")).as_posix()
            errors_by_file[normalized_path].append(line)
            continue
        if FATAL_ERROR_RE.match(line):
            fatal_errors.append(line)

    return MypyParseResult(
        errors_by_file=dict(errors_by_file),
        fatal_errors=fatal_errors,
    )


def evaluate_ratchet(
    returncode: int,
    output: str,
    baseline: dict[str, int],
) -> tuple[bool, list[str]]:
    """Evaluate mypy output against a per-file error count baseline.

    Returns (passed, messages).
    """
    parsed = parse_mypy_output(output)
    messages: list[str] = []

    if returncode not in (0, 1) or parsed.fatal_errors:
        messages.append(
            f"mypy aborted with a fatal or configuration error (exit code {returncode}):"
        )
        if parsed.fatal_errors:
            messages.extend(f"  {err}" for err in parsed.fatal_errors)
        elif output.strip():
            messages.extend(f"  {line}" for line in output.strip().splitlines())
        return False, messages

    regressions: list[tuple[str, int, int]] = []
    for path, count in parsed.counts.items():
        allowed = baseline.get(path, 0)
        if count > allowed:
            regressions.append((path, allowed, count))

    if regressions:
        messages.append("mypy baseline ratchet failed — new type errors detected:")
        for path, allowed, count in regressions:
            status = "clean/new file" if allowed == 0 else f"baseline {allowed}"
            messages.append(f"\n  {path}: {count} error(s) ({status})")
            for err in parsed.errors_by_file[path]:
                messages.append(f"    {err}")
        return False, messages

    improvements: list[tuple[str, int, int]] = []
    for path, allowed in sorted(baseline.items()):
        current = parsed.counts.get(path, 0)
        if current < allowed:
            improvements.append((path, allowed, current))

    total_current = sum(parsed.counts.values())
    total_baseline = sum(baseline.values())
    messages.append(
        f"mypy ratchet passed ({total_current} errors across {len(parsed.counts)} "
        f"baselined files; baseline ceiling {total_baseline})."
    )
    if improvements:
        delta = sum(allowed - current for _, allowed, current in improvements)
        messages.append(
            f"Note: {delta} error(s) fixed across {len(improvements)} file(s). "
            "Run `uv run python scripts/check_mypy.py --update` to lower the baseline."
        )
    return True, messages


def run_mypy(config_file: Path | None = None) -> tuple[int, str]:
    cmd = [sys.executable, "-m", "mypy", "--no-error-summary"]
    if config_file is not None:
        cmd.extend(["--config-file", str(config_file)])
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout
    if proc.stderr:
        combined = f"{combined}\n{proc.stderr}" if combined else proc.stderr
    return proc.returncode, combined


def load_baseline(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, int) and v > 0 for k, v in data.items()
    ):
        raise ValueError(
            f"Invalid mypy baseline format in {path}: expected mapping of path -> positive int"
        )
    return data


def save_baseline(path: Path, counts: dict[str, int]) -> None:
    sorted_counts = {k: counts[k] for k in sorted(counts) if counts[k] > 0}
    with path.open("w", encoding="utf-8") as f:
        json.dump(sorted_counts, f, indent=2)
        f.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run mypy and enforce the per-file error count baseline."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Path to the JSON baseline file (default: mypy-baseline.json).",
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        default=None,
        help="Optional mypy config file override.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Regenerate the baseline file from the current mypy run.",
    )
    args = parser.parse_args(argv)

    returncode, output = run_mypy(config_file=args.config_file)
    parsed = parse_mypy_output(output)

    if args.update:
        if returncode not in (0, 1) or parsed.fatal_errors:
            print(
                f"Cannot update baseline: mypy failed with a fatal/config error (exit code {returncode}).",
                file=sys.stderr,
            )
            if output.strip():
                print(output.strip(), file=sys.stderr)
            return 1
        save_baseline(args.baseline, parsed.counts)
        print(
            f"Updated {args.baseline} with {sum(parsed.counts.values())} errors "
            f"across {len(parsed.counts)} files."
        )
        return 0

    baseline = load_baseline(args.baseline)
    passed, messages = evaluate_ratchet(returncode, output, baseline)
    stream = sys.stdout if passed else sys.stderr
    for line in messages:
        print(line, file=stream)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
