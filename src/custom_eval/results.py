import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console
from rich.table import Table

from custom_eval.benchmarks import Benchmark, BuildContext
from custom_eval.benchmarks.followbench_tasks import LEVELS as FOLLOWBENCH_LEVELS
from custom_eval.benchmarks.if_tasks import CHECKS
from custom_eval.stats import average, clustered_stderr, ratio_stderr
from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import ContentReasoning, ContentText

TRUNCATED_STOP_REASONS = ("max_tokens", "model_length")
"""Stop reasons counted as truncated (token budget or context window exhausted)."""

RUN_DIR_TIME_FORMAT = "%Y%m%d-%H_%M_%S"
"""Start time ending a run folder's name, in local time. Fixed width, so among
folders with the same prefix (exp_name and model) alphabetical order is
chronological order."""


def _reasoning(sample: EvalSample) -> str | None:
    content = sample.output.message.content if sample.output.choices else ""
    if isinstance(content, str):
        return None
    parts = [c.reasoning for c in content if isinstance(c, ContentReasoning)]
    return "\n".join(parts) if parts else None


def _messages(sample: EvalSample) -> list[dict[str, str]]:
    records = []
    for message in sample.messages:
        if message.role == "assistant":
            continue
        if isinstance(message.content, str):
            text = message.content
        else:
            text = "".join(
                c.text for c in message.content if isinstance(c, ContentText)
            )
        records.append({"role": message.role, "content": text})
    return records


def _the_score(sample: EvalSample) -> Any:
    if sample.scores is None or len(sample.scores) != 1:
        raise ValueError(
            f"Sample {sample.id} (repeat {sample.epoch}) has no single score: {sample.scores}"
        )
    return next(iter(sample.scores.values()))


def raw_record(benchmark: str, model: str, sample: EvalSample) -> dict[str, Any]:
    """One `output_raw/<benchmark>.jsonl` line: a generation and its judgement.

    A sample that errored (only in a failed benchmark) has no score: its
    `answer`, `score` and `judgement` are null and `error` holds the message.
    """
    score = _the_score(sample) if sample.error is None else None
    usage = sample.output.usage
    has_output = len(sample.output.choices) > 0
    return {
        "benchmark": benchmark,
        "model": model,
        "id": sample.id,
        "repeat": sample.epoch,
        "messages": _messages(sample),
        "target": sample.target,
        "output": sample.output.completion if has_output else None,
        "reasoning": _reasoning(sample) if has_output else None,
        "stop_reason": sample.output.stop_reason if has_output else None,
        "truncated": has_output and sample.output.stop_reason in TRUNCATED_STOP_REASONS,
        "usage": {
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "reasoning_tokens": usage.reasoning_tokens if usage else None,
        },
        "answer": score.answer if score is not None else None,
        "score": score.value if score is not None else None,
        "judgement": score.metadata if score is not None else None,
        "error": sample.error.message if sample.error else None,
    }


def problems_of(samples: list[EvalSample]) -> list[list[EvalSample]]:
    """A benchmark's samples grouped by problem, in the order the problems first appear.

    For samples in `output_order`, problems are in dataset order and each
    problem's samples in repeat order.
    """
    by_problem: dict[Any, list[EvalSample]] = {}
    for sample in samples:
        by_problem.setdefault(sample.id, []).append(sample)
    return list(by_problem.values())


def benchmark_result(
    benchmark: Benchmark,
    model: str,
    url: str,
    repeats: int,
    samples: list[EvalSample],
    ctx: BuildContext,
) -> dict[str, Any]:
    """One `results_metadata.jsonl` line: a benchmark's metrics and run details.

    Every metric is the mean over all (problem, repeat) pairs, with its stderr
    clustered by problem. With several repeats, the per-repeat means are added,
    and for accuracy benchmarks `pass@k` (k = repeats, any repeat correct).
    A benchmark's `aggregate` adds its own metrics and fields (e.g.
    AlpacaEval's length-controlled win rate). `format_rate` is the share of
    outputs that follow the benchmark's answer format, None for a benchmark
    without one. A benchmark that is not scored locally (no headline, e.g.
    `vmlu`) has no metric and no format or truncation rate.
    """
    problems = problems_of(samples)

    metrics: dict[str, dict[str, Any]] = {}
    for key in benchmark.metrics:
        per_problem = [[float(_the_score(s).value[key]) for s in p] for p in problems]
        entry: dict[str, Any] = {
            "mean": average([v for p in per_problem for v in p]),
            "stderr": clustered_stderr(per_problem),
        }
        if repeats > 1:
            if benchmark.table == "accuracy":
                entry[f"pass@{repeats}"] = average([float(max(p)) for p in per_problem])
            entry["per_repeat"] = [
                average(
                    [
                        float(_the_score(s).value[key])
                        for p in problems
                        for s in p
                        if s.epoch == r
                    ]
                )
                for r in range(1, repeats + 1)
            ]
        metrics[key] = entry

    if benchmark.instruction_level:
        for check in CHECKS:
            field = f"follow_{check}"
            followed = [
                float(sum(sum(_the_score(s).metadata[field]) for s in p))
                for p in problems
            ]
            totals = [
                float(sum(len(_the_score(s).metadata[field]) for s in p))
                for p in problems
            ]
            metrics[f"inst_{check}"] = {
                "mean": sum(followed) / sum(totals),
                "stderr": ratio_stderr(followed, totals),
            }

    extra: dict[str, Any] = {}
    if benchmark.aggregate is not None:
        aggregated, extra = benchmark.aggregate(ctx, problems, repeats)
        metrics.update(aggregated)

    output_tokens = [
        s.output.usage.output_tokens for s in samples if s.output.usage is not None
    ]
    return {
        "benchmark": benchmark.name,
        "status": "success",
        "model": model,
        "url": url,
        "n_problems": len(problems),
        "repeats": repeats,
        "n_samples": len(samples),
        "headline": benchmark.headline,
        "headline_lenient": benchmark.headline_lenient,
        "metrics": metrics,
        "format_rate": average(
            [float(_the_score(s).metadata["format_followed"]) for s in samples]
        )
        if benchmark.has_format
        else None,
        "truncation_rate": average(
            [float(s.output.stop_reason in TRUNCATED_STOP_REASONS) for s in samples]
        )
        if benchmark.headline is not None
        else None,
        "mean_output_tokens": average([float(t) for t in output_tokens])
        if output_tokens
        else None,
        **extra,
    }


def output_order(
    samples: list[EvalSample], sample_ids: list[int | str | None]
) -> list[EvalSample]:
    """Samples in `output_raw` order: repeat 1 of every problem, then repeat 2, ...

    Within a repeat, problems are in dataset order. So line k (k up to the
    number of problems) is problem k, repeat 1, whatever the number of repeats.

    Args:
        samples: A benchmark's samples, in any order.
        sample_ids: Its dataset's sample ids, in dataset order.

    Returns:
        The samples, sorted.
    """
    position = {sample_id: i for i, sample_id in enumerate(sample_ids)}
    return sorted(samples, key=lambda s: (s.epoch, position[s.id]))


def write_benchmark(
    benchmark: Benchmark,
    log: EvalLog,
    sample_ids: list[int | str | None],
    model: str,
    url: str,
    repeats: int,
    ctx: BuildContext,
    results: TextIO,
    results_metadata: TextIO,
    raw: TextIO,
    submission_dir: Path,
) -> dict[str, Any]:
    """Write a benchmark's lines to `results.jsonl`, `results_metadata.jsonl` and `output_raw/`.

    The `results.jsonl` line holds only the benchmark, its `score_mean` (the
    mean of its headline metric, the number the table's Score column shows) and
    its `score_stderr` (that metric's clustered stderr); both are None if the
    benchmark failed or is not scored locally (no headline). Everything else
    goes to `results_metadata.jsonl`. The raw lines are in `output_order`.
    A benchmark with a `submission` that succeeded also gets its submission
    file, `<submission_dir>/<benchmark>.csv`; its path and the submission's
    fields are added to the `results_metadata.jsonl` line.

    Args:
        benchmark: The benchmark.
        log: Its eval log, with samples (or a failed log).
        sample_ids: Its dataset's sample ids, in dataset order.
        model: Evaluated model id.
        url: Server URL.
        repeats: Repeats per problem.
        ctx: The run's build context (for benchmark-level metrics that read
            dataset files).
        results: Open `results.jsonl`.
        results_metadata: Open `results_metadata.jsonl`.
        raw: Open `output_raw/<benchmark>.jsonl`.
        submission_dir: The run folder's `submission/` folder (created when a
            submission file is written).

    Returns:
        The `results_metadata.jsonl` line.
    """
    samples = output_order(log.samples or [], sample_ids)
    for sample in samples:
        raw.write(json.dumps(raw_record(benchmark.name, model, sample)) + "\n")
    if log.status != "success" or log.samples is None:
        result: dict[str, Any] = {
            "benchmark": benchmark.name,
            "status": log.status,
            "model": model,
            "url": url,
            "error": log.error.message if log.error else None,
            "log": log.location,
        }
        score_mean = None
        score_stderr = None
    else:
        result = benchmark_result(benchmark, model, url, repeats, samples, ctx)
        if benchmark.submission is not None:
            text, fields = benchmark.submission(problems_of(samples))
            submission_dir.mkdir(exist_ok=True)
            path = submission_dir / f"{benchmark.name}.csv"
            path.write_text(text, encoding="utf-8")
            result["submission"] = str(path)
            result.update(fields)
        result["log"] = log.location
        if benchmark.headline is None:
            score_mean = None
            score_stderr = None
        else:
            headline = result["metrics"][benchmark.headline]
            score_mean = headline["mean"]
            score_stderr = headline["stderr"]
    results.write(
        json.dumps(
            {
                "benchmark": benchmark.name,
                "score_mean": score_mean,
                "score_stderr": score_stderr,
            }
        )
        + "\n"
    )
    results_metadata.write(json.dumps(result) + "\n")
    results.flush()
    results_metadata.flush()
    raw.flush()
    return result


def _pct(entry: dict[str, Any] | None) -> str:
    if entry is None or entry["mean"] is None:
        return "-"
    text = f"{100 * entry['mean']:.2f}"
    if entry["stderr"] is not None:
        text += f" ± {100 * entry['stderr']:.2f}"
    return text


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def print_table(
    results: list[dict[str, Any]], benchmarks: dict[str, Benchmark], console: Console
) -> None:
    """Print the results tables (percentages, ± clustered stderr).

    Accuracy, win-rate and FollowBench benchmarks have different columns, so
    each kind (`Benchmark.table`) gets its own table, printed only when the run
    has benchmarks of that kind: the accuracy table first, then the win-rate
    table, then the FollowBench table.
    """
    accuracy = [r for r in results if benchmarks[r["benchmark"]].table == "accuracy"]
    winrate = [r for r in results if benchmarks[r["benchmark"]].table == "winrate"]
    followbench = [
        r for r in results if benchmarks[r["benchmark"]].table == "followbench"
    ]
    if accuracy:
        console.print(_accuracy_table(accuracy, benchmarks))
    if winrate:
        console.print(_winrate_table(winrate, benchmarks))
    if followbench:
        console.print(_followbench_table(followbench, benchmarks))


def _accuracy_table(
    results: list[dict[str, Any]], benchmarks: dict[str, Benchmark]
) -> Table:
    """Accuracy benchmarks: score, strict, lenient, pass@k, format, truncation.

    The pass@k (strict) column is shown when a benchmark has several repeats;
    k is each row's own repeats (its Repeats column), so a benchmark with one
    repeat shows `-`. A benchmark whose headline is its lenient score
    (`vmlu_dev`) has no strict score, so its strict and pass@k (strict) columns
    show `-`. A benchmark that is not scored locally (no headline, `vmlu`)
    shows `-` in every result column; only its problems and repeats are shown.
    """
    repeats = max(
        (r["repeats"] for r in results if r["status"] == "success"), default=1
    )
    table = Table(title="Results (%, mean ± stderr)")
    for column in ("Benchmark", "Metric", "Score", "Strict", "Lenient"):
        table.add_column(column)
    if repeats > 1:
        table.add_column("pass@k (strict)")
    for column in ("Format", "Truncated", "Problems", "Repeats"):
        table.add_column(column, justify="right")
    for result in results:
        benchmark = benchmarks[result["benchmark"]]
        if result["status"] != "success":
            row = [
                benchmark.name,
                benchmark.label,
                f"[red]{result['status']}[/red]",
                "-",
                "-",
            ]
            if repeats > 1:
                row.append("-")
            table.add_row(*row, "-", "-", "-", "-")
            continue
        metrics = result["metrics"]
        score = metrics[benchmark.headline] if benchmark.headline is not None else None
        strict = score if benchmark.headline != benchmark.headline_lenient else None
        lenient = (
            metrics[benchmark.headline_lenient]
            if benchmark.headline_lenient is not None
            else None
        )
        row = [
            benchmark.name,
            benchmark.label,
            _pct(score),
            _pct(strict),
            _pct(lenient),
        ]
        if repeats > 1:
            key = f"pass@{result['repeats']}"
            row.append(
                f"{100 * strict[key]:.2f}"
                if strict is not None and key in strict
                else "-"
            )
        row += [
            _rate(result["format_rate"]),
            _rate(result["truncation_rate"]),
            str(result["n_problems"]),
            str(result["repeats"]),
        ]
        table.add_row(*row)
    return table


WINRATE_COLUMNS = (
    ("Win rate", "win_rate"),
    ("LC win rate", "lc_win_rate"),
    ("Tie rate", "tie_rate"),
)
"""Win-rate table columns after Score, as (header, metric key). A benchmark
without the metric shows `-`."""


def _winrate_table(
    results: list[dict[str, Any]], benchmarks: dict[str, Benchmark]
) -> Table:
    """Win-rate benchmarks: score, win, length-controlled win and tie rates, format, truncation."""
    table = Table(title="Win rates (%, mean ± stderr)")
    for column in ("Benchmark", "Score", *(header for header, _ in WINRATE_COLUMNS)):
        table.add_column(column)
    for column in ("Format", "Truncated", "Problems", "Repeats"):
        table.add_column(column, justify="right")
    for result in results:
        benchmark = benchmarks[result["benchmark"]]
        if result["status"] != "success":
            table.add_row(
                benchmark.name,
                f"[red]{result['status']}[/red]",
                *["-"] * (len(WINRATE_COLUMNS) + 4),
            )
            continue
        metrics = result["metrics"]
        table.add_row(
            benchmark.name,
            _pct(metrics[benchmark.headline]),
            *(
                _pct(metrics[key] if key in metrics else None)
                for _, key in WINRATE_COLUMNS
            ),
            _rate(result["format_rate"]),
            _rate(result["truncation_rate"]),
            str(result["n_problems"]),
            str(result["repeats"]),
        )
    return table


def _followbench_table(
    results: list[dict[str, Any]], benchmarks: dict[str, Benchmark]
) -> Table:
    """FollowBench benchmarks: the Score, then HSR and SSR by level and CSL.

    As the paper's Table 2, with HSR and SSR as two rows of each benchmark:
    Avg (the metric itself, the mean over levels, ± stderr), its value at each
    level (mean only), then the Score's other columns on the first row. CSL
    counts levels (0 to 5), not a percentage.
    """
    table = Table(title="FollowBench (%, mean ± stderr; CSL in levels)")
    for column in ("Benchmark", "Score", "Metric", "Avg"):
        table.add_column(column)
    for level in FOLLOWBENCH_LEVELS:
        table.add_column(f"L{level}", justify="right")
    table.add_column("CSL")
    for column in ("Truncated", "Problems", "Repeats"):
        table.add_column(column, justify="right")
    for result in results:
        benchmark = benchmarks[result["benchmark"]]
        if result["status"] != "success":
            table.add_row(
                benchmark.name,
                f"[red]{result['status']}[/red]",
                *["-"] * (len(FOLLOWBENCH_LEVELS) + 6),
                end_section=True,
            )
            continue
        metrics = result["metrics"]
        csl = metrics["csl"]
        for key in ("hsr", "ssr"):
            levels = [metrics[f"{key}_l{level}"] for level in FOLLOWBENCH_LEVELS]
            first = [
                benchmark.name,
                _pct(metrics[benchmark.headline]) if benchmark.headline else "-",
            ]
            last = [
                f"{csl['mean']:.2f}"
                + (f" ± {csl['stderr']:.2f}" if csl["stderr"] is not None else ""),
                _rate(result["truncation_rate"]),
                str(result["n_problems"]),
                str(result["repeats"]),
            ]
            table.add_row(
                *(first if key == "hsr" else ["", ""]),
                key.upper(),
                _pct(metrics[key]),
                *(f"{100 * entry['mean']:.2f}" for entry in levels),
                *(last if key == "hsr" else [""] * len(last)),
                end_section=key == "ssr",
            )
    return table


def model_dir_name(model_id: str) -> str:
    """A model id as written in run folder names.

    Lowercase, with every run of characters other than `a-z` and `0-9` (such as
    `.`, `/` and `_`) replaced by one `-`, and no `-` at either end:
    `Qwen/Qwen3-8B` becomes `qwen-qwen3-8b`.
    """
    return re.sub(r"[^a-z0-9]+", "-", model_id.lower()).strip("-")


def run_dir_name(exp_name: str, model_id: str, started: datetime) -> str:
    """Name of a run folder: `{exp_name}-{model}-{YYYYMMDD-HH_MM_SS}`.

    Args:
        exp_name: Name prefix; empty for none (then the name starts with the
            model).
        model_id: Served model id, written as `model_dir_name(model_id)`.
        started: Start time of the run.

    Returns:
        The folder name.
    """
    prefix = f"{exp_name}-" if exp_name else ""
    return f"{prefix}{model_dir_name(model_id)}-{started.strftime(RUN_DIR_TIME_FORMAT)}"


def create_run_dir(output_dir: str | Path, exp_name: str, model_id: str) -> Path:
    """Create a new run folder in `output_dir`, named for the current local time.

    The folder is created atomically. If a run of the same name already took
    this second, the next second is used, so every run gets its own folder and
    a later run sorts after an earlier one.

    Args:
        output_dir: Parent directory (created if missing).
        exp_name: Name prefix; empty for none.
        model_id: Served model id.

    Returns:
        The new folder.
    """
    while True:
        started = datetime.now().astimezone()
        path = Path(output_dir) / run_dir_name(exp_name, model_id, started)
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            # wait for the next second
            time.sleep(1 - time.time() % 1)


def output_paths(run_dir: str | Path) -> tuple[Path, Path, Path, Path, Path]:
    """Paths of a run folder's `results.jsonl`, `results_metadata.jsonl`, `output_raw/`, log directory and `submission/`."""
    root = Path(run_dir)
    return (
        root / "results.jsonl",
        root / "results_metadata.jsonl",
        root / "output_raw",
        root / "logs",
        root / "submission",
    )
