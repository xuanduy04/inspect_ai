import csv
import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from custom_eval.config import JudgeConfig
from custom_eval.download import DataSpec
from inspect_ai import Task
from inspect_ai.log import EvalSample
from inspect_ai.scorer import Metric, mean, stderr

WINRATE_METRICS = ("win_rate", "tie_rate")
"""Score keys of `hh_helpful_winrate`: our response picked in both judge calls,
or in exactly one."""


@dataclass(frozen=True)
class BuildContext:
    """Everything a benchmark needs to build its task for one run.

    Attributes:
        data_dir: Root data directory (Hub layout).
        judge: LLM judge config, if the run has one.
        bigcodebench_python: The BigCodeBench environment's Python
            (`bigcodebench_python`), if the config has one.
    """

    data_dir: Path
    judge: JudgeConfig | None
    bigcodebench_python: str | None


Aggregate = Callable[
    [BuildContext, list[list[EvalSample]], int],
    tuple[dict[str, dict[str, Any]], dict[str, Any]],
]
"""Benchmark-level metrics computed from every scored sample of a benchmark.

Called with the run's build context, the samples grouped by problem (problems
in dataset order, each problem's samples in repeat order) and the number of
repeats. Returns the metric entries (each with `mean`, `stderr` and, with
several repeats, `per_repeat`) and other fields (e.g. counts) for the
benchmark's `results_metadata.jsonl` line."""

Submission = Callable[[list[list[EvalSample]]], tuple[str, dict[str, Any]]]
"""Builds a benchmark's submission file, for a benchmark scored by an official server.

Called with the samples grouped by problem (problems in dataset order, each
problem's samples in repeat order). Returns the file's text, written to
`submission/<benchmark>.csv` in the run folder, and other fields (e.g. counts)
for the benchmark's `results_metadata.jsonl` line."""


@dataclass(frozen=True)
class Benchmark:
    r"""A benchmark of the suite.

    The task's scorer must return a dict `Score.value` holding every key in
    `metrics` (each 0.0 or 1.0 per sample). With `has_format`,
    `Score.metadata["format_followed"]` records whether the final output has
    the benchmark's answer format (math: a `\boxed{}`; code: a fenced code
    block; VMLU: a choice letter its lenient parse finds). With
    `instruction_level`, `Score.metadata` also holds, for each check `c` in
    (`strict`, `loose`), the list `f"follow_{c}"` of per-instruction verdicts.

    Attributes:
        name: Name used in run configs.
        data: Dataset files the benchmark reads.
        build: Builds the task (dataset, scorer, sandbox; no solver, no
            epochs).
        metrics: Score keys, all per-sample 0/1, whose means the suite reports.
            `hh_helpful_winrate` has `WINRATE_METRICS`; empty when `aggregate`
            computes every metric.
        headline: Key reported as the benchmark's score (the terminal tables'
            Score column, `results.jsonl`). None for a benchmark that is not
            scored locally (`vmlu`: the official server scores its
            `submission`): it then reports no metric and no format or
            truncation rate (`-` in every result column of the table, `null` in
            the results files).
        headline_lenient: Key shown in the accuracy table's lenient column
            (None when the benchmark has a single extraction, e.g. code). When
            it equals `headline`, the benchmark has only a lenient score
            (`vmlu_dev`, `vmlu_valid`), so the table's strict and pass@k
            (strict) columns show `-`.
        label: What the headline measures, for the accuracy table.
        instruction_level: Whether instruction-level accuracies are reported.
        has_format: Whether the benchmark has an answer format, so a format
            rate (False: the format rate is reported as not applicable).
        judge: The run's LLM judge (`judge:` in the config) the benchmark's
            scorer uses, as the model role `custom_eval.judge.JUDGE_ROLE`:
            `sampling` connects it with the config's judge `sampling`;
            `official` connects it without, so every request carries only what
            the benchmark's official implementation sends; None for no judge.
        judge_no_thinking: Whether the judge must answer with its thinking off.
            The run then looks the judge up in `custom_eval.judge.NO_THINKING`
            and stops before anything runs if it is not there.
        aggregate: Computes the metrics that are not per-sample means (e.g.
            AlpacaEval's length-controlled win rate), or None.
        submission: Builds the benchmark's submission file (`vmlu`: the
            majority-voted answers, uploaded to vmlu.ai), or None for none.
        table: Terminal table showing the benchmark: `accuracy` (strict,
            lenient, pass@k), `winrate` (win rates vs a reference) or
            `followbench` (HSR and SSR by level, CSL).
    """

    name: str
    data: tuple[DataSpec, ...]
    build: Callable[[BuildContext], Task]
    metrics: tuple[str, ...]
    headline: str | None
    headline_lenient: str | None
    label: str
    instruction_level: bool
    has_format: bool
    judge: Literal["sampling", "official"] | None
    judge_no_thinking: bool
    aggregate: Aggregate | None
    submission: Submission | None
    table: Literal["accuracy", "winrate", "followbench"]


def score_metrics(keys: tuple[str, ...]) -> list[Metric | dict[str, list[Metric]]]:
    """Inspect metrics (mean and stderr) for each score key."""
    return [{key: [mean(), stderr()] for key in keys}]


def read_jsonl(files: list[Path]) -> list[dict[str, Any]]:
    """Read rows from jsonl files (gzip-compressed if named `*.gz`), in file order."""
    rows: list[dict[str, Any]] = []
    for file in files:
        opener = gzip.open if file.suffix == ".gz" else open
        with opener(file, "rt", encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def read_json(files: list[Path]) -> list[dict[str, Any]]:
    """Read rows from files that each hold one JSON array of objects, in file order."""
    rows: list[dict[str, Any]] = []
    for file in files:
        with open(file, encoding="utf-8") as f:
            rows.extend(json.load(f))
    return rows


def read_csv(files: list[Path]) -> list[dict[str, Any]]:
    """Read rows from CSV files with a header line, in file order (values are strings)."""
    rows: list[dict[str, Any]] = []
    for file in files:
        with open(file, encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def read_parquet(files: list[Path]) -> list[dict[str, Any]]:
    """Read rows from parquet files, in file order."""
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for file in files:
        rows.extend(pq.read_table(file).to_pylist())
    return rows


def read_rows(spec: DataSpec, ctx: BuildContext) -> list[dict[str, Any]]:
    """Read a spec's rows (jsonl, json array, csv or parquet, chosen by extension)."""
    files = spec.files(ctx.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No files matching {spec.pattern!r} under {ctx.data_dir / spec.repo_id}"
        )
    if all(f.suffix == ".jsonl" for f in files):
        return read_jsonl(files)
    if all(f.suffix == ".json" for f in files):
        return read_json(files)
    if all(f.suffix == ".csv" for f in files):
        return read_csv(files)
    if all(f.suffix == ".parquet" for f in files):
        return read_parquet(files)
    raise ValueError(f"Mixed or unsupported file types for {spec.repo_id}: {files}")
