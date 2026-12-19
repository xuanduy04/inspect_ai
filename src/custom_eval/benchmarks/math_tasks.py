from collections.abc import Callable

from custom_eval.benchmarks._common import Benchmark, BuildContext, read_rows
from custom_eval.benchmarks._math import MATH_METRICS, math_answer
from custom_eval.download import DataSpec
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample

MATH500 = DataSpec("HuggingFaceH4/MATH-500", "test.jsonl")
AIME24 = DataSpec("HuggingFaceH4/aime_2024", "data/*.parquet")
AIME25 = DataSpec("yentinglin/aime_2025", "data/*.parquet")
AIME26 = DataSpec("MathArena/aime_2026", "data/*.parquet")
HMMT_FEB25 = DataSpec("MathArena/hmmt_feb_2025", "data/*.parquet")
HMMT_FEB26 = DataSpec("MathArena/hmmt_feb_2026", "data/*.parquet")
HMMT_NOV25 = DataSpec("MathArena/hmmt_nov_2025", "data/*.parquet")
BEYONDAIME = DataSpec("ByteDance-Seed/BeyondAIME", "data/*.parquet")
MINERVA_MATH = DataSpec("zwhe99/simplerl-minerva-math", "data/*.parquet")
OLYMPIADBENCH = DataSpec("zwhe99/simplerl-OlympiadBench", "data/*.parquet")

ExtraTargets = dict[str, tuple[str, tuple[str, ...]]]
"""Gold answers of one benchmark whose notation makes Inspect's checker reject
correct answers: sample id -> (gold, extra accepted answers). A match with any
target counts.

The gold is stored so that a changed dataset fails loudly instead of getting
another problem's extras. Problems where any extra target would also accept a
plausible wrong answer are left out (see `NOTES.md`).
"""

MATH500_EXTRA_TARGETS: ExtraTargets = {
    # "Express in base b". The checker reads an unbraced subscript as Python's
    # digit separator (`52_8` is 528) and drops a braced one (`52_{8}` is 52),
    # so the bare digits and the braced form failed against these golds.
    "test/number_theory/864.json": ("52_8", ("52",)),
    "test/number_theory/46.json": ("40_9", ("40",)),
    "test/number_theory/516.json": ("2516_8", ("2516",)),
    "test/number_theory/1257.json": ("204_5", ("204",)),
    "test/number_theory/368.json": ("4343_6", ("4343",)),
    # The same, braced: this gold reads as 4210, so `4210_5` (42105) failed.
    "test/number_theory/847.json": ("4210_{5}", ("4210_5",)),
    # "Enter all such integers, separated by commas": the checker compares a
    # list of plain numbers in order.
    "test/intermediate_algebra/1388.json": ("1,-2", ("-2,1",)),
    "test/intermediate_algebra/1102.json": ("-2,1", ("1,-2",)),
    # "Enter the letter of the correct option": a bare `E` parses as Euler's
    # number.
    "test/precalculus/452.json": ("\\text{(E)}", ("E",)),
}
"""MATH-500's `ExtraTargets`, keyed by `unique_id`."""

MINERVA_MATH_EXTRA_TARGETS: ExtraTargets = {
    # NumPy notation; "leave your answer in terms of inverse trigonometric
    # functions".
    "5": ("np.arcsin(10/13)", ("\\arcsin\\left(\\frac{10}{13}\\right)",)),
    # A stray `$ $` inside the expression.
    "72": (
        "x_{0} \\cos (\\omega t)+$ $\\dot{x}_{0} \\sin (\\omega t) / \\omega",
        ("x_{0} \\cos (\\omega t)+\\dot{x}_{0} \\sin (\\omega t) / \\omega",),
    ),
    # The checker cannot parse a braced subscript on E (`E_{1}`), so this gold
    # does not parse at all; the unbraced `E_1` does.
    "269": ("E_{1},E_{2}", ("E_1,E_2",)),
}
"""Minerva Math's `ExtraTargets`, keyed by `idx`."""

OLYMPIADBENCH_EXTRA_TARGETS: ExtraTargets = {
    # Answers written as separate `$...$` parts, or with a stray `$`: the list
    # without them.
    "1664": ("$69$,$84$", ("69,84",)),
    "2338": ("$-1$,$2$,$-2$", ("-1,2,-2",)),
    "2340": ("$8$,$4$", ("8,4",)),
    "2349": ("$221,$8$", ("221,8",)),
    "2490": ("$6764$,$10945$", ("6764,10945",)),
    "2950": ("$(-6,6)$, $(2,6)$", ("(-6,6), (2,6)",)),
    # "Determine all positive real numbers t": `t \in (0,4]` without the
    # `\in`, which does not parse.
    "2045": ("$t(0,4]$", ("(0,4]",)),
}
"""OlympiadBench's `ExtraTargets`, keyed by `id`."""


def extra_targets(
    table: ExtraTargets, table_name: str, sample_id: str, gold: str
) -> str | list[str]:
    """A problem's target: its gold answer, then its extras in `table`.

    Args:
        table: The benchmark's extra targets.
        table_name: The table's name, for errors.
        sample_id: The problem's sample id.
        gold: The problem's gold answer.

    Returns:
        The gold alone for a problem not in the table (the target every other
        math benchmark has), else the list of the gold and its extras.

    Raises:
        ValueError: If the dataset's gold no longer matches the table.
    """
    if sample_id not in table:
        return gold
    expected, extra = table[sample_id]
    if gold != expected:
        raise ValueError(
            f"{sample_id}: gold {gold!r} differs from {expected!r} in {table_name}"
        )
    return [gold, *extra]


def check_extra_target_ids(
    table: ExtraTargets, table_name: str, samples: list[Sample]
) -> None:
    """Fail if a problem of `table` is not in the dataset.

    Args:
        table: The benchmark's extra targets.
        table_name: The table's name, for errors.
        samples: The benchmark's samples.

    Raises:
        ValueError: If some ids of the table are not sample ids.
    """
    missing = set(table) - {s.id for s in samples}
    if missing:
        raise ValueError(f"{table_name} ids not in the dataset: {sorted(missing)}")


def _task(name: str, samples: list[Sample], ctx: BuildContext) -> Task:
    return Task(
        name=name,
        dataset=MemoryDataset(samples, name=name),
        scorer=math_answer(),
    )


def _math500(ctx: BuildContext) -> Task:
    samples = [
        Sample(
            id=row["unique_id"],
            input=row["problem"],
            target=extra_targets(
                MATH500_EXTRA_TARGETS,
                "MATH500_EXTRA_TARGETS",
                row["unique_id"],
                row["answer"],
            ),
            metadata={"subject": row["subject"], "level": row["level"]},
        )
        for row in read_rows(MATH500, ctx)
    ]
    check_extra_target_ids(MATH500_EXTRA_TARGETS, "MATH500_EXTRA_TARGETS", samples)
    return _task("math500", samples, ctx)


def _aime(name: str, spec: DataSpec, ctx: BuildContext) -> Task:
    samples = [
        Sample(id=str(row["id"]), input=row["problem"], target=str(row["answer"]))
        for row in read_rows(spec, ctx)
    ]
    return _task(name, samples, ctx)


def _matharena(name: str, spec: DataSpec, ctx: BuildContext) -> Task:
    samples = [
        Sample(
            id=str(row["problem_idx"]),
            input=row["problem"],
            target=str(row["answer"]),
        )
        for row in read_rows(spec, ctx)
    ]
    return _task(name, samples, ctx)


def _beyondaime(ctx: BuildContext) -> Task:
    # the dataset has no id column: the id is the row's position in the file
    samples = [
        Sample(id=str(i), input=row["problem"], target=str(row["answer"]))
        for i, row in enumerate(read_rows(BEYONDAIME, ctx))
    ]
    return _task("beyondaime", samples, ctx)


def _minerva_math(ctx: BuildContext) -> Task:
    table, table_name = MINERVA_MATH_EXTRA_TARGETS, "MINERVA_MATH_EXTRA_TARGETS"
    samples = [
        Sample(
            id=str(row["idx"]),
            input=row["problem"],
            target=extra_targets(
                table, table_name, str(row["idx"]), str(row["answer"])
            ),
        )
        for row in read_rows(MINERVA_MATH, ctx)
    ]
    check_extra_target_ids(table, table_name, samples)
    return _task("minerva_math", samples, ctx)


def _olympiadbench(ctx: BuildContext) -> Task:
    table, table_name = OLYMPIADBENCH_EXTRA_TARGETS, "OLYMPIADBENCH_EXTRA_TARGETS"
    samples: list[Sample] = []
    for row in read_rows(OLYMPIADBENCH, ctx):
        # one gold answer per problem, as DeepMath's evaluation asserts
        if len(row["final_answer"]) != 1:
            raise ValueError(
                f"OlympiadBench {row['id']}: expected one final answer, "
                f"got {row['final_answer']!r}"
            )
        samples.append(
            Sample(
                id=str(row["id"]),
                input=row["question"],
                target=extra_targets(
                    table, table_name, str(row["id"]), str(row["final_answer"][0])
                ),
            )
        )
    check_extra_target_ids(table, table_name, samples)
    return _task("olympiadbench", samples, ctx)


def _math_benchmark(
    name: str, spec: DataSpec, build: Callable[[BuildContext], Task]
) -> Benchmark:
    return Benchmark(
        name=name,
        data=(spec,),
        build=build,
        metrics=MATH_METRICS,
        headline="strict",
        headline_lenient="lenient",
        label="accuracy",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    )


BENCHMARKS = [
    Benchmark(
        name="math500",
        data=(MATH500,),
        build=_math500,
        metrics=MATH_METRICS,
        headline="strict",
        headline_lenient="lenient",
        label="accuracy",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    ),
    Benchmark(
        name="aime24",
        data=(AIME24,),
        build=lambda ctx: _aime("aime24", AIME24, ctx),
        metrics=MATH_METRICS,
        headline="strict",
        headline_lenient="lenient",
        label="accuracy",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    ),
    Benchmark(
        name="aime25",
        data=(AIME25,),
        build=lambda ctx: _aime("aime25", AIME25, ctx),
        metrics=MATH_METRICS,
        headline="strict",
        headline_lenient="lenient",
        label="accuracy",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    ),
    _math_benchmark("aime26", AIME26, lambda ctx: _matharena("aime26", AIME26, ctx)),
    _math_benchmark(
        "hmmt_feb25", HMMT_FEB25, lambda ctx: _matharena("hmmt_feb25", HMMT_FEB25, ctx)
    ),
    _math_benchmark(
        "hmmt_feb26", HMMT_FEB26, lambda ctx: _matharena("hmmt_feb26", HMMT_FEB26, ctx)
    ),
    _math_benchmark(
        "hmmt_nov25", HMMT_NOV25, lambda ctx: _matharena("hmmt_nov25", HMMT_NOV25, ctx)
    ),
    _math_benchmark("beyondaime", BEYONDAIME, _beyondaime),
    _math_benchmark("minerva_math", MINERVA_MATH, _minerva_math),
    _math_benchmark("olympiadbench", OLYMPIADBENCH, _olympiadbench),
]
