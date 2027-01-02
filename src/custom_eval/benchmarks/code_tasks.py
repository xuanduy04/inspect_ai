import atexit
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from custom_eval._vendor.lcb.check import decode_tests
from custom_eval.benchmarks._code import (
    PLUS_PROGRAM_TIMEOUT_S,
    PROGRAM_TIMEOUT_S,
    extract_code,
    has_code_block,
    run_bigcodebench,
    run_code_contests,
    run_codeforces,
    run_lcb,
    run_program,
)
from custom_eval.benchmarks._common import (
    Benchmark,
    BuildContext,
    read_rows,
    score_metrics,
)
from custom_eval.config import ConfigError
from custom_eval.download import DataSpec
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

HUMANEVAL = DataSpec("openai/openai_humaneval", "openai_humaneval/*.parquet")
MBPP = DataSpec("google-research-datasets/mbpp", "full/test-*.parquet")
HUMANEVAL_PLUS = DataSpec("evalplus/humanevalplus", "data/*.parquet")
MBPP_PLUS = DataSpec("evalplus/mbppplus", "data/*.parquet")
LCB_REPO = "lighteval/code_generation_lite"
LCB_V1 = DataSpec(LCB_REPO, "v1/*.parquet", include=("v1/*",))
LCB_V2 = DataSpec(LCB_REPO, "v2/*.parquet", include=("v2/*",))
LCB_V3 = DataSpec(LCB_REPO, "v3/*.parquet", include=("v3/*",))
LCB_V4 = DataSpec(LCB_REPO, "v4/*.parquet", include=("v4/*",))
LCB_V5 = DataSpec(LCB_REPO, "v5/*.parquet", include=("v5/*",))
LCB_V6 = DataSpec(LCB_REPO, "v6/*.parquet", include=("v6/*",))
"""Problems new in each LiveCodeBench release; `release_vN` is the union of `v1` .. `vN`."""

CODEFORCES_REPO = "open-r1/codeforces"
CODEFORCES = DataSpec(
    CODEFORCES_REPO,
    "verifiable-prompts/test-*.parquet",
    include=("verifiable-prompts/test-*",),
)
"""Open-R1 Codeforces `verifiable-prompts` test split (a Python and a C++ row per problem)."""

CODEFORCES_CONTESTS = (
    1993, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009,
    2010, 2011, 2013, 2014, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026,
    2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034, 2035, 2036, 2037, 2038, 2039,
    2040, 2041, 2042, 2043, 2044, 2045, 2046, 2047, 2048, 2049, 2050, 2051, 2053,
    2055, 2056, 2057, 2059, 2060, 2061, 2062, 2063, 2065, 2066, 2067,
)  # fmt: skip
"""Contests of the test split's problems with generated tests (all 63 of its contests)."""

CODEFORCES_TESTS = tuple(
    DataSpec(
        CODEFORCES_REPO,
        f"generated_tests/test_cases_{contest}.parquet",
        include=(f"generated_tests/test_cases_{contest}.parquet",),
    )
    for contest in CODEFORCES_CONTESTS
)
"""Open-R1's generated tests of each contest in `CODEFORCES_CONTESTS`, one file each."""

CODEFORCES_FENCE_INSTRUCTION = (
    "Put your final solution within a single code block:\n```python\n"
    "<your code here>\n```\n\n"
)
"""The format instruction in Open-R1's Python prompt, removed from the user message."""

CODE_CONTESTS_REPO = "deepmind/code_contests"
CODE_CONTESTS_TEST = DataSpec(
    CODE_CONTESTS_REPO, "data/test-*.parquet", include=("data/test-*.parquet",)
)
CODE_CONTESTS_VALID = DataSpec(
    CODE_CONTESTS_REPO, "data/valid-*.parquet", include=("data/valid-*.parquet",)
)
"""CodeContests (AlphaCode's dataset) test and valid splits; the repo's train
split (7 GB) is not fetched."""
BIGCODEBENCH = DataSpec(
    "bigcode/bigcodebench", "data/v0.1.4-*.parquet", include=("data/v0.1.4-*",)
)
"""BigCodeBench v0.1.4 (1,140 tasks), the version bigcodebench 0.2.5 evaluates."""

CODE_METRICS = ("pass",)

LCB_FORMAT_STARTER = (
    "You will use the following starter code to write the solution to the problem."
)
"""LiveCodeBench's starter-code instruction, without its "enclose your code within delimiters"."""

LCB_FORMAT_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
"""LiveCodeBench's stdin instruction, without its "enclose your code within delimiters as follows"."""

CODE_CONTESTS_INSTRUCTION = (
    "Write a Python 3 program that reads from standard input and writes to "
    "standard output."
)
"""Sentence after each CodeContests description (user decision 2027-01-02)."""

CODE_CONTESTS_TEST_KINDS = ("public_tests", "private_tests", "generated_tests")
"""CodeContests test columns a solution must pass, in the order they run."""

CODE_CONTESTS_COLUMNS = (
    "name",
    "description",
    *CODE_CONTESTS_TEST_KINDS,
    "cf_rating",
    "cf_tags",
    "difficulty",
    "time_limit",
    "memory_limit_bytes",
    "input_file",
    "output_file",
)
"""CodeContests columns read (the solutions are not)."""
BIGCODEBENCH_INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following "
    "problem in a markdown code block:"
)
"""BigCodeBench's chat instruction (bigcodebench 0.2.5 `generate.py`), verbatim."""

BIGCODEBENCH_IMPORT_CHECK = "import matplotlib, numpy, pandas, scipy, seaborn, sklearn"
"""Imports `bigcodebench_python` must run before the benchmark is built."""

BIGCODEBENCH_IMPORT_CHECK_TIMEOUT_S = 300
"""Limit for that import check (a cold start of these libraries takes seconds)."""

HUMANEVAL_PLUS_TEST_FIXES = {
    "HumanEval/32": (
        "assert _poly(*candidate(*inp), inp) <= 0.0001",
        "assert abs(_poly(*inp, candidate(*inp))) <= 0.0001",
    ),
}
"""Corrections to the `test` field of `evalplus/humanevalplus`: task id -> (old, new).

HumanEval/32 (`find_zero`): the shipped line unpacks the returned float and
fails for every solution, including the reference one. The fix applies
EvalPlus's own oracle for this task, `abs(_poly(*inp, out)) <= atol`.
"""


def _test_cache(name: str) -> Path:
    """Temporary directory for a task's test files, removed at exit.

    Tests stay on disk so they are neither held in memory nor copied into the
    logs (sample metadata only holds the file path).
    """
    cache = Path(tempfile.mkdtemp(prefix=f"custom-eval-{name}-"))
    atexit.register(shutil.rmtree, cache, ignore_errors=True)
    return cache


def humaneval_program(prompt: str, entry_point: str, test: str, code: str) -> str:
    """HumanEval test program.

    If the code defines `entry_point`, it is run after the prompt (so helper
    functions and imports from the prompt are available and the code's
    definition wins); otherwise the code is taken as the function body and
    appended to the prompt.
    """
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE):
        solution = f"{prompt}\n    pass\n\n\n{code}"
    else:
        solution = f"{prompt}{code}"
    return f"{solution}\n\n\n{test}\n\ncheck({entry_point})\n"


def mbpp_program(code: str, setup: str, tests: list[str]) -> str:
    """MBPP test program: the code, the setup code, then the asserts."""
    return f"{code}\n\n{setup}\n\n" + "\n".join(tests) + "\n"


def humaneval_plus_test(task_id: str, test: str) -> str:
    """A HumanEval+ test, with `HUMANEVAL_PLUS_TEST_FIXES` applied.

    Raises:
        ValueError: If a fix no longer matches the dataset's test.
    """
    if task_id not in HUMANEVAL_PLUS_TEST_FIXES:
        return test
    old, new = HUMANEVAL_PLUS_TEST_FIXES[task_id]
    if test.count(old) != 1:
        raise ValueError(f"{task_id}: expected test line not found: {old!r}")
    return test.replace(old, new)


def _read_test(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


@scorer(metrics=score_metrics(CODE_METRICS))
def code_pass(benchmark: str) -> Scorer:
    """Run the extracted code against the benchmark's tests.

    The code is the last fenced code block of the final output (reasoning
    excluded), else the whole final output. `format_followed`: whether there is
    a fenced code block (two lines containing three backticks).

    Args:
        benchmark: `humaneval`, `mbpp`, `humaneval_plus`, `mbpp_plus`, `lcb`,
            `codeforces` or `code_contests`.
    """

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        code = extract_code(completion)
        meta = state.metadata
        if benchmark == "humaneval":
            passed, details = await run_program(
                humaneval_program(
                    meta["prompt"], meta["entry_point"], meta["test"], code
                ),
                PROGRAM_TIMEOUT_S,
            )
        elif benchmark == "mbpp":
            passed, details = await run_program(
                mbpp_program(code, meta["test_setup_code"], meta["test_list"]),
                PROGRAM_TIMEOUT_S,
            )
        elif benchmark == "humaneval_plus":
            passed, details = await run_program(
                humaneval_program(
                    meta["prompt"],
                    meta["entry_point"],
                    _read_test(meta["test_path"]),
                    code,
                ),
                PLUS_PROGRAM_TIMEOUT_S,
            )
        elif benchmark == "mbpp_plus":
            passed, details = await run_program(
                mbpp_program(
                    code, meta["test_imports"], [_read_test(meta["test_path"])]
                ),
                PLUS_PROGRAM_TIMEOUT_S,
            )
        elif benchmark == "codeforces":
            passed, details = await run_codeforces(
                meta["problem_path"], meta["n_tests"], meta["time_limit"], code
            )
        elif benchmark == "code_contests":
            passed, details = await run_code_contests(
                meta["problem_path"], meta["n_tests"], meta["time_limit_s"], code
            )
        else:
            passed, details = await run_lcb(meta["problem_path"], meta["n_tests"], code)
        return Score(
            value={"pass": float(passed)},
            answer=code,
            metadata={"format_followed": has_code_block(completion), **details},
        )

    return score


def _humaneval(ctx: BuildContext) -> Task:
    samples = [
        Sample(
            id=row["task_id"],
            input=f"Complete the following Python function.\n\n```python\n{row['prompt']}```",
            metadata={
                "prompt": row["prompt"],
                "entry_point": row["entry_point"],
                "test": row["test"],
            },
        )
        for row in read_rows(HUMANEVAL, ctx)
    ]
    return Task(
        name="humaneval",
        dataset=MemoryDataset(samples, name="humaneval"),
        scorer=code_pass("humaneval"),
        sandbox="local",
    )


def _mbpp(ctx: BuildContext) -> Task:
    samples = [
        Sample(
            id=str(row["task_id"]),
            input=f"{row['text']}\nYour code should pass these tests:\n\n"
            + "\n".join(row["test_list"]),
            metadata={
                "test_setup_code": row["test_setup_code"],
                "test_list": list(row["test_list"]),
            },
        )
        for row in read_rows(MBPP, ctx)
    ]
    return Task(
        name="mbpp",
        dataset=MemoryDataset(samples, name="mbpp"),
        scorer=code_pass("mbpp"),
        sandbox="local",
    )


def _humaneval_plus(ctx: BuildContext) -> Task:
    cache = _test_cache("humaneval_plus")
    samples: list[Sample] = []
    for row in read_rows(HUMANEVAL_PLUS, ctx):
        path = cache / f"{len(samples):04d}.py"
        path.write_text(humaneval_plus_test(row["task_id"], row["test"]), "utf-8")
        samples.append(
            Sample(
                id=row["task_id"],
                input=f"Complete the following Python function.\n\n```python\n{row['prompt']}```",
                metadata={
                    "prompt": row["prompt"],
                    "entry_point": row["entry_point"],
                    "test_path": str(path),
                },
            )
        )
    return Task(
        name="humaneval_plus",
        dataset=MemoryDataset(samples, name="humaneval_plus"),
        scorer=code_pass("humaneval_plus"),
        sandbox="local",
    )


def _mbpp_plus(ctx: BuildContext) -> Task:
    cache = _test_cache("mbpp_plus")
    samples: list[Sample] = []
    for row in read_rows(MBPP_PLUS, ctx):
        path = cache / f"{len(samples):04d}.py"
        path.write_text(row["test"], "utf-8")
        samples.append(
            Sample(
                id=str(row["task_id"]),
                input=f"{row['prompt']}\nYour code should pass these tests:\n\n"
                + "\n".join(row["test_list"]),
                metadata={
                    "test_imports": "\n".join(row["test_imports"]),
                    "test_path": str(path),
                },
            )
        )
    return Task(
        name="mbpp_plus",
        dataset=MemoryDataset(samples, name="mbpp_plus"),
        scorer=code_pass("mbpp_plus"),
        sandbox="local",
    )


def bigcodebench_prompt(instruct_prompt: str) -> str:
    """BigCodeBench-Instruct's user message, as the official chat prompt.

    bigcodebench 0.2.5 `make_raw_chat_prompt` for the instruct split without a
    tokenizer (its OpenAI-compatible backend): the instruction, a line break,
    the stripped `instruct_prompt` and a line break.
    """
    return f"{BIGCODEBENCH_INSTRUCTION_PREFIX}\n{instruct_prompt.strip()}\n"


def bigcodebench_solution(code_prompt: str, code: str) -> str:
    """The program BigCodeBench tests: calibrated, as bigcodebench/evaluate.py's default.

    The task's code prompt (imports and signature) with a `pass` body, then the
    extracted code, so the prompt's imports are there when the code omits them.
    """
    return f"{code_prompt}\n    pass\n{code}"


def check_bigcodebench_python(python: str | None) -> str:
    """Check the BigCodeBench environment's Python: given, runs, imports the test libraries.

    Args:
        python: `bigcodebench_python` from the config, or None if absent.

    Returns:
        The interpreter path.

    Raises:
        ConfigError: If it is absent, does not run or cannot import
            `BIGCODEBENCH_IMPORT_CHECK`.
    """
    fix = (
        "build the environment with "
        "examples/custom_eval/bigcodebench/build_bigcodebench_env.sh "
        "and set bigcodebench_python to the Python it prints"
    )
    if python is None:
        raise ConfigError(
            f"config.bigcodebench_python: required by bigcodebench_instruct; {fix}"
        )
    try:
        result = subprocess.run(
            [python, "-I", "-c", BIGCODEBENCH_IMPORT_CHECK],
            capture_output=True,
            text=True,
            timeout=BIGCODEBENCH_IMPORT_CHECK_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as ex:
        raise ConfigError(
            f"config.bigcodebench_python: {python}: {ex}; {fix}"
        ) from None
    if result.returncode != 0:
        raise ConfigError(
            f"config.bigcodebench_python: {python} cannot run "
            f"{BIGCODEBENCH_IMPORT_CHECK!r}: {result.stderr.strip()[-500:]}; {fix}"
        )
    return python


@scorer(metrics=score_metrics(CODE_METRICS))
def bigcodebench_pass(python: str) -> Scorer:
    """Run the extracted code against the task's unittest `TestCases`, as BigCodeBench does.

    The code is the last fenced code block of the final output (reasoning
    excluded), else the whole final output; it is calibrated
    (`bigcodebench_solution`) and graded by the vendored official runner in the
    BigCodeBench environment. `format_followed`: whether there is a fenced code
    block (two lines containing three backticks).

    Args:
        python: The BigCodeBench environment's Python (`bigcodebench_python`).
    """

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        code = extract_code(completion)
        meta = state.metadata
        passed, details = await run_bigcodebench(
            python,
            meta["test_path"],
            meta["entry_point"],
            bigcodebench_solution(meta["code_prompt"], code),
        )
        return Score(
            value={"pass": float(passed)},
            answer=code,
            metadata={"format_followed": has_code_block(completion), **details},
        )

    return score


def _bigcodebench_instruct(ctx: BuildContext) -> Task:
    python = check_bigcodebench_python(ctx.bigcodebench_python)
    cache = _test_cache("bigcodebench_instruct")
    samples: list[Sample] = []
    for row in read_rows(BIGCODEBENCH, ctx):
        path = cache / f"{len(samples):04d}.py"
        path.write_text(row["test"], "utf-8")
        samples.append(
            Sample(
                id=row["task_id"],
                input=bigcodebench_prompt(row["instruct_prompt"]),
                metadata={
                    "code_prompt": row["code_prompt"],
                    "entry_point": row["entry_point"],
                    "test_path": str(path),
                },
            )
        )
    return Task(
        name="bigcodebench_instruct",
        dataset=MemoryDataset(samples, name="bigcodebench_instruct"),
        scorer=bigcodebench_pass(python),
        sandbox="local",
    )


def lcb_prompt(question: str, starter_code: str) -> str:
    """LiveCodeBench's generic prompt, minus its code-delimiter instructions."""
    prompt = f"### Question:\n{question}\n\n"
    if starter_code:
        prompt += f"### Format: {LCB_FORMAT_STARTER}\n```python\n{starter_code}\n```\n"
    else:
        prompt += f"### Format: {LCB_FORMAT_STDIN}\n"
    return prompt


@dataclass(frozen=True)
class LcbVariant:
    """A LiveCodeBench problem set: every problem of the release folders it reads.

    Attributes:
        name: Benchmark name.
        data: Release folders to read (`LCB_V1` .. `LCB_V6`).
    """

    name: str
    data: tuple[DataSpec, ...]


def _lcb(variant: LcbVariant, ctx: BuildContext) -> Task:
    import pyarrow.parquet as pq

    # Tests stay encoded on disk; the runner decodes them per grading.
    cache = _test_cache(variant.name)
    samples: list[Sample] = []
    for spec in variant.data:
        for file in spec.files(ctx.data_dir):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=1):
                for row in batch.to_pylist():
                    samples.append(_lcb_sample(row, cache / f"{len(samples):04d}.json"))
    return Task(
        name=variant.name,
        dataset=MemoryDataset(samples, name=variant.name),
        scorer=code_pass("lcb"),
        sandbox="local",
    )


def _lcb_sample(row: dict[str, Any], path: Path) -> Sample:
    """Build a LiveCodeBench sample, writing its encoded tests to `path`."""
    metadata = json.loads(row["metadata"])
    problem = {
        "public_test_cases": row["public_test_cases"],
        "private_test_cases": row["private_test_cases"],
        "fn_name": metadata["func_name"] if "func_name" in metadata else None,
    }
    n_tests = len(decode_tests(row["public_test_cases"])) + len(
        decode_tests(row["private_test_cases"])
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(problem, f)
    return Sample(
        id=row["question_id"],
        input=lcb_prompt(row["question_content"], row["starter_code"]),
        metadata={
            "problem_path": str(path),
            "n_tests": n_tests,
            "platform": row["platform"],
            "difficulty": row["difficulty"],
            "contest_date": row["contest_date"],
        },
    )


LCB_VARIANTS = [
    LcbVariant("lcb_v5", (LCB_V1, LCB_V2, LCB_V3, LCB_V4, LCB_V5)),
    LcbVariant("lcb_v6", (LCB_V1, LCB_V2, LCB_V3, LCB_V4, LCB_V5, LCB_V6)),
]
"""LiveCodeBench problem sets. `lcb_v5` / `lcb_v6`: the whole release v5 / v6
(folders `v1` .. `v5` / `v1` .. `v6`; 880 / 1055 problems)."""


def codeforces_prompt(prompt: str) -> str:
    """Open-R1's Python prompt without its format instruction.

    Raises:
        ValueError: If the prompt does not hold `CODEFORCES_FENCE_INSTRUCTION`
            once.
    """
    if prompt.count(CODEFORCES_FENCE_INSTRUCTION) != 1:
        raise ValueError(f"format instruction not found once in: {prompt[:500]!r}")
    return prompt.replace(CODEFORCES_FENCE_INSTRUCTION, "")


def _codeforces(ctx: BuildContext) -> Task:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # The generated tests of a contest are one parquet row group, so each
    # problem's tests (official, then generated) are written to its own file, one
    # test per row group, for the runner to read one test at a time.
    cache = _test_cache("codeforces")
    columns = [
        "id",
        "contest_id",
        "language",
        "prompt",
        "time_limit",
        "memory_limit",
        "input_mode",
        "interaction_format",
        "generated_checker",
        "official_tests",
        "generated_tests",
        "rating",
    ]
    rows = [
        row
        for file in CODEFORCES.files(ctx.data_dir)
        for row in pq.read_table(file, columns=columns).to_pylist()
        if row["language"] == "python"
    ]
    schema = pa.schema([("input", pa.string()), ("output", pa.string())])
    by_contest: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if row["input_mode"] != "stdio" or row["interaction_format"]:
            raise ValueError(f"{row['id']}: not a standard input/output problem")
        by_contest.setdefault(int(row["contest_id"]), []).append(row)
    unknown = sorted(set(by_contest) - set(CODEFORCES_CONTESTS))
    if unknown:
        raise ValueError(f"contests not in CODEFORCES_CONTESTS: {unknown}")
    paths: dict[str, Path] = {}
    for contest, spec in zip(CODEFORCES_CONTESTS, CODEFORCES_TESTS, strict=True):
        if contest not in by_contest:
            continue
        (file,) = spec.files(ctx.data_dir)
        generated = pq.read_table(file, columns=["problem_id", "input", "output"])
        ids = generated.column("problem_id").to_pylist()
        for row in by_contest[contest]:
            start = ids.index(row["id"]) if row["id"] in ids else 0
            count = ids.count(row["id"])
            if (
                count != (row["generated_tests"] or 0)
                or ids[start : start + count] != [row["id"]] * count
            ):
                raise ValueError(
                    f"{row['id']}: {count} generated tests in {file.name}, "
                    f"expected {row['generated_tests']} in one run"
                )
            tests = pa.concat_tables(
                [
                    pa.Table.from_pylist(row["official_tests"], schema=schema),
                    generated.slice(start, count).select(["input", "output"]),
                ]
            )
            path = cache / f"{len(paths):04d}.parquet"
            pq.write_table(tests, path, row_group_size=1, compression="zstd")
            paths[row["id"]] = path
        del generated, ids
    samples: list[Sample] = []
    for row in rows:
        problem_path = cache / f"{len(samples):04d}.json"
        n_tests = len(row["official_tests"]) + (row["generated_tests"] or 0)
        with open(problem_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tests_path": str(paths[row["id"]]),
                    "time_limit": row["time_limit"],
                    "memory_limit": row["memory_limit"],
                    "input_mode": row["input_mode"],
                    "checker": row["generated_checker"],
                },
                f,
            )
        samples.append(
            Sample(
                id=row["id"],
                input=codeforces_prompt(row["prompt"]),
                metadata={
                    "problem_path": str(problem_path),
                    "n_tests": n_tests,
                    "time_limit": row["time_limit"],
                    "memory_limit": row["memory_limit"],
                    "rating": row["rating"],
                },
            )
        )
    return Task(
        name="codeforces",
        dataset=MemoryDataset(samples, name="codeforces"),
        scorer=code_pass("codeforces"),
        sandbox="local",
    )


def code_contests_prompt(description: str) -> str:
    """CodeContests user message: the description verbatim, then `CODE_CONTESTS_INSTRUCTION`."""
    return f"{description}\n\n{CODE_CONTESTS_INSTRUCTION}"


def _code_contests(name: str, spec: DataSpec, ctx: BuildContext) -> Task:
    import pyarrow.parquet as pq

    files = spec.files(ctx.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No files matching {spec.pattern!r} under {ctx.data_dir / spec.repo_id}"
        )
    # Tests stay on disk; the runner reads them per grading.
    cache = _test_cache(name)
    samples: list[Sample] = []
    for file in files:
        table = pq.read_table(file, columns=list(CODE_CONTESTS_COLUMNS))
        for row in table.to_pylist():
            samples.append(
                _code_contests_sample(row, cache / f"{len(samples):04d}.json")
            )
    return Task(
        name=name,
        dataset=MemoryDataset(samples, name=name),
        scorer=code_pass("code_contests"),
        sandbox="local",
    )


def _code_contests_sample(row: dict[str, Any], path: Path) -> Sample:
    """Build a CodeContests sample, writing its tests and limits to `path`.

    Raises:
        ValueError: If the problem has no time or memory limit, or reads or
            writes a file instead of stdin/stdout (none of the test and valid
            problems do; the official limits and I/O would then be unknown).
    """
    name = row["name"]
    if row["time_limit"] is None or not row["memory_limit_bytes"]:
        raise ValueError(f"{name}: no time or memory limit")
    if row["input_file"] or row["output_file"]:
        raise ValueError(f"{name}: file I/O is not supported")
    time_limit_s = row["time_limit"]["seconds"] + row["time_limit"]["nanos"] / 1e9
    tests = [
        [test_input, test_output]
        for kind in CODE_CONTESTS_TEST_KINDS
        for test_input, test_output in zip(
            row[kind]["input"], row[kind]["output"], strict=True
        )
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tests": tests,
                "time_limit_s": time_limit_s,
                "memory_limit_bytes": row["memory_limit_bytes"],
            },
            f,
        )
    return Sample(
        id=name,
        input=code_contests_prompt(row["description"]),
        metadata={
            "problem_path": str(path),
            "n_tests": len(tests),
            "time_limit_s": time_limit_s,
            "memory_limit_bytes": row["memory_limit_bytes"],
            "cf_rating": row["cf_rating"],
            "cf_tags": list(row["cf_tags"]),
            "difficulty": row["difficulty"],
        },
    )


def _code_benchmark(
    name: str, data: tuple[DataSpec, ...], build: Callable[[BuildContext], Task]
) -> Benchmark:
    return Benchmark(
        name=name,
        data=data,
        build=build,
        metrics=CODE_METRICS,
        headline="pass",
        headline_lenient=None,
        label="pass@1",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    )


def _lcb_benchmark(variant: LcbVariant) -> Benchmark:
    return _code_benchmark(variant.name, variant.data, lambda ctx: _lcb(variant, ctx))


BENCHMARKS = [
    Benchmark(
        name="humaneval",
        data=(HUMANEVAL,),
        build=_humaneval,
        metrics=CODE_METRICS,
        headline="pass",
        headline_lenient=None,
        label="pass@1",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    ),
    Benchmark(
        name="mbpp",
        data=(MBPP,),
        build=_mbpp,
        metrics=CODE_METRICS,
        headline="pass",
        headline_lenient=None,
        label="pass@1",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    ),
    _code_benchmark("humaneval_plus", (HUMANEVAL_PLUS,), _humaneval_plus),
    _code_benchmark("mbpp_plus", (MBPP_PLUS,), _mbpp_plus),
    *[_lcb_benchmark(variant) for variant in LCB_VARIANTS],
    _code_benchmark("codeforces", (CODEFORCES, *CODEFORCES_TESTS), _codeforces),
    _code_benchmark(
        "code_contests",
        (CODE_CONTESTS_TEST,),
        lambda ctx: _code_contests("code_contests", CODE_CONTESTS_TEST, ctx),
    ),
    _code_benchmark(
        "code_contests_valid",
        (CODE_CONTESTS_VALID,),
        lambda ctx: _code_contests("code_contests_valid", CODE_CONTESTS_VALID, ctx),
    ),
    _code_benchmark("bigcodebench_instruct", (BIGCODEBENCH,), _bigcodebench_instruct),
]
