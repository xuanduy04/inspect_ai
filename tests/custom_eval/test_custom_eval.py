import json
import math
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from custom_eval.answer import extract_answer
from custom_eval.benchmarks import BuildContext
from custom_eval.benchmarks._code import extract_code, has_code_block
from custom_eval.benchmarks.code_tasks import humaneval_program, lcb_prompt
from custom_eval.benchmarks.if_tasks import _clean_kwargs, follow_instructions
from custom_eval.config import (
    ConfigError,
    exp_name,
    load_config,
    repeats,
    save_config,
    system_prompt,
    validate_config,
)
from custom_eval.download import DataMissingError, DataSpec, ensure_data
from custom_eval.model import api_base, generate_config
from custom_eval.results import (
    clustered_stderr,
    create_run_dir,
    model_dir_name,
    output_order,
    ratio_stderr,
    run_dir_name,
)

_CTX = BuildContext(Path("/data"), None, None)
"""Build context for result computations that read no dataset files."""


def _config(**overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "url": "https://h:8000/v1",
        "benchmark_system_prompts": {"default": "Put the answer in <answer></answer>."},
        "data_dir": "/data",
        "output_dir": "/out",
        "max_generation_workers": 8,
        "max_score_workers": 4,
        "benchmarks": ["aime24"],
    }
    config.update(overrides)
    return config


@pytest.mark.parametrize(
    "text,open_marker,close_marker,expected",
    [
        ("<answer>1</answer> then <answer>2</answer>", "<answer>", "</answer>", "2"),
        ("no tags here, \\boxed{3}", "<answer>", "</answer>", None),
        ("<answer>unterminated", "<answer>", "</answer>", None),
        ("<answer>1</answer> <answer>2", "<answer>", "</answer>", None),
        ("x \\boxed{\\frac{1}{2}} y", "\\boxed{", "}", "\\frac{1}{2}"),
        ("\\boxed{1} and \\boxed{\\{a, b\\}}", "\\boxed{", "}", "\\{a, b\\}"),
        ("\\boxed{\\frac{1}{2}", "\\boxed{", "}", None),
        ("Answer: 42", "Answer:", "", " 42"),
        ("### 1 ### 2 ###", "###", "###", " 2 "),
        ("### 1", "###", "###", None),
        ("<answer></answer>", "<answer>", "</answer>", ""),
    ],
)
def test_extract_answer(
    text: str, open_marker: str, close_marker: str, expected: str | None
) -> None:
    assert extract_answer(text, open_marker, close_marker) == expected


def test_extract_code_last_fenced_block() -> None:
    text = "```python\na = 1\n```\ntext\n```\nb = 2\n```"
    assert extract_code(text) == "b = 2"
    assert extract_code("def f():\n    return 1") == "def f():\n    return 1"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("```python\na = 1\n```", True),
        ("Here:\n```\na = 1\n```\nDone.", True),
        ("```python\na = 1\n```\ntext\n```\nb = 2\n```", True),
        ("def f():\n    return 1", False),
        ("```python\na = 1", False),  # unterminated block
        ("a = 1 ```b``` c", False),  # two fences on one line: not a block
    ],
)
def test_has_code_block_counts_fence_lines(text: str, expected: bool) -> None:
    # True exactly when extract_code takes the code from a fenced block
    assert has_code_block(text) is expected
    assert (extract_code(text) != text) is expected


def test_humaneval_program_body_and_full_function() -> None:
    prompt = 'def f(x):\n    """Doc."""\n'
    body = "    return x + 1\n"
    assert humaneval_program(prompt, "f", "def check(c): pass", body).startswith(
        prompt + body
    )
    full = "def f(x):\n    return x + 1\n"
    program = humaneval_program(prompt, "f", "def check(c): pass", full)
    assert program.index(full) > program.index(prompt)
    assert program.rstrip().endswith("check(f)")


def test_pyexec_runs_programs_like_the_official_graders(tmp_path: Path) -> None:
    # human-eval and EvalPlus run code with exec(code, {}): an answer's own
    # `if __name__ == "__main__":` block (e.g. unittest.main()) does not run.
    # Code that exits before the end, or fails an assert, still fails.
    import subprocess
    import sys

    def passes(program: str) -> bool:
        path = tmp_path / "program.py"
        path.write_text(program)
        result = subprocess.run(
            [sys.executable, "-m", "custom_eval._pyexec", str(path), "TOKEN"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return result.returncode == 0 and "TOKEN" in result.stdout.split()

    main_block = "if __name__ == '__main__':\n    raise SystemExit(1)\n"
    assert passes(f"def f():\n    return 1\n\n{main_block}\nassert f() == 1\n")
    assert not passes("import sys\nsys.exit(0)\nassert True\n")
    assert not passes("assert 1 == 2\n")


def test_humaneval_plus_find_zero_fix() -> None:
    from custom_eval.benchmarks.code_tasks import humaneval_plus_test

    shipped = (
        "import math\n"
        "def _poly(xs, x):\n"
        "    return sum([c * math.pow(x, i) for i, c in enumerate(xs)])\n"
        "def check(candidate):\n"
        "    inputs = [[[-6, 11, -6, 1]], [[1, 2]]]\n"
        "    for i, inp in enumerate(inputs):\n"
        "        assert _poly(*candidate(*inp), inp) <= 0.0001\n"
    )
    fixed = humaneval_plus_test("HumanEval/32", shipped)
    assert humaneval_plus_test("HumanEval/0", shipped) == shipped
    namespace: dict[str, object] = {}
    exec(fixed, namespace)
    check = namespace["check"]
    assert callable(check)
    roots = {(-6, 11, -6, 1): 2.0, (1, 2): -0.5}
    check(lambda xs: roots[tuple(xs)])  # true roots pass
    with pytest.raises(AssertionError):
        check(lambda xs: 0.0)  # not a root
    with pytest.raises(ValueError):
        humaneval_plus_test("HumanEval/32", "def check(candidate): pass")


def test_lcb_variants_registered() -> None:
    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.benchmarks.code_tasks import LCB_VARIANTS

    assert [v.name for v in LCB_VARIANTS] == ["lcb_v5", "lcb_v6"]
    assert [name for name in BENCHMARKS if name.startswith("lcb")] == [
        "lcb_v5",
        "lcb_v6",
    ]


def test_lcb_v5_v6_are_whole_releases() -> None:
    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.benchmarks.code_tasks import (
        LCB_V1,
        LCB_V2,
        LCB_V3,
        LCB_V4,
        LCB_V5,
        LCB_V6,
        LCB_VARIANTS,
    )

    release_v5 = (LCB_V1, LCB_V2, LCB_V3, LCB_V4, LCB_V5)
    variants = {v.name: v for v in LCB_VARIANTS}
    for name, data in (("lcb_v5", release_v5), ("lcb_v6", (*release_v5, LCB_V6))):
        assert variants[name].data == data
        assert BENCHMARKS[name].data == data


def test_lcb_v5_v6_build_every_problem_of_the_release(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from custom_eval.benchmarks import BENCHMARKS, BuildContext

    # one problem per release folder; v4 also holds an older contest, as the
    # real v4 does, and nothing is cut by date
    dates = {
        "v1": ["2023-05-07T00:00:00"],
        "v2": ["2024-03-09T00:00:00"],
        "v3": ["2024-06-01T00:00:00"],
        "v4": ["2023-08-26T00:00:00", "2024-10-05T00:00:00"],
        "v5": ["2025-01-04T00:00:00"],
        "v6": ["2025-04-06T00:00:00"],
    }
    tests = json.dumps([{"input": "1\n", "output": "1\n", "testtype": "stdin"}])
    for folder, contest_dates in dates.items():
        rows = [
            {
                "question_title": "t",
                "question_content": f"{folder} problem {i}",
                "platform": "atcoder",
                "question_id": f"{folder}_{i}",
                "contest_id": "c",
                "contest_date": contest_date,
                "starter_code": "",
                "difficulty": "easy",
                "public_test_cases": tests,
                "private_test_cases": tests,
                "metadata": "{}",
            }
            for i, contest_date in enumerate(contest_dates)
        ]
        path = tmp_path / "lighteval/code_generation_lite" / folder / "test.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
    ctx = BuildContext(tmp_path, None, None)

    release_v5 = ["v1_0", "v2_0", "v3_0", "v4_0", "v4_1", "v5_0"]
    for name, ids in (("lcb_v5", release_v5), ("lcb_v6", [*release_v5, "v6_0"])):
        task = BENCHMARKS[name].build(ctx)
        assert task.name == name
        assert [sample.id for sample in task.dataset] == ids
        assert all(sample.metadata["n_tests"] == 2 for sample in task.dataset)


def test_lcb_prompt_has_no_delimiter_instruction() -> None:
    assert "delimiters" not in lcb_prompt("Q", "")
    assert "delimiters" not in lcb_prompt("Q", "class Solution: pass")
    assert "class Solution: pass" in lcb_prompt("Q", "class Solution: pass")


CF_PROMPT = (
    "You are an expert competitive programmer.\n\n"
    "Put your final solution within a single code block:\n```python\n"
    "<your code here>\n```\n\nExecution time limit: 1.0 seconds\n"
)


def test_codeforces_prompt_drops_the_format_instruction() -> None:
    from custom_eval.benchmarks.code_tasks import codeforces_prompt

    assert codeforces_prompt(CF_PROMPT) == (
        "You are an expert competitive programmer.\n\n"
        "Execution time limit: 1.0 seconds\n"
    )
    with pytest.raises(ValueError):
        codeforces_prompt("no instruction")


def test_codeforces_builds_and_grades_with_official_then_generated_tests(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    import pyarrow as pa
    import pyarrow.parquet as pq

    from custom_eval.benchmarks import BENCHMARKS

    def row(pid: str, language: str, checker: str | None, n_gen: int) -> dict:
        return {
            "id": pid,
            "contest_id": "2063",
            "language": language,
            "prompt": CF_PROMPT + pid,
            "time_limit": 1.0,
            "memory_limit": 256.0,
            "input_mode": "stdio",
            "interaction_format": None,
            "generated_checker": checker,
            "official_tests": [{"input": "1 2\r\n", "output": "3\r\n"}],
            "generated_tests": n_gen,
            "rating": 800,
        }

    # B accepts any output that starts with the sum (a checker, as for
    # problems with several correct answers)
    checker = (
        "import sys\n"
        "i, c, s = (open(p).read().split() for p in sys.argv[1:4])\n"
        "print(1 if s[:1] == c[:1] else 0)\n"
    )
    rows = [
        row("2063/A", "python", None, 2),
        row("2063/A", "cpp", None, 2),
        row("2063/B", "python", checker, 0),
    ]
    root = tmp_path / "open-r1/codeforces"
    (root / "verifiable-prompts").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(rows), root / "verifiable-prompts/test-0.parquet"
    )
    (root / "generated_tests").mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"problem_id": "2063/A", "input": "5 5\n", "output": "10\n"},
                {"problem_id": "2063/A", "input": "2 -7\n", "output": "-5\n"},
            ]
        ),
        root / "generated_tests/test_cases_2063.parquet",
    )
    task = BENCHMARKS["codeforces"].build(BuildContext(tmp_path, None, None))
    samples = list(task.dataset)
    assert [s.id for s in samples] == ["2063/A", "2063/B"]
    assert [s.metadata["n_tests"] for s in samples] == [3, 1]
    assert "single code block" not in str(samples[0].input)

    def grade(sample_index: int, code: str) -> dict:
        (tmp_path / "solution.py").write_text(code)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "custom_eval._vendor.codeforces.check",
                samples[sample_index].metadata["problem_path"],
                "solution.py",
                "result.json",
            ],
            cwd=tmp_path,
            check=True,
        )
        return json.loads((tmp_path / "result.json").read_text())

    add = "a, b = map(int, input().split())\nprint(a + b)\n"
    assert grade(0, add)["passed"]
    assert grade(0, add + "exit()\n")["passed"]
    wrong = grade(0, "a, b = map(int, input().split())\nprint(abs(a + b))\n")
    assert (wrong["passed"], wrong["tests_passed"], wrong["failure"]["test"]) == (
        False,
        2,
        2,
    )
    assert not grade(0, "while True:\n    pass\n")["passed"]
    assert not grade(0, "")["passed"]
    assert grade(1, add.replace("print(a + b)", "print(a + b, 'extra')"))["passed"]
    assert not grade(1, "print(4)\n")["passed"]


@pytest.mark.parametrize(
    "output,expected,match",
    [
        (b"1 2\n3\n", b"1\n2 3", True),
        (b"  YES\r\n", b"yes\n", True),
        (b"0.333333", b"0.33333333", True),
        (b"0.3333", b"0.33333333", False),
        (b"1e-6", b"0", True),
        (b"+3", b"3.000001", True),
        (b"3", b"4", False),
        (b"abc", b"abd", False),
        (b"1 2", b"1 2 3", False),
        (b"", b"\n", True),
        (b"\xc3\x84", b"\xc3\xa4", False),
        (b"1\x0c2", b"1 2", False),
    ],
)
def test_code_contests_outputs_match(
    output: bytes, expected: bytes, match: bool
) -> None:
    from custom_eval._ccexec import outputs_match

    assert outputs_match(output, expected) is match


def test_code_contests_cpu_limit_is_whole_seconds() -> None:
    from custom_eval._ccexec import cpu_limit_seconds

    assert [cpu_limit_seconds(t) for t in (0.5, 1.0, 2.5, 10.0)] == [1, 1, 2, 10]


@pytest.mark.parametrize(
    "code,status,tests_passed",
    [
        ("print(sum(map(int, input().split())))", "passed", 2),
        (
            "a, b = map(int, input().split())\nprint(a + b)\nexit()\nprint(0)",
            "passed",
            2,
        ),
        (
            "def main():\n    print(sum(map(int, input().split())))\n\n\n"
            "if __name__ == '__main__':\n    main()",
            "passed",
            2,
        ),
        (
            "a, b = map(int, input().split())\nprint(a + b if a < 5 else 0)",
            "wrong_answer",
            1,
        ),
        ("print(sum(map(int, input().split())))\nraise ValueError", "error", 0),
        ("print(sum(map(int, input().split())))\nwhile True: pass", "killed", 0),
        ("print(", "compile_error", 0),
        ("x = bytearray(600 << 20)\nprint(3)", "error", 0),
    ],
)
def test_code_contests_runner(
    tmp_path: Path, code: str, status: str, tests_passed: int
) -> None:
    from custom_eval._ccexec import check

    code_path = tmp_path / "solution.py"
    code_path.write_text(code)
    problem = {
        "tests": [["1 2\n", "3\n"], ["5 6\n", "11\n"]],
        "time_limit_s": 1.0,
        "memory_limit_bytes": 256_000_000,
    }
    result = check(problem, str(code_path), tmp_path)
    assert result["status"] == status
    assert result["passed"] is (status == "passed")
    assert result["tests_passed"] == tests_passed
    assert result["n_tests"] == 2


def test_code_contests_build(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from custom_eval.benchmarks import BENCHMARKS, BuildContext
    from custom_eval.benchmarks.code_tasks import CODE_CONTESTS_INSTRUCTION

    def tests(*pairs: tuple[str, str]) -> dict[str, list[str]]:
        return {"input": [i for i, _ in pairs], "output": [o for _, o in pairs]}

    row = {
        "name": "1_A. P",
        "description": "Add two numbers.",
        "public_tests": tests(("1 2\n", "3\n")),
        "private_tests": tests(("5 6\n", "11\n")),
        "generated_tests": tests(("0 0\n", "0\n"), ("7 1\n", "8\n")),
        "cf_rating": 800,
        "cf_tags": ["math"],
        "difficulty": 7,
        "time_limit": {"seconds": 2, "nanos": 500000000},
        "memory_limit_bytes": 256000000,
        "input_file": "",
        "output_file": "",
        "solutions": {"language": [3], "solution": ["print(0)"]},
    }
    for split, name in (("test", "code_contests"), ("valid", "code_contests_valid")):
        path = (
            tmp_path / "deepmind/code_contests/data" / f"{split}-00000-of-00001.parquet"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([row]), path)
        task = BENCHMARKS[name].build(BuildContext(tmp_path, None, None))
        assert task.name == name
        [sample] = list(task.dataset)
        assert sample.id == "1_A. P"
        assert sample.input == f"Add two numbers.\n\n{CODE_CONTESTS_INSTRUCTION}"
        assert sample.metadata is not None
        assert sample.metadata["n_tests"] == 4
        assert sample.metadata["time_limit_s"] == 2.5
        problem = json.loads(Path(sample.metadata["problem_path"]).read_text())
        assert problem == {
            "tests": [
                ["1 2\n", "3\n"],
                ["5 6\n", "11\n"],
                ["0 0\n", "0\n"],
                ["7 1\n", "8\n"],
            ],
            "time_limit_s": 2.5,
            "memory_limit_bytes": 256000000,
        }
        assert BENCHMARKS[name].label == "pass@1"


def _bigcodebench_row(task_id: str) -> dict[str, str]:
    return {
        "task_id": task_id,
        "complete_prompt": "import os\ndef task_func():\n    \"\"\"Doc.\"\"\"\n",
        "instruct_prompt": "Return 1.\nYou should write self-contained code starting with:\n```\nimport os\ndef task_func():\n```",
        "canonical_solution": "    return 1\n",
        "code_prompt": "import os\ndef task_func():\n",
        "test": "import unittest\nclass TestCases(unittest.TestCase):\n    def test_one(self):\n        self.assertEqual(task_func(), 1)\n",
        "entry_point": "task_func",
        "doc_struct": "{}",
        "libs": "['os']",
    }


def test_bigcodebench_prompt_is_the_official_chat_prompt() -> None:
    from custom_eval.benchmarks.code_tasks import bigcodebench_prompt

    # make_raw_chat_prompt (instruct split, no tokenizer)
    assert bigcodebench_prompt("\nWrite it.\n```\ndef task_func():\n```\n") == (
        "Please provide a self-contained Python script that solves the following "
        "problem in a markdown code block:\nWrite it.\n```\ndef task_func():\n```\n"
    )


def test_bigcodebench_solution_is_calibrated() -> None:
    from custom_eval.benchmarks.code_tasks import bigcodebench_solution

    # evaluate.py with calibrated=True: code_prompt + "\n    pass\n" + solution
    assert bigcodebench_solution("import os\ndef task_func():\n", "x = 1") == (
        "import os\ndef task_func():\n\n    pass\nx = 1"
    )


def test_bigcodebench_instruct_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import pyarrow as pa
    import pyarrow.parquet as pq

    from custom_eval.benchmarks import BENCHMARKS, code_tasks

    # only the official file version is read
    folder = tmp_path / "bigcode/bigcodebench/data"
    folder.mkdir(parents=True)
    rows = [_bigcodebench_row("BigCodeBench/0"), _bigcodebench_row("BigCodeBench/1")]
    pq.write_table(pa.Table.from_pylist(rows), folder / "v0.1.4-00000-of-00001.parquet")
    pq.write_table(
        pa.Table.from_pylist([_bigcodebench_row("old")]),
        folder / "v0.1.3-00000-of-00001.parquet",
    )
    benchmark = BENCHMARKS["bigcodebench_instruct"]
    with pytest.raises(ConfigError, match="bigcodebench_python: required"):
        benchmark.build(BuildContext(tmp_path, None, None))
    monkeypatch.setattr(code_tasks, "BIGCODEBENCH_IMPORT_CHECK", "import sys")
    task = benchmark.build(BuildContext(tmp_path, None, sys.executable))
    samples = list(task.dataset)
    assert [s.id for s in samples] == ["BigCodeBench/0", "BigCodeBench/1"]
    assert samples[0].input == code_tasks.bigcodebench_prompt(rows[0]["instruct_prompt"])
    assert samples[0].metadata is not None
    assert samples[0].metadata["code_prompt"] == rows[0]["code_prompt"]
    assert Path(samples[0].metadata["test_path"]).read_text("utf-8") == rows[0]["test"]
    assert benchmark.headline == "pass" and benchmark.has_format


def test_check_bigcodebench_python_rejects(tmp_path: Path) -> None:
    import sys

    from custom_eval.benchmarks.code_tasks import check_bigcodebench_python

    with pytest.raises(ConfigError, match="required by bigcodebench_instruct"):
        check_bigcodebench_python(None)
    with pytest.raises(ConfigError, match="build_bigcodebench_env.sh"):
        check_bigcodebench_python(str(tmp_path / "missing" / "python"))
    # an interpreter without the test libraries
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\nexec {sys.executable} -c 'import no_such_lib'\n")
    fake.chmod(0o755)
    with pytest.raises(ConfigError, match="cannot run"):
        check_bigcodebench_python(str(fake))


def test_validate_config_bigcodebench_python() -> None:
    config = validate_config(_config(bigcodebench_python="/env/venv/bin/python"))
    assert config["bigcodebench_python"] == "/env/venv/bin/python"
    with pytest.raises(ConfigError):
        validate_config(_config(bigcodebench_python=3))


@pytest.mark.skipif(
    "BIGCODEBENCH_PYTHON" not in os.environ,
    reason="set BIGCODEBENCH_PYTHON to a Python built by build_bigcodebench_env.sh",
)
@pytest.mark.parametrize(
    "code,status",
    [
        ("def task_func():\n    return 1", "pass"),
        ("def task_func():\n    return 2", "fail"),
        # exit() is disabled, as officially: the TypeError fails the test
        ("def task_func():\n    exit(0)", "fail"),
        # the 240 s alarm raises inside the test, an error: officially "fail"
        ("def task_func():\n    import time\n    time.sleep(300)", "fail"),
        # a process the code leaves behind neither blocks nor outlives the runner
        (
            "def task_func():\n    import time\n    if os.fork() == 0:\n        time.sleep(1000)\n    return 1",
            "pass",
        ),
        # the prompt's imports are there (calibration); __main__ blocks do not run
        (
            "def task_func():\n    return len(os.sep)\nif __name__ == '__main__':\n    raise SystemExit(1)",
            "pass",
        ),
    ],
)
def test_bigcodebench_runner(tmp_path: Path, code: str, status: str) -> None:
    import subprocess

    from custom_eval.benchmarks._code import BIGCODEBENCH_CHECK
    from custom_eval.benchmarks.code_tasks import bigcodebench_solution

    row = _bigcodebench_row("BigCodeBench/0")
    (tmp_path / "test.py").write_text(row["test"], "utf-8")
    (tmp_path / "solution.py").write_text(
        bigcodebench_solution(row["code_prompt"], code), "utf-8"
    )
    subprocess.run(
        [
            os.environ["BIGCODEBENCH_PYTHON"],
            "-I",
            str(BIGCODEBENCH_CHECK),
            "test.py",
            "task_func",
            "solution.py",
            "result.json",
        ],
        cwd=tmp_path,
        timeout=400,
    )
    result = json.loads((tmp_path / "result.json").read_text("utf-8"))
    assert result["status"] == status
    assert (result["details"] == {}) == (status == "pass")


def test_repeats_per_benchmark() -> None:
    names = ["aime24", "aime26", "math500"]
    # without `repeats`, every benchmark gets 1
    config = validate_config(_config(benchmarks=names))
    assert [repeats(config, b) for b in names] == [1, 1, 1]
    # a benchmark's own count, else `default`
    config = validate_config(
        _config(benchmarks=names, repeats={"default": 8, "aime26": 32})
    )
    assert [repeats(config, b) for b in names] == [8, 32, 8]
    # without `default`, a benchmark not listed gets 1
    config = validate_config(_config(benchmarks=names, repeats={"aime26": 32}))
    assert [repeats(config, b) for b in names] == [1, 32, 1]
    config = validate_config(_config(benchmarks=names, repeats={}))
    assert [repeats(config, b) for b in names] == [1, 1, 1]


def test_system_prompt_per_benchmark() -> None:
    config = validate_config(
        _config(
            benchmarks=["aime24", "ifeval", "ifbench"],
            benchmark_system_prompts={
                "default": "Put the answer in <answer></answer>.",
                "ifeval": "Follow the instructions.",
                "ifbench": None,
            },
        )
    )
    assert system_prompt(config, "aime24") == "Put the answer in <answer></answer>."
    assert system_prompt(config, "ifeval") == "Follow the instructions."
    assert system_prompt(config, "ifbench") is None
    # with only `default`, every benchmark gets it
    config = validate_config(_config(benchmarks=["aime24", "ifeval"]))
    assert system_prompt(config, "ifeval") == "Put the answer in <answer></answer>."
    # a null default sends no system message
    config = validate_config(
        _config(
            benchmarks=["aime24", "ifeval"],
            benchmark_system_prompts={"default": None, "ifeval": "Follow."},
        )
    )
    assert system_prompt(config, "aime24") is None
    assert system_prompt(config, "ifeval") == "Follow."


def test_example_configs() -> None:
    from custom_eval.benchmarks import code_tasks, math_tasks

    examples = Path(__file__).parents[2] / "examples" / "custom_eval"
    base = (
        "You are a helpful assistant. The user will ask you a question and you "
        "the assistant will solve it. The assistant first thinks about the "
        "reasoning process internally and then provides the user with the answer."
    )
    math = (
        f"{base}\nThe response must state the final answer exactly once, fully "
        "enclosed in \\boxed{}, with nothing but the final answer inside it, "
        'e.g. "The answer to 1+1 is \\boxed{2}".'
    )
    code = (
        f"{base}\nPut the complete solution code in the last code block of the "
        "response, fully enclosed between two ``` lines, with nothing but the "
        "code inside it."
    )
    config = load_config(examples / "config.yaml", {})
    assert "answer" not in config
    # the default is the instruction-following prompt
    assert config["benchmark_system_prompts"]["default"] == base
    math_names = [b.name for b in math_tasks.BENCHMARKS]
    code_names = [b.name for b in code_tasks.BENCHMARKS]
    assert {"minerva_math", "olympiadbench"} <= set(config["benchmarks"])
    for benchmark in config["benchmarks"]:
        prompt = system_prompt(config, benchmark)
        if benchmark in math_names:
            assert prompt == math, benchmark
        elif benchmark in code_names:
            assert prompt == code, benchmark
        else:
            assert benchmark in ("ifeval", "ifbench")
            assert prompt == base, benchmark
    # 8 repeats, 32 for AIME 2024-2026
    assert {b: repeats(config, b) for b in config["benchmarks"]} == {
        b: 32 if b in ("aime24", "aime25", "aime26") else 8
        for b in config["benchmarks"]
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"unknown": 1},
        {"system_prompt": "the key's old name"},
        {"default_system_prompt": "now benchmark_system_prompts.default"},
        {"benchmark_system_prompts": ["aime24"]},
        {"benchmark_system_prompts": None},
        {"benchmark_system_prompts": {"aime24": "no default"}},
        {"benchmark_system_prompts": {"default": "d", "ifeval": "not in benchmarks"}},
        {"benchmark_system_prompts": {"default": "d", "aime24": 1}},
        {"benchmark_system_prompts": {"default": 1}},
        {"max_generation_workers": 0},
        {"max_generation_workers": True},
        {"max_score_workers": 0},
        {"max_score_workers": True},
        {"max_judge_workers": 0},
        {"max_judge_workers": True},
        {"max_judge_workers": "8"},
        {"max_connections": 8},
        {"repeats": 4},  # a count per benchmark, in a map
        {"repeats": None},
        {"repeats": {"default": 0}},
        {"repeats": {"aime24": 0}},
        {"repeats": {"default": True}},
        {"repeats": {"default": 2.0}},
        {"repeats": {"default": "8"}},
        {"repeats": {"default": 2, "ifeval": 2}},  # not in benchmarks
        {"benchmarks": []},
        {"benchmarks": ["a", "a"]},
        {"sampling": {"n": 4}},
        {"judge": {"url": "u", "prompt": "p", "answer": ["<v>", "</v>"]}},
        # the judge's prompt is hard-coded per judged benchmark
        {"judge": {"url": "u", "prompt": "p"}},
        {"judge": {"model": "m"}},
        {"judge": {"url": "u", "sampling": {"n": 2}}},
    ],
)
def test_validate_config_rejects(overrides: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        validate_config(_config(**overrides))


@pytest.mark.parametrize(
    "answer", [["<answer>", "</answer>"], ["\\boxed{", "}"], ["<answer>"], None]
)
def test_validate_config_accepts_deprecated_answer(answer: object) -> None:
    # deprecated and ignored: any value is accepted
    assert validate_config(_config(answer=answer))["answer"] == answer


@pytest.mark.parametrize(
    "key", ["benchmark_system_prompts", "max_generation_workers", "max_score_workers"]
)
def test_validate_config_missing_key(key: str) -> None:
    config = _config()
    del config[key]
    with pytest.raises(ConfigError):
        validate_config(config)


def test_exp_name_defaults_to_empty() -> None:
    assert exp_name(validate_config(_config())) == ""
    assert exp_name(validate_config(_config(exp_name=None))) == ""
    assert exp_name(validate_config(_config(exp_name=""))) == ""
    assert exp_name(validate_config(_config(exp_name="sft-a"))) == "sft-a"
    with pytest.raises(ConfigError):
        validate_config(_config(exp_name=1))


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("Qwen/Qwen3-8B", "qwen-qwen3-8b"),
        ("zai-org/GLM-4.7-Flash", "zai-org-glm-4-7-flash"),
        ("unsloth/Magistral-Small-2507", "unsloth-magistral-small-2507"),
        ("/ckpt/Qwen3_8B.sft/step-100/", "ckpt-qwen3-8b-sft-step-100"),
    ],
)
def test_model_dir_name(model_id: str, expected: str) -> None:
    assert model_dir_name(model_id) == expected


def test_run_dir_name() -> None:
    started = datetime(2026, 11, 25, 9, 5, 7, tzinfo=UTC)
    assert run_dir_name("", "Qwen/Qwen3-8B", started) == (
        "qwen-qwen3-8b-20261125-09_05_07"
    )
    assert run_dir_name("sft-a", "Qwen/Qwen3-8B", started) == (
        "sft-a-qwen-qwen3-8b-20261125-09_05_07"
    )


def test_run_dir_names_sort_by_start_time() -> None:
    # zero-padded, largest unit first, 24-hour clock
    starts = [
        datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC),
        datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        datetime(2026, 1, 1, 9, 59, 59, tzinfo=UTC),
        datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC),
        datetime(2026, 1, 1, 13, 0, 0, tzinfo=UTC),
        datetime(2026, 1, 10, 0, 0, 0, tzinfo=UTC),
        datetime(2026, 10, 1, 0, 0, 0, tzinfo=UTC),
    ]
    for prefix in ("", "sft-a"):
        names = [run_dir_name(prefix, "Qwen/Qwen3-8B", s) for s in starts]
        assert sorted(names) == names


def test_create_run_dir_takes_the_next_second_when_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_eval import results

    # local time, as create_run_dir reads it
    start = datetime(2026, 11, 25, 9, 5, 7).astimezone()
    clock = iter([start, start, start + timedelta(seconds=1)])

    class Clock:
        @staticmethod
        def now() -> datetime:
            return next(clock)

    monkeypatch.setattr(results, "datetime", Clock)
    first = create_run_dir(tmp_path / "out", "", "Qwen/Qwen3-8B")
    second = create_run_dir(tmp_path / "out", "", "Qwen/Qwen3-8B")
    assert first.name == "qwen-qwen3-8b-20261125-09_05_07"
    assert second.name == "qwen-qwen3-8b-20261125-09_05_08"


def test_create_run_dir_spammed_runs_get_their_own_folders(tmp_path: Path) -> None:
    folders = [create_run_dir(tmp_path / "out", "", "Qwen/Qwen3-8B") for _ in range(3)]
    assert all(f.is_dir() for f in folders)
    names = [f.name for f in folders]
    assert len(set(names)) == 3 and sorted(names) == names


def test_check_resume(tmp_path: Path) -> None:
    from custom_eval.cli import check_resume

    # as `run` passes it: `model` is the served model id
    config = validate_config(_config(model="m"))
    with pytest.raises(ConfigError):  # not a run folder
        check_resume(config, tmp_path)
    save_config(config, tmp_path / "config.yaml")
    check_resume(config, tmp_path)
    # where new runs go, the server URL and the worker counts may change
    moved = _config(
        model="m",
        url="https://other:8000",
        output_dir="/elsewhere",
        exp_name="x",
        max_generation_workers=1,
        max_score_workers=1,
    )
    check_resume(validate_config(moved), tmp_path)
    # the deprecated `answer` is ignored, so it may change
    check_resume(validate_config(_config(model="m", answer=["<a>", "</a>"])), tmp_path)
    for changed in (
        {"benchmark_system_prompts": {"default": "other"}},
        {
            "benchmark_system_prompts": {
                "default": "Put the answer in <answer></answer>.",
                "aime24": "other",
            }
        },
        {"repeats": {"default": 2}},
    ):
        with pytest.raises(ConfigError):
            check_resume(validate_config(_config(model="m", **changed)), tmp_path)
    # one benchmark's repeats changed
    counted = tmp_path / "counted"
    counted.mkdir()
    config = validate_config(_config(model="m", repeats={"default": 2, "aime24": 4}))
    save_config(config, counted / "config.yaml")
    check_resume(config, counted)
    with pytest.raises(ConfigError, match=r"changed: repeats\)"):
        check_resume(
            validate_config(_config(model="m", repeats={"default": 2, "aime24": 8})),
            counted,
        )
    # the server now serves another model
    with pytest.raises(ConfigError, match=r"changed: model \(m -> other\)"):
        check_resume(validate_config(_config(model="other")), tmp_path)


def test_load_config_overrides(tmp_path: Path) -> None:
    import yaml

    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(_config()))
    config = load_config(path, {"url": "https://other:8000", "model": "m"})
    assert config["url"] == "https://other:8000"
    assert config["model"] == "m"
    assert load_config(path, {}) == _config()
    # with --url, the file may leave `url` out
    without_url = _config()
    del without_url["url"]
    path.write_text(yaml.safe_dump(without_url))
    assert load_config(path, {"url": "https://h:8000"})["url"] == "https://h:8000"
    with pytest.raises(ConfigError):
        load_config(path, {})


def test_cli_url_and_model_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import yaml

    from custom_eval import cli

    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(_config()))
    seen: list[dict[str, object]] = []

    def fake_run(config: dict[str, object], resume_dir: object, console: object) -> int:
        seen.append(config)
        return 0

    monkeypatch.setattr(cli, "run", fake_run)
    for flags in (
        ["-u", "https://u:1", "-m", "m"],
        ["--url", "https://u:1", "--model", "m"],
        ["https://u:1", "-m", "m"],  # the URL as the argument after the config
    ):
        monkeypatch.setattr(sys, "argv", ["custom-eval", str(path), *flags])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        assert exit_info.value.code == 0
        assert seen[-1]["url"] == "https://u:1" and seen[-1]["model"] == "m"
    monkeypatch.setattr(sys, "argv", ["custom-eval", str(path)])
    with pytest.raises(SystemExit):
        cli.main()
    assert seen[-1]["url"] == "https://h:8000/v1" and "model" not in seen[-1]
    # a URL argument and -u together: refused before anything runs
    runs = len(seen)
    argv = ["custom-eval", str(path), "https://u:1", "-u", "https://u:2"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2 and len(seen) == runs


def test_save_config_round_trip(tmp_path: Path) -> None:
    import yaml

    prompts = [
        "line 1\nline 2",
        "blank line\n\nafter it\n",
        "  leading spaces\ntrailing spaces  \nend",
        "tab\there\r\nwindows line\n\n\n",
        "{name} {answer} /etc/passwd # not a comment: - [x]",
        "ünïcödé ± 中文\n",
        "",
        "yes",
        "1.5",
        None,
    ]
    names = [f"b{i}" for i in range(len(prompts))]
    config = validate_config(
        _config(
            model="Qwen/Qwen3-8B",
            benchmark_system_prompts={
                "default": "You are helpful.\nAnswer in <answer></answer>.",
                **dict(zip(names, prompts, strict=True)),
            },
            benchmarks=names,
            answer=["\\boxed{", "}"],
            exp_name=None,
            repeats={"default": 3, "b0": 32},
            sampling={
                "temperature": 0.6,
                "top_k": 0,
                "seed": 0,
                "stop": ["</s>", "\n\n"],
                "chat_template_kwargs": {"enable_thinking": True},
            },
            judge={
                "url": "u",
                "model": "Qwen/Qwen3-32B",
                "sampling": {"temperature": 0.6, "seed": 7},
            },
            max_judge_workers=16,
        )
    )
    path = tmp_path / "config.yaml"
    save_config(config, path)
    assert load_config(path, {}) == config
    text = path.read_text(encoding="utf-8")
    # keys in `RunConfig` order, multi-line strings as block literals
    assert list(yaml.safe_load(text))[:3] == [
        "url",
        "model",
        "benchmark_system_prompts",
    ]
    assert "benchmark_system_prompts:\n  default: |-\n    You are helpful.\n" in text
    assert "repeats:\n  default: 3\n  b0: 32\n" in text


def test_output_order_is_repeat_major_in_dataset_order() -> None:
    from inspect_ai.log import EvalSample

    dataset_ids: list[int | str | None] = ["b", "a", "c"]
    samples = [
        EvalSample(id=i, epoch=e, input="q", target="t")
        for e in (2, 1)
        for i in ("c", "a", "b")
    ]
    ordered = [(s.epoch, s.id) for s in output_order(samples, dataset_ids)]
    assert ordered == [(1, "b"), (1, "a"), (1, "c"), (2, "b"), (2, "a"), (2, "c")]
    # line k is the same problem whatever the number of repeats
    one_repeat = [s for s in samples if s.epoch == 1]
    assert [s.id for s in output_order(one_repeat, dataset_ids)] == ["b", "a", "c"]


def test_generate_config_split() -> None:
    config = generate_config(
        {
            "temperature": 0.6,
            "top_k": 20,
            "stop": "</s>",
            "chat_template_kwargs": {"a": 1},
        },
        16,
    )
    assert config.temperature == 0.6
    assert config.stop_seqs == ["</s>"]
    assert config.extra_body == {"top_k": 20, "chat_template_kwargs": {"a": 1}}
    assert config.max_connections == 16
    empty = generate_config({}, None)
    assert empty.temperature is None and empty.max_tokens is None
    assert empty.extra_body is None and empty.seed is None


def test_pool_limits_raise_inspects_pool_to_max_generation_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from custom_eval.model import NoAuthVLLMAPI, pool_limits
    from inspect_ai.model import GenerateConfig

    monkeypatch.delenv("INSPECT_HTTP_POOL_CONNECTIONS", raising=False)
    monkeypatch.delenv("INSPECT_HTTP_POOL_KEEPALIVE_CONNECTIONS", raising=False)
    assert pool_limits(None).max_connections == 1000
    assert pool_limits(256).max_connections == 1000  # never lowered
    raised = pool_limits(100_000)
    assert raised.max_connections == raised.max_keepalive_connections == 100_000
    monkeypatch.setenv("INSPECT_HTTP_POOL_CONNECTIONS", "5000")
    assert pool_limits(256).max_connections == 5000
    assert pool_limits(100_000).max_connections == 100_000

    # the evaluated model's client is built with them
    api = object.__new__(NoAuthVLLMAPI)
    api._init_config = GenerateConfig(max_connections=100_000)
    client = api._create_http_client()
    assert client._transport._kwargs["limits"].max_connections == 100_000


async def test_judge_cap_is_separate_from_the_evaluated_models_at_one_url() -> None:
    from contextlib import AsyncExitStack

    import anyio

    from custom_eval.cli import GENERATION_POOL
    from custom_eval.judge import judge_model
    from custom_eval.model import connect_model
    from inspect_ai.model import Model

    # judge and evaluated model served at the same URL: a self-judging run
    url = "http://separate-judge-cap:8000"
    evaluated = connect_model(url, "m", {}, 3, GENERATION_POOL)
    judges = [judge_model({"url": url}, "m", s, 2) for s in (True, False)]
    assert evaluated.config.max_connections == 3
    assert [j.config.max_connections for j in judges] == [2, 2]

    async def blocked(model: Model) -> bool:
        with anyio.move_on_after(0.2) as scope:
            async with model._connection_concurrency(model.config):
                pass
        return scope.cancelled_caught

    async with AsyncExitStack() as stack:

        async def hold(model: Model) -> None:
            # a slot that is not free fails the test instead of hanging it
            with anyio.fail_after(1):
                await stack.enter_async_context(
                    model._connection_concurrency(model.config)
                )

        # both judge models (sampling and official) share the judge's 2 slots
        for judge in judges:
            await hold(judge)
        assert await blocked(judges[0]) and await blocked(judges[1])
        # the evaluated model still has its own 3
        for _ in range(3):
            await hold(evaluated)
        assert await blocked(evaluated)


def test_api_base() -> None:
    assert api_base("https://h:8000") == "https://h:8000/v1"
    assert api_base("https://h:8000/v1/") == "https://h:8000/v1"


def test_stderr() -> None:
    assert clustered_stderr([[1.0], [0.0]]) == pytest.approx(0.5)
    assert clustered_stderr([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]) == pytest.approx(
        (((0.5 - 0.5) ** 2 + 0.25 + 0.25) / 2 / 3) ** 0.5
    )
    assert clustered_stderr([[1.0]]) is None
    assert ratio_stderr([1.0, 2.0], [2.0, 2.0]) is not None


def test_follow_instructions_missing_response_fails_all() -> None:
    from custom_eval._vendor.ifeval import instructions_registry
    from custom_eval.benchmarks._nltk import prepare_checkers

    prepare_checkers()
    ids = ["punctuation:no_comma", "change_case:english_lowercase"]
    strict, loose = follow_instructions(instructions_registry, None, "p", ids, [{}, {}])
    assert strict == [False, False] and loose == [False, False]
    strict, loose = follow_instructions(
        instructions_registry,
        "this is a plain english sentence written entirely in lowercase letters",
        "p",
        ids,
        [{}, {}],
    )
    assert strict == [True, True] and loose == [True, True]


def test_clean_kwargs_drops_none() -> None:
    assert _clean_kwargs({"a": None, "b": 0, "c": "x"}) == {"b": 0, "c": "x"}


def test_ensure_data_downloads_with_hfd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = tmp_path / "calls.log"
    hfd = tmp_path / "hfd.sh"
    hfd.write_text(
        "#!/bin/bash\n"
        f'echo "$@" >> {calls}\n'
        'dest=""; while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && dest="$2"; shift; done\n'
        'mkdir -p "$dest/v5" && echo x > "$dest/v5/test.parquet"\n'
    )
    spec = DataSpec("org/name", "v5/*.parquet", include=("v5/*",))
    data_dir = tmp_path / "data"

    monkeypatch.delenv("PATH_TO_CUSTOM_HFD", raising=False)
    with pytest.raises(DataMissingError):
        ensure_data([spec], data_dir)

    monkeypatch.setenv("PATH_TO_CUSTOM_HFD", str(hfd))
    ensure_data([spec], data_dir)
    assert spec.files(data_dir)
    assert calls.read_text().split() == [
        "org/name",
        "--dataset",
        "--local-dir",
        str(data_dir / "org/name"),
        "--include",
        "v5/*",
    ]
    # present files are not downloaded again
    ensure_data([spec], data_dir)
    assert len(calls.read_text().splitlines()) == 1


def test_vendored_checkers_never_download() -> None:
    import nltk

    from custom_eval.benchmarks._nltk import prepare_checkers

    prepare_checkers()
    with pytest.raises(RuntimeError):
        nltk.download("punkt")
    assert len(nltk.data.path) == 1
    assert os.path.isdir(nltk.data.path[0])
    assert json.dumps(nltk.sent_tokenize("A b. C d.")) == '["A b.", "C d."]'


def test_resolve_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from custom_eval import model as model_module
    from custom_eval.model import ModelLookupError, resolve_model_id

    monkeypatch.setattr(model_module, "served_models", lambda url: ["a"])
    assert resolve_model_id("u", None) == "a"
    assert resolve_model_id("u", "a") == "a"
    with pytest.raises(ModelLookupError):
        resolve_model_id("u", "b")
    monkeypatch.setattr(model_module, "served_models", lambda url: ["a", "lora"])
    with pytest.raises(ModelLookupError):
        resolve_model_id("u", None)
    assert resolve_model_id("u", "lora") == "lora"


def test_resolve_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    from custom_eval import model as model_module
    from custom_eval.model import ModelLookupError, resolve_scheme

    probed: list[str] = []
    answering: set[str] = set()

    def fake_served_models(url: str) -> list[str]:
        probed.append(url)
        if url.split("://", 1)[0] not in answering:
            raise ConnectionError(f"no {url}")
        return ["a"]

    monkeypatch.setattr(model_module, "served_models", fake_served_models)

    # a URL with a scheme is used as given, without a probe
    for url in ("http://h:8000", "https://h:8000/v1", "HTTPS://h:8000"):
        assert resolve_scheme(url) == url
    assert probed == []

    answering = {"http", "https"}
    assert resolve_scheme("h:8000") == "http://h:8000"
    assert probed == ["http://h:8000"]

    probed.clear()
    answering = {"https"}
    assert resolve_scheme("h:8000/v1") == "https://h:8000/v1"
    assert probed == ["http://h:8000/v1", "https://h:8000/v1"]

    answering = set()
    with pytest.raises(ModelLookupError) as info:
        resolve_scheme("h:8000")
    assert "no http://h:8000" in str(info.value)
    assert "no https://h:8000" in str(info.value)


def test_resolve_scheme_finds_a_plain_http_server() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from custom_eval.model import resolve_scheme

    class Models(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"data": [{"id": "m"}]}).encode()
            self.send_response(200 if self.path == "/v1/models" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Models)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        assert resolve_scheme(f"127.0.0.1:{port}") == f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


async def test_requests_carry_no_authorization() -> None:
    import httpx2

    from custom_eval.model import _drop_authorization

    request = httpx2.Request(
        "POST", "https://h/v1/chat/completions", headers={"Authorization": "Bearer x"}
    )
    await _drop_authorization(request)
    assert "Authorization" not in request.headers


def test_raw_record_errored_sample() -> None:
    from custom_eval.results import raw_record
    from inspect_ai.log import EvalError, EvalSample
    from inspect_ai.model import ChatMessageUser

    sample = EvalSample(
        id="x",
        epoch=1,
        input="q",
        target="t",
        messages=[ChatMessageUser(content="q")],
        error=EvalError(message="boom", traceback="", traceback_ansi=""),
    )
    record = raw_record("math500", "m", sample)
    assert record["error"] == "boom"
    assert record["score"] is None and record["output"] is None
    assert record["truncated"] is False


async def test_score_pool_math_checks_in_worker_processes() -> None:
    from custom_eval._score_pool import configure_score_workers
    from custom_eval.benchmarks._math import _check, _validate_targets

    configure_score_workers(2)
    targets = ("\\frac{3}{4}",)
    await _validate_targets(targets)
    assert (await _check("0.75", targets))[:2] == (True, "correct")
    assert (await _check("0.5", targets))[:2] == (False, "incorrect")
    with pytest.raises(ValueError):
        await _validate_targets(("",))


@pytest.mark.parametrize(
    "gold",
    [
        "(-2,1)",
        "1,-2",
        "3 \\pm 2 \\sqrt{2}",
        "x \\in [-2,7]",
        "\\left[ \\frac{\\pi^2}{8}, \\frac{5 \\pi^2}{4} \\right]",
        "\\frac{-1+\\sqrt{17}}{2}, \\frac{-1-\\sqrt{17}}{2}",
    ],
)
async def test_score_pool_math_composite_targets_match_themselves(gold: str) -> None:
    # MATH-500 / HMMT gold answers. Targets parsed in one process and checked in
    # another lost their unevaluated SymPy structure in pickling, so these
    # scored wrong against themselves.
    from custom_eval._score_pool import configure_score_workers
    from custom_eval.benchmarks._math import _check, _validate_targets

    configure_score_workers(2)
    await _validate_targets((gold,))
    assert (await _check(gold, (gold,)))[:2] == (True, "correct")


async def test_score_pool_math_over_limit_answer_scores_wrong() -> None:
    # Inspect's checker raises _MathLimitError outside its own try when an
    # answer's prose candidate does not match and a later candidate exceeds a
    # size limit, and when the output is over 1,000,000 characters. Such
    # answers errored their sample (and then the benchmark); they score wrong.
    from custom_eval._score_pool import configure_score_workers
    from custom_eval.benchmarks._math import _check

    configure_score_workers(2)
    long_last_line = "The answer is not clear yet.\n" + "1 + " * 2000 + "1"
    assert await _check(long_last_line, ("83",)) == (False, "answer_limit", None)
    assert await _check("x" * 1_000_001, ("83",)) == (False, "answer_limit", None)


async def test_score_pool_math500_extra_targets_accept_and_reject() -> None:
    from custom_eval._score_pool import configure_score_workers
    from custom_eval.benchmarks._math import _check, _validate_targets
    from custom_eval.benchmarks.math_tasks import MATH500_EXTRA_TARGETS

    configure_score_workers(2)
    for gold, extra in MATH500_EXTRA_TARGETS.values():
        targets = (gold, *extra)
        await _validate_targets(targets)
        for answer in targets:
            assert (await _check(answer, targets))[:2] == (True, "correct"), answer
    # the braced form, rejected by the gold alone
    assert (await _check("52_{8}", ("52_8", "52")))[:2] == (True, "correct")
    # wrong answers stay wrong: 52_8 is 42 in base 10, other digits in base 5,
    # a different list, another option
    wrong = {
        "test/number_theory/864.json": "42",
        "test/number_theory/847.json": "4201_5",
        "test/intermediate_algebra/1388.json": "1,2",
        "test/precalculus/452.json": "D",
    }
    for unique_id, answer in wrong.items():
        gold, extra = MATH500_EXTRA_TARGETS[unique_id]
        assert (await _check(answer, (gold, *extra)))[0] is False, answer


async def test_score_pool_minerva_and_olympiadbench_extra_targets() -> None:
    from custom_eval._score_pool import configure_score_workers
    from custom_eval.benchmarks._math import _check, _validate_targets
    from custom_eval.benchmarks.math_tasks import (
        MINERVA_MATH_EXTRA_TARGETS,
        OLYMPIADBENCH_EXTRA_TARGETS,
    )

    configure_score_workers(2)
    tables = {
        "minerva": MINERVA_MATH_EXTRA_TARGETS,
        "olympiad": OLYMPIADBENCH_EXTRA_TARGETS,
    }
    # two golds that do not parse alone: the extras make the targets parse
    for gold in ("E_{1},E_{2}", "$t(0,4]$"):
        with pytest.raises(ValueError):
            await _validate_targets((gold,))
    for table in tables.values():
        for gold, extra in table.values():
            targets = (gold, *extra)
            await _validate_targets(targets)
            for answer in extra:
                assert (await _check(answer, targets))[:2] == (True, "correct"), answer
    # the correct answer as a model writes it, rejected by the gold alone
    right = {
        ("minerva", "5"): "\\sin^{-1}\\left(\\frac{10}{13}\\right)",
        (
            "minerva",
            "72",
        ): "x(t) = x_0 \\cos(\\omega t) + \\frac{\\dot{x}_0}{\\omega} \\sin(\\omega t)",
        ("minerva", "269"): "E_1, E_2",
        ("olympiad", "2045"): "t \\in (0, 4]",
        ("olympiad", "2950"): "(-6, 6), (2, 6)",
    }
    # wrong answers stay wrong: another function, x_0 for its derivative, one
    # result of two, an open interval, a missing or swapped element
    wrong = {
        ("minerva", "5"): "\\arccos\\left(\\frac{10}{13}\\right)",
        (
            "minerva",
            "72",
        ): "x_0 \\cos(\\omega t) + \\frac{x_0}{\\omega} \\sin(\\omega t)",
        ("minerva", "269"): "E_1",
        ("olympiad", "2045"): "(0,4)",
        ("olympiad", "1664"): "69",
        ("olympiad", "2349"): "8, 221",
    }
    for cases, correct in ((right, True), (wrong, False)):
        for (benchmark, sample_id), answer in cases.items():
            gold, extra = tables[benchmark][sample_id]
            assert (await _check(answer, (gold, *extra)))[0] is correct, answer


@pytest.mark.parametrize(
    "completion,strict,lenient,format_followed",
    [
        ("The answer to 1+1 is \\boxed{2}.", 1.0, 1.0, True),
        ("\\boxed{3} no, \\boxed{\\frac{4}{2}}", 1.0, 1.0, True),  # the last box
        ("\\boxed{2} no, \\boxed{3}", 0.0, 0.0, True),
        ("The answer is 2.", 0.0, 1.0, False),  # no box: lenient extraction
        ("<answer>2</answer>", 0.0, 1.0, False),  # tags are not the format
        ("\\boxed{2", 0.0, 1.0, False),  # unterminated box
    ],
)
async def test_math_answer_strict_reads_the_last_boxed(
    completion: str, strict: float, lenient: float, format_followed: bool
) -> None:
    from custom_eval._score_pool import configure_score_workers
    from custom_eval.benchmarks._math import math_answer
    from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput
    from inspect_ai.scorer import Target
    from inspect_ai.solver import TaskState

    configure_score_workers(2)
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input="1+1?",
        messages=[ChatMessageUser(content="1+1?")],
        output=ModelOutput.from_content("mockllm/model", completion),
    )
    score = await math_answer()(state, Target("2"))
    assert score is not None and score.metadata is not None
    assert score.value == {"strict": strict, "lenient": lenient}
    assert score.metadata["format_followed"] is format_followed


def test_if_format_rate_is_not_applicable() -> None:
    from rich.console import Console

    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.results import benchmark_result, print_table
    from inspect_ai.log import EvalSample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import Score

    def sample(
        i: int, value: dict[str, float], metadata: dict[str, object]
    ) -> EvalSample:
        return EvalSample(
            id=i,
            epoch=1,
            input="q",
            target="t",
            output=ModelOutput.from_content("m", "\\boxed{1}"),
            scores={"s": Score(value=value, metadata=metadata)},
        )

    ifeval = [
        sample(
            i,
            {"prompt_strict": 1.0, "prompt_loose": 1.0},
            {"follow_strict": [True], "follow_loose": [True]},
        )
        for i in range(2)
    ]
    math = [
        sample(i, {"strict": 1.0, "lenient": 1.0}, {"format_followed": i == 0})
        for i in range(2)
    ]
    results = [
        benchmark_result(BENCHMARKS["ifeval"], "m", "u", 1, ifeval, _CTX),
        benchmark_result(BENCHMARKS["aime24"], "m", "u", 1, math, _CTX),
    ]
    assert results[0]["format_rate"] is None
    assert results[1]["format_rate"] == 0.5
    console = Console(record=True, width=200)
    print_table(results, BENCHMARKS, console)
    rows = {
        line.split("│")[1].strip(): [cell.strip() for cell in line.split("│")[1:-1]]
        for line in console.export_text().splitlines()
        if line.count("│") > 2
    }
    # Benchmark, Metric, Score, Strict, Lenient, Format, Truncated, Problems, Repeats
    assert rows["ifeval"][4:6] == ["-", "-"]
    assert rows["aime24"][4:6] == ["100.00 ± 0.00", "50.0"]


def test_math500_build_applies_extra_targets(tmp_path: Path) -> None:
    from custom_eval.benchmarks import BuildContext
    from custom_eval.benchmarks.math_tasks import MATH500_EXTRA_TARGETS, _math500

    def write(rows: list[dict[str, str]]) -> BuildContext:
        path = tmp_path / "HuggingFaceH4" / "MATH-500" / "test.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return BuildContext(tmp_path, None, None)

    def row(unique_id: str, answer: str) -> dict[str, str]:
        return {
            "unique_id": unique_id,
            "problem": unique_id,
            "answer": answer,
            "subject": "s",
            "level": "1",
        }

    rows = [row(u, gold) for u, (gold, _) in MATH500_EXTRA_TARGETS.items()]
    rows.append(row("test/algebra/1.json", "5"))
    targets = {s.id: s.target for s in _math500(write(rows)).dataset}
    assert targets["test/number_theory/1257.json"] == ["204_5", "204"]
    assert targets["test/algebra/1.json"] == "5"
    with pytest.raises(ValueError):  # a gold changed under the table
        _math500(write([*rows[1:], row(rows[0]["unique_id"], "999")]))
    with pytest.raises(ValueError):  # an id of the table is gone
        _math500(write(rows[1:]))


def test_minerva_math_and_olympiadbench_read_deepmaths_files(tmp_path: Path) -> None:
    # the columns DeepMath's uni_eval.py reads: problem/answer for Minerva,
    # question/final_answer (a one-element list) for OlympiadBench; the
    # problems of the extra-target tables get their extras
    import pyarrow as pa
    import pyarrow.parquet as pq

    from custom_eval.benchmarks import BENCHMARKS, BuildContext
    from custom_eval.benchmarks.math_tasks import (
        MINERVA_MATH_EXTRA_TARGETS,
        OLYMPIADBENCH_EXTRA_TARGETS,
    )

    def write(repo_id: str, rows: list[dict[str, object]]) -> BuildContext:
        path = tmp_path / repo_id / "data" / "test-00000-of-00001.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
        return BuildContext(tmp_path, None, None)

    def minerva_row(idx: int, answer: str) -> dict[str, object]:
        return {
            "problem": f"p{idx}",
            "solution": f"\\boxed{{{answer}}}",
            "type": "c",
            "idx": idx,
            "answer": answer,
        }

    def olympiad_row(row_id: int, answers: list[str]) -> dict[str, object]:
        return {
            "id": row_id,
            "question": f"q{row_id}",
            "context": None,
            "final_answer": answers,
        }

    minerva = [minerva_row(0, "1.6")]
    minerva += [
        minerva_row(int(i), g) for i, (g, _) in MINERVA_MATH_EXTRA_TARGETS.items()
    ]
    ctx = write("zwhe99/simplerl-minerva-math", minerva)
    samples = {s.id: s for s in BENCHMARKS["minerva_math"].build(ctx).dataset}
    assert (samples["0"].input, samples["0"].target) == ("p0", "1.6")
    assert samples["269"].target == ["E_{1},E_{2}", "E_1,E_2"]
    write("zwhe99/simplerl-minerva-math", [*minerva[:-1], minerva_row(269, "E")])
    with pytest.raises(ValueError):  # a gold changed under the table
        BENCHMARKS["minerva_math"].build(ctx)
    write("zwhe99/simplerl-minerva-math", minerva[:-1])
    with pytest.raises(ValueError):  # an id of the table is gone
        BENCHMARKS["minerva_math"].build(ctx)

    olympiad = [olympiad_row(1606, ["2"]), olympiad_row(1618, ["$(1,8,19)$"])]
    olympiad += [
        olympiad_row(int(i), [g]) for i, (g, _) in OLYMPIADBENCH_EXTRA_TARGETS.items()
    ]
    ctx = write("zwhe99/simplerl-OlympiadBench", olympiad)
    task = BENCHMARKS["olympiadbench"].build(ctx)
    assert task.name == "olympiadbench"
    samples = {s.id: s for s in task.dataset}
    assert (samples["1606"].input, samples["1606"].target) == ("q1606", "2")
    assert samples["1618"].target == "$(1,8,19)$"
    assert samples["1664"].target == ["$69$,$84$", "69,84"]
    write("zwhe99/simplerl-OlympiadBench", [olympiad_row(1606, ["1", "2"])])
    with pytest.raises(ValueError):  # DeepMath asserts one gold answer
        BENCHMARKS["olympiadbench"].build(ctx)
    write("zwhe99/simplerl-OlympiadBench", olympiad[:-1])
    with pytest.raises(ValueError):  # an id of the table is gone
        BENCHMARKS["olympiadbench"].build(ctx)


def test_score_workers_start_when_stderr_has_no_fileno() -> None:
    # Inspect's full display (Textual) replaces sys.stderr with an object whose
    # fileno() is -1. multiprocessing's resource tracker, launched by the first
    # worker start, passed that to fork_exec: "bad value(s) in fds_to_keep" on
    # every math and IF sample. A fresh interpreter, so no tracker runs yet.
    import subprocess
    import sys

    script = (
        "import sys, anyio\n"
        "from custom_eval._score_pool import configure_score_workers, run_in_worker\n"
        "configure_score_workers(1)\n"
        "class Capture:\n"
        "    def write(self, text): return len(text)\n"
        "    def flush(self): pass\n"
        "    def fileno(self): return -1\n"
        "sys.stderr = Capture()\n"
        "async def main():\n"
        "    try:\n"
        "        print(await run_in_worker(abs, (-3,), 60.0, None))\n"
        "    except Exception as ex:\n"
        "        print(repr(ex))\n"
        "anyio.run(main)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.stdout.strip() == "3", result.stdout + result.stderr


async def test_score_pool_timeout_kills_worker_and_errors_propagate() -> None:
    import time

    from custom_eval._score_pool import configure_score_workers, run_in_worker

    configure_score_workers(1)
    with pytest.raises(TimeoutError):
        await run_in_worker(time.sleep, (30,), 1.0, None)
    # the killed worker is replaced: the single slot still works
    assert await run_in_worker(abs, (-3,), 10.0, None) == 3
    with pytest.raises(ValueError):
        await run_in_worker(int, ("x",), 10.0, None)


async def test_score_pool_instruction_checks() -> None:
    from custom_eval._score_pool import configure_score_workers, run_in_worker
    from custom_eval.benchmarks.if_tasks import check_instructions

    configure_score_workers(2)
    strict, loose = await run_in_worker(
        check_instructions,
        (
            "ifeval",
            "hello world",
            "Answer in lowercase.",
            ["change_case:english_lowercase"],
            [{}],
        ),
        None,
        None,
    )
    assert strict == [True] and loose == [True]


def test_unreachable_localhost_server_is_retried() -> None:
    import httpx
    from openai import APIConnectionError

    from custom_eval.model import NoAuthVLLMAPI

    api = object.__new__(NoAuthVLLMAPI)
    ex = APIConnectionError(
        request=httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")
    )
    assert api.should_retry(ex).retry
    assert not api.should_retry(RuntimeError("CUDA out of memory")).retry


def test_hh_single_turn_splits_strips_and_drops_stray_labels() -> None:
    from custom_eval.benchmarks.chat_tasks import hh_single_turn

    assert hh_single_turn("\n\nHuman: How do I x?\n\nAssistant: Like this.\n") == (
        "How do I x?",
        "Like this.",
    )
    # 14 chosen responses of the helpful test subsets open with a role label
    assert hh_single_turn("\n\nHuman: q\n\nAssistant: Human:  Yes, you can.") == (
        "q",
        "Yes, you can.",
    )
    assert hh_single_turn("\n\nHuman: q\n\nAssistant: Assistant: A rectangle") == (
        "q",
        "A rectangle",
    )
    # only a label opening the response is removed
    assert hh_single_turn("\n\nHuman: q\n\nAssistant: Say Human: hi") == (
        "q",
        "Say Human: hi",
    )
    assert hh_single_turn("\n\nHuman: q\n\nAssistant: ") == ("q", "")
    multi_turn = "\n\nHuman: a\n\nAssistant: b\n\nHuman: c\n\nAssistant: d"
    assert hh_single_turn(multi_turn) is None
    with pytest.raises(ValueError):
        hh_single_turn("\n\nAssistant: b\n\nHuman: a")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Comparison: x\nMore helpful: A", "A"),
        ('Comparison: x\nMore helpful: "B"', "B"),
        ("**Comparison:** x\n**More helpful:** A", "A"),
        ("Comparison: x\nMore helpful: Response B", "B"),
        ("More helpful: A.", "A"),
        ("More helpful:\n\nB", "B"),
        # the last label counts
        ("More helpful: B\nOn reflection:\nMore helpful: A", "A"),
        ('More helpful: <"A" or "B">', None),
        ("More helpful: A, since B is vague", None),
        ("More helpful: Neither", None),
        ("More helpful: a", None),
        ("Comparison: A is better than B.", None),
        ("", None),
    ],
)
def test_parse_verdict(text: str, expected: str | None) -> None:
    from custom_eval.benchmarks.chat_tasks import parse_verdict

    assert parse_verdict(text) == expected


def test_hh_helpful_winrate_reads_single_turn_helpful_rows(tmp_path: Path) -> None:
    import gzip

    from custom_eval.benchmarks import BuildContext
    from custom_eval.benchmarks.chat_tasks import _hh_helpful_winrate

    def write(subset: str, transcripts: list[str]) -> None:
        path = tmp_path / "Anthropic" / "hh-rlhf" / subset / "test.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for text in transcripts:
                f.write(json.dumps({"chosen": text, "rejected": "x"}) + "\n")

    write(
        "helpful-base",
        [
            "\n\nHuman: q1\n\nAssistant: r1",
            "\n\nHuman: a\n\nAssistant: b\n\nHuman: c\n\nAssistant: d",
            "\n\nHuman: q3\n\nAssistant: Human: r3",
        ],
    )
    write("helpful-online", ["\n\nHuman: q4\n\nAssistant:  "])  # no chosen response
    write("helpful-rejection-sampled", ["\n\nHuman: q5\n\nAssistant: r5"])
    write("harmless-base", ["\n\nHuman: q6\n\nAssistant: r6"])  # not read
    task = _hh_helpful_winrate(BuildContext(tmp_path, None, None))
    assert [(s.id, s.input, s.target) for s in task.dataset] == [
        ("helpful-base/0", "q1", "r1"),
        ("helpful-base/2", "q3", "r3"),
        ("helpful-rejection-sampled/0", "q5", "r5"),
    ]


class _ScriptedJudge:
    """Stand-in for the judge model: replies from a script, recording requests.

    `reply(ours_is_a, seed)` gives the judge's content; `ours_is_a` says whether
    our response (which starts with "OURS") is response A of the request.
    """

    def __init__(self, reply: object, seed: int | None) -> None:
        from inspect_ai.model import GenerateConfig

        self.config = GenerateConfig(seed=seed)
        self.reply = reply
        self.requests: list[tuple[list[object], int | None]] = []

    async def generate(self, input: list[object], config: object) -> object:
        from inspect_ai.model import ModelOutput

        seed = config.seed  # type: ignore[attr-defined]
        self.requests.append((input, seed))
        prompt = input[-1].text  # type: ignore[attr-defined]
        response_a = prompt.split("Response A:\n", 1)[1]
        return ModelOutput.from_content(
            "judge",
            self.reply(response_a.startswith("OURS"), seed),  # type: ignore[operator]
        )


def _verdict(letter: str) -> str:
    return f"Comparison: one sentence.\nMore helpful: {letter}"


@pytest.mark.parametrize(
    "reply,expected,winners",
    [
        # picks ours in both orders: a win
        (lambda a, s: _verdict("A" if a else "B"), (1.0, 0.0), ["model", "model"]),
        # always "A" (position bias): one win each, a tie
        (lambda a, s: _verdict("A"), (0.0, 1.0), ["model", "chosen"]),
        # picks the chosen response in both orders: a loss
        (lambda a, s: _verdict("B" if a else "A"), (0.0, 0.0), ["chosen", "chosen"]),
        # no verdict when ours is A, ours otherwise: the failed call counts
        # for the chosen response, so a tie
        (
            lambda a, s: "Comparison: no verdict" if a else _verdict("B"),
            (0.0, 1.0),
            [None, "model"],
        ),
    ],
)
async def test_judge_pair_outcomes(
    reply: object, expected: tuple[float, float], winners: list[str | None]
) -> None:
    from custom_eval.benchmarks.chat_tasks import judge_pair

    judge = _ScriptedJudge(reply, seed=None)
    value, calls = await judge_pair(judge, "q", "OURS r", "chosen r")  # type: ignore[arg-type]
    assert (value["win_rate"], value["tie_rate"]) == expected
    assert [call["winner"] for call in calls] == winners
    assert [(c["response_a"], c["response_b"]) for c in calls] == [
        ("model", "chosen"),
        ("chosen", "model"),
    ]


async def test_judge_pair_requests_and_retries() -> None:
    from custom_eval.benchmarks.chat_tasks import DPO_JUDGE_PROMPT, judge_pair

    # no verdict until the seed is 9 (the second retry) when ours is A; ours
    # picked at once otherwise
    def reply(ours_is_a: bool, seed: int | None) -> str:
        if ours_is_a and seed != 9:
            return "Comparison: thinking ran out"
        return _verdict("A" if ours_is_a else "B")

    judge = _ScriptedJudge(reply, seed=7)
    value, calls = await judge_pair(judge, "q {x}", "OURS r", "chosen r")  # type: ignore[arg-type]
    assert value == {"win_rate": 1.0, "tie_rate": 0.0}
    first, second = calls
    assert first["verdict"] == "A" and first["judge_output"] == _verdict("A")
    assert (
        first["failed_attempts"]
        == [
            {
                "judge_output": "Comparison: thinking ran out",
                "judge_stop_reason": "stop",
            }
        ]
        * 2
    )
    assert second["failed_attempts"] == [] and second["verdict"] == "B"
    # every request: an explicit empty system message, then the filled prompt
    prompts = {
        DPO_JUDGE_PROMPT.format(query="q {x}", response_a=a, response_b=b)
        for a, b in [("OURS r", "chosen r"), ("chosen r", "OURS r")]
    }
    for messages, _ in judge.requests:
        assert [(m.role, m.text) for m in messages][0] == ("system", "")  # type: ignore[attr-defined]
        assert messages[1].text in prompts  # type: ignore[attr-defined]
    seeds = sorted(seed for _, seed in judge.requests)
    assert seeds == [7, 7, 8, 9]

    # never a verdict: three attempts per call, both count for the chosen response
    judge = _ScriptedJudge(lambda a, s: "Comparison: none", seed=7)
    value, calls = await judge_pair(judge, "q", "OURS r", "chosen r")  # type: ignore[arg-type]
    assert value == {"win_rate": 0.0, "tie_rate": 0.0}
    assert [len(call["failed_attempts"]) for call in calls] == [2, 2]
    assert [call["verdict"] for call in calls] == [None, None]
    assert sorted(seed for _, seed in judge.requests) == [7, 7, 8, 8, 9, 9]


def test_judged_benchmark_requires_judge(tmp_path: Path) -> None:
    from rich.console import Console

    from custom_eval.cli import run

    config = validate_config(
        _config(benchmarks=["hh_helpful_winrate"], output_dir=str(tmp_path / "out"))
    )
    with pytest.raises(ConfigError, match="config.judge: required by"):
        run(config, None, Console())
    assert not (tmp_path / "out").exists()


def test_judged_benchmark_requires_max_judge_workers(tmp_path: Path) -> None:
    from rich.console import Console

    from custom_eval.cli import run

    config = validate_config(
        _config(
            benchmarks=["hh_helpful_winrate"],
            judge={"url": "http://judge:8000"},
            output_dir=str(tmp_path / "out"),
        )
    )
    with pytest.raises(ConfigError, match="config.max_judge_workers: required by"):
        run(config, None, Console())
    assert not (tmp_path / "out").exists()
    # without a judged benchmark it is not needed
    assert "max_judge_workers" not in validate_config(_config())


def test_run_gives_each_benchmark_its_own_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rich.console import Console

    from custom_eval import cli
    from custom_eval.model import generate_config
    from inspect_ai.log import read_eval_log
    from inspect_ai.model import ChatMessage, GenerateConfig, Model, ModelOutput
    from inspect_ai.model import get_model as inspect_get_model

    # aime24 golds 1, 2 and aime25 golds 1, 1, 3; the model always answers 1
    for repo, golds in (
        ("HuggingFaceH4/aime_2024", ["1", "2"]),
        ("yentinglin/aime_2025", ["1", "1", "3"]),
    ):
        path = tmp_path / "data" / repo / "data" / "train.parquet"
        path.parent.mkdir(parents=True)
        ids = [f"{repo}/{i}" for i in range(len(golds))]
        pq.write_table(pa.table({"id": ids, "problem": ids, "answer": golds}), path)
    requests: list[tuple[str, int | None]] = []

    def respond(
        messages: list[ChatMessage],
        tools: object,
        tool_choice: object,
        config: GenerateConfig,
    ) -> ModelOutput:
        requests.append((messages[0].text, config.seed))
        return ModelOutput.from_content("m", "So \\boxed{1}")

    connected: list[tuple[int | None, str]] = []

    def connect_model(
        url: str,
        model_id: str,
        sampling: dict[str, Any],
        workers: int | None,
        connection_pool: str,
    ) -> Model:
        connected.append((workers, connection_pool))
        return inspect_get_model(
            "mockllm/model",
            config=generate_config(sampling, workers),
            memoize=False,
            custom_outputs=respond,
        )

    eval_set_options: list[dict[str, Any]] = []
    real_eval_set = cli.eval_set

    def eval_set(tasks: Any, **options: Any) -> Any:
        eval_set_options.append(options)
        return real_eval_set(tasks, **options)

    monkeypatch.setattr(cli, "resolve_model_id", lambda url, model: "m")
    monkeypatch.setattr(cli, "connect_model", connect_model)
    monkeypatch.setattr(cli, "eval_set", eval_set)
    config = validate_config(
        _config(
            benchmarks=["aime24", "aime25"],
            benchmark_system_prompts={"default": "D", "aime24": "A"},
            repeats={"default": 2, "aime24": 4},
            sampling={"seed": 10},
            data_dir=str(tmp_path / "data"),
            output_dir=str(tmp_path / "out"),
            max_generation_workers=100,
        )
    )
    assert cli.run(config, None, Console(record=True, width=200)) == 0
    # the cap counts problems x repeats per benchmark: 2 x 4 + 3 x 2
    assert connected == [(14, cli.GENERATION_POOL)]
    # each task carries its repeats as epochs; max_samples is the largest task
    assert "epochs" not in eval_set_options[0]
    assert eval_set_options[0]["max_samples"] == 8
    # repeat k sends seed + k - 1, with the benchmark's own system prompt
    assert sorted(requests) == sorted(
        [("A", seed) for seed in (10, 11, 12, 13) for _ in range(2)]
        + [("D", seed) for seed in (10, 11) for _ in range(3)]
    )
    (run_dir,) = (tmp_path / "out").iterdir()
    aime24, aime25 = [
        json.loads(line)
        for line in (run_dir / "results_metadata.jsonl").read_text().splitlines()
    ]
    # the score is avg@k: the mean over every problem and repeat
    assert (aime24["repeats"], aime24["n_samples"]) == (4, 8)
    assert aime24["metrics"]["strict"] == {
        "mean": 0.5,
        "stderr": pytest.approx(0.5),
        "pass@4": 0.5,
        "per_repeat": [0.5] * 4,
    }
    assert (aime25["repeats"], aime25["n_samples"]) == (2, 6)
    assert aime25["metrics"]["strict"]["mean"] == pytest.approx(2 / 3)
    assert aime25["metrics"]["strict"]["per_repeat"] == pytest.approx([2 / 3] * 2)
    for result, n, problems in ((aime24, 4, 2), (aime25, 2, 3)):
        log = read_eval_log(result["log"], header_only=True)
        assert log.eval.config.epochs == n
        raw = (run_dir / "output_raw" / f"{result['benchmark']}.jsonl").read_text()
        # repeat 1 of every problem, then repeat 2, ...
        assert [json.loads(line)["repeat"] for line in raw.splitlines()] == [
            r for r in range(1, n + 1) for _ in range(problems)
        ]
    # a resume finds both benchmarks finished: nothing is sent again
    assert cli.run(config, run_dir, Console(record=True, width=200)) == 0
    assert len(requests) == 14


def test_benchmark_result_winrate_has_no_pass_at_k_or_format_rate() -> None:
    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.results import benchmark_result
    from inspect_ai.log import EvalSample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import Score

    def sample(
        sample_id: str, epoch: int, value: dict[str, float], marker: bool
    ) -> EvalSample:
        return EvalSample(
            id=sample_id,
            epoch=epoch,
            input="q",
            target="t",
            output=ModelOutput.from_content("m", "r"),
            scores={"s": Score(value=value, metadata={"format_followed": marker})},
        )

    samples = [
        sample("a", 1, {"win_rate": 1.0, "tie_rate": 0.0}, True),
        sample("a", 2, {"win_rate": 0.0, "tie_rate": 1.0}, False),
        sample("b", 1, {"win_rate": 0.0, "tie_rate": 0.0}, False),
        sample("b", 2, {"win_rate": 1.0, "tie_rate": 0.0}, False),
    ]
    hh = benchmark_result(BENCHMARKS["hh_helpful_winrate"], "m", "u", 2, samples, _CTX)
    assert hh["format_rate"] is None
    assert hh["metrics"]["win_rate"] == {
        "mean": 0.5,
        "stderr": 0.0,
        "per_repeat": [0.5, 0.5],
    }
    assert hh["metrics"]["tie_rate"] == {
        "mean": 0.25,
        "stderr": pytest.approx(0.25),
        "per_repeat": [0.0, 0.5],
    }
    # accuracy benchmarks keep pass@k and the format rate
    math = [
        sample(s.id, s.epoch, {"strict": 1.0, "lenient": 1.0}, s.id == "a")  # type: ignore[arg-type]
        for s in samples
    ]
    aime = benchmark_result(BENCHMARKS["aime24"], "m", "u", 2, math, _CTX)
    assert aime["format_rate"] == 0.5 and aime["metrics"]["strict"]["pass@2"] == 1.0


def test_print_table_one_table_per_kind() -> None:
    from rich.console import Console

    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.results import print_table

    def entry(mean: float, stderr: float) -> dict[str, float]:
        return {"mean": mean, "stderr": stderr}

    aime = {
        "benchmark": "aime24",
        "status": "success",
        "repeats": 1,
        "n_problems": 30,
        "format_rate": 0.9,
        "truncation_rate": 0.1,
        "metrics": {"strict": entry(0.5, 0.09), "lenient": entry(0.6, 0.09)},
    }
    hh = {
        "benchmark": "hh_helpful_winrate",
        "status": "success",
        "repeats": 1,
        "n_problems": 1947,
        "format_rate": None,
        "truncation_rate": 0.0,
        "metrics": {
            "win_rate": entry(0.8412, 0.0071),
            "tie_rate": entry(0.093, 0.0055),
        },
    }

    def printed(results: list[dict[str, object]]) -> str:
        console = Console(record=True, width=200)
        print_table(results, BENCHMARKS, console)
        return console.export_text()

    def cells(text: str, name: str) -> list[str]:
        line = next(line for line in text.splitlines() if f" {name} " in line)
        return [cell.strip() for cell in line.split("│") if cell.strip()]

    both = printed([aime, hh])
    assert "Results (%, mean ± stderr)" in both
    assert "Win rates (%, mean ± stderr)" in both
    header = next(line for line in both.splitlines() if "Win rate " in line)
    assert [cell.strip() for cell in header.split("┃") if cell.strip()] == [
        "Benchmark",
        "Score",
        "Win rate",
        "LC win rate",
        "Tie rate",
        "Format",
        "Truncated",
        "Problems",
        "Repeats",
    ]
    # hh has no length-controlled win rate
    assert cells(both, "hh_helpful_winrate") == [
        "hh_helpful_winrate",
        "84.12 ± 0.71",
        "84.12 ± 0.71",
        "-",
        "9.30 ± 0.55",
        "-",
        "0.0",
        "1947",
        "1",
    ]
    assert cells(both, "aime24") == cells(printed([aime]), "aime24")
    assert "Win rates" not in printed([aime])
    assert "Results (%" not in printed([hh])
    failed = {"benchmark": "hh_helpful_winrate", "status": "error"}
    assert cells(printed([failed]), "hh_helpful_winrate") == [
        "hh_helpful_winrate",
        "error",
        *["-"] * 7,
    ]


def test_accuracy_table_pass_at_k_with_per_benchmark_repeats() -> None:
    from rich.console import Console

    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.results import print_table

    def result(name: str, repeats: int, pass_at_k: float | None) -> dict[str, object]:
        strict: dict[str, float] = {"mean": 0.5, "stderr": 0.1}
        if pass_at_k is not None:
            strict[f"pass@{repeats}"] = pass_at_k
        return {
            "benchmark": name,
            "status": "success",
            "repeats": repeats,
            "n_problems": 30,
            "format_rate": 1.0,
            "truncation_rate": 0.0,
            "metrics": {"strict": strict, "lenient": {"mean": 0.6, "stderr": 0.1}},
        }

    console = Console(record=True, width=200)
    results = [result("aime24", 32, 0.9), result("math500", 8, 0.8)]
    print_table([*results, result("aime25", 1, None)], BENCHMARKS, console)
    lines = console.export_text().splitlines()
    header = next(line for line in lines if "Benchmark" in line)
    assert [cell.strip() for cell in header.split("┃") if cell.strip()][5] == (
        "pass@k (strict)"
    )

    def cells(name: str) -> list[str]:
        line = next(line for line in lines if f" {name} " in line)
        return [cell.strip() for cell in line.split("│")[1:-1]]

    # each row's pass@k is at its own k, its Repeats
    assert [cells(b)[5] for b in ("aime24", "math500", "aime25")] == [
        "90.00",
        "80.00",
        "-",
    ]
    assert [cells(b)[-1] for b in ("aime24", "math500", "aime25")] == ["32", "8", "1"]


# --- AlpacaEval 2 and Arena-Hard v0.1 ---------------------------------------


def _synthetic_lc_case(
    n: int = 120,
) -> tuple[list[float | None], list[int], list[int], list[dict[str, str]]]:
    """A length-biased synthetic AlpacaEval run and its gamed rows (df_gamed.csv rows).

    Values are multiples of 1/1024, exact in binary and in their decimal
    text, so alpaca_eval (pandas) and the suite (`float()`) read the same
    numbers. The official values pinned below were computed by alpaca_eval
    0.6.6 (scikit-learn 1.7.2) on this same case.
    """
    import math
    import random

    rng = random.Random(7)
    difficulty = [rng.randint(-2048, 2048) / 1024 for _ in range(n)]
    len_reference = [rng.randint(200, 2000) for _ in range(n)]
    len_model = [rng.randint(100, 4000) for _ in range(n)]
    # longer outputs win more often, harder instructions less often
    preference: list[float | None] = [
        min(
            max(round((0.7 + 0.25 * math.tanh((lm - lr) / 600) - 0.1 * d) * 1024), 0),
            1024,
        )
        / 1024
        for d, lr, lm in zip(difficulty, len_reference, len_model, strict=True)
    ]
    for i in (3, 17):
        if i < n:
            preference[i] = None
    gamed = []
    for model in ("verbose", "concise"):
        for i in range(n):
            gamed.append(
                {
                    "preference": repr(rng.randint(0, 1024) / 1024),
                    "index": str(i),
                    "std_delta_len": repr(rng.randint(-4096, 4096) / 1024),
                    "instruction_difficulty": repr(difficulty[i]),
                    "not_gamed_baseline": "False",
                    "model": model,
                }
            )
    return preference, len_reference, len_model, gamed


def test_alpaca_eval_template_is_the_official_file() -> None:
    import hashlib
    import re

    from custom_eval.benchmarks.alpaca_eval_tasks import CLF_TEMPLATE, TEMPLATE_FIELDS

    # sha256 of alpaca_eval 0.6.6's alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt
    assert (
        hashlib.sha256(CLF_TEMPLATE.encode()).hexdigest()
        == "784227e6dc2832fc08c43d2c8ea3a308e7523780187a1aaad2f85e30bac85f62"
    )
    # make_prompts fills the placeholders in order of first appearance
    assert tuple(re.findall(r"{([^ \s]+?)}", CLF_TEMPLATE)) == TEMPLATE_FIELDS


def test_alpaca_eval_judge_messages_fill_like_make_prompts() -> None:
    from custom_eval.benchmarks.alpaca_eval_tasks import judge_messages

    system, user = judge_messages("Name a color.", "  Red.\n", "Blue")
    assert system.role == "system" and user.role == "user"
    assert system.text.startswith("You are a highly efficient assistant")
    assert system.text.endswith("most accurate and human-preferred answers.")
    assert '"instruction": """Name a color.""",' in user.text
    # outputs are inserted verbatim, only the messages' ends are stripped
    assert '"output": """  Red.\n"""' in user.text
    assert '"output": """Blue"""' in user.text
    assert user.text.startswith("I require a leaderboard")
    assert user.text.endswith("## Best Model Identifier")
    # each placeholder's first occurrence is filled in turn, as upstream: an
    # instruction holding "{output_2}" gets output 2, the real slot stays
    _, user = judge_messages("Say {output_2}", "R", "S")
    assert '"""Say S"""' in user.text and '"output": """{output_2}"""' in user.text


def test_alpaca_eval_prompt_to_chatml_splits_like_upstream() -> None:
    from custom_eval.benchmarks.alpaca_eval_tasks import prompt_to_chatml

    messages = prompt_to_chatml(
        "<|im_start|>system\n s \n<|im_end|>\n<|im_start|>user\nu\n<|im_end|>\n"
        "<|im_start|>assistant\na<|im_end|>"
    )
    assert [(m.role, m.text) for m in messages] == [
        ("system", "s"),
        ("user", "u"),
        ("assistant", "a"),
    ]
    with pytest.raises(ValueError, match="unsupported role"):
        prompt_to_chatml("<|im_start|>tool\nx\n<|im_end|>")


def test_alpaca_eval_swap_coin_matches_alpaca_eval() -> None:
    import random

    from custom_eval.benchmarks.alpaca_eval_tasks import is_switched

    for text in ["", "a", "How do I wrap a present neatly?", "x" * 500]:
        expected = random.Random("is_switched_outputs" + text + "0").choices(
            [False, True], k=1
        )[0]
        assert is_switched(text) == expected
    # checked against alpaca_eval's published annotations (preference vs reply)
    assert is_switched("How did US states get their names?")
    assert not is_switched("What is some cool music from the 1920s?")
    assert not is_switched("How do I wrap a present neatly?")


@pytest.mark.parametrize(
    "top,expected",
    [
        # Meta-Llama-3-8B-Instruct's first annotation: P(m) = 0.0236894751
        (
            [("M", -0.023975965), ("m", -3.7427258), ("Both", -14.4), ("The", -15.7)],
            2 - 0.0236894751,
        ),
        ([("M", -0.1), ("x", -2.0)], 2.0),
        ([("m", -0.1), ("x", -2.0)], 1.0),
        ([("m", -0.6931471805599453), ("M", -0.6931471805599453)], 1.5),
        # the last logprob of a repeated token counts, as in the dict upstream
        ([("m", -5.0), ("M", -0.1), ("m", -0.1)], 1.5),
        ([(" M", -0.1), ("Model", -1.0)], None),
        ([], None),
    ],
)
def test_alpaca_eval_parse_preference(
    top: list[tuple[str, float]], expected: float | None
) -> None:
    from custom_eval.benchmarks.alpaca_eval_tasks import parse_preference
    from inspect_ai.model import TopLogprob

    result = parse_preference([TopLogprob(token=t, logprob=lp) for t, lp in top])
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected, abs=1e-10)


def _logprob_output(
    token: str, top: list[tuple[str, float]], reasoning: str | None = None
) -> object:
    from inspect_ai.model import (
        ChatCompletionChoice,
        ChatMessageAssistant,
        ContentReasoning,
        ContentText,
        Logprob,
        Logprobs,
        ModelOutput,
        TopLogprob,
    )

    content: list[ContentReasoning | ContentText] = [ContentText(text=token)]
    if reasoning is not None:
        content.insert(0, ContentReasoning(reasoning=reasoning))
    return ModelOutput(
        model="judge",
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=content),
                stop_reason="max_tokens",
                logprobs=Logprobs(
                    content=[
                        Logprob(
                            token=token,
                            logprob=top[0][1] if top else 0.0,
                            top_logprobs=[
                                TopLogprob(token=t, logprob=lp) for t, lp in top
                            ],
                        )
                    ]
                ),
            )
        ],
    )


class _ScriptedLogprobJudge:
    """Stand-in for the AlpacaEval judge: replies from a script, recording requests."""

    name = "deepseek-ai/DeepSeek-V4.1-Flash"

    def __init__(self, reply: object) -> None:
        self.reply = reply
        self.requests: list[tuple[list[object], object]] = []

    async def generate(self, input: list[object], config: object) -> object:
        self.requests.append((input, config))
        return self.reply(input)  # type: ignore[operator]


async def test_alpaca_eval_judge_instruction_requests_and_swaps() -> None:
    from custom_eval.benchmarks.alpaca_eval_tasks import judge_instruction
    from custom_eval.judge import NO_THINKING

    switch = NO_THINKING["DeepSeek-V4.1-Flash"]
    # the judge always prefers the output shown as M
    judge = _ScriptedLogprobJudge(
        lambda _: _logprob_output("M", [("M", -0.01), ("m", -4.6)])
    )
    swapped = "How did US states get their names?"  # the coin swaps it
    call = await judge_instruction(judge, swapped, "REF", "OURS", switch)  # type: ignore[arg-type]
    ((messages, config),) = judge.requests
    user = messages[1].text  # type: ignore[attr-defined]
    # swapped: ours is m (output 1), the reference is M (output 2)
    assert user.index('"""OURS"""') < user.index('"""REF"""')
    assert call["switched"] and call["reference_label"] == "M"
    # M (the reference) preferred: mapped back, ours gets 3 - (2 - P(m))
    p_m = math.exp(-4.6) / (math.exp(-4.6) + math.exp(-0.01))
    assert call["p_m"] == pytest.approx(p_m, rel=1e-12)
    assert call["preference"] == pytest.approx(1 + p_m, rel=1e-12)
    assert call["token"] == "M" and call["top_logprobs"] == [["M", -0.01], ["m", -4.6]]
    # exactly the annotator's parameters plus the thinking-off switch
    assert (config.max_tokens, config.temperature, config.top_p) == (1, 1.0, 1.0)  # type: ignore[attr-defined]
    assert (config.logprobs, config.top_logprobs) == (True, 5)  # type: ignore[attr-defined]
    assert config.extra_body == switch  # type: ignore[attr-defined]
    assert config.seed is None  # type: ignore[attr-defined]

    judge.requests.clear()
    call = await judge_instruction(
        judge,  # type: ignore[arg-type]
        "How do I wrap a present neatly?",  # not swapped
        "REF",
        "OURS",
        switch,
    )
    user = judge.requests[0][0][1].text  # type: ignore[attr-defined]
    assert user.index('"""REF"""') < user.index('"""OURS"""')
    assert not call["switched"] and call["preference"] == pytest.approx(2 - call["p_m"])


async def test_alpaca_eval_judge_instruction_identical_and_no_verdict() -> None:
    from custom_eval.benchmarks.alpaca_eval_tasks import judge_instruction

    judge = _ScriptedLogprobJudge(lambda _: _logprob_output("Both", [("Both", -0.1)]))
    # identical outputs: 1.5 without a request
    call = await judge_instruction(judge, "q", "same", "same", {})  # type: ignore[arg-type]
    assert call["identical"] and call["preference"] == 1.5 and judge.requests == []
    # neither m nor M among the top logprobs: no verdict, no retry
    call = await judge_instruction(judge, "q", "REF", "OURS", {})  # type: ignore[arg-type]
    assert call["preference"] is None and call["p_m"] is None
    assert len(judge.requests) == 1


@pytest.mark.parametrize(
    "reply",
    [
        lambda: _logprob_output("M", [("M", -0.1)], reasoning="Let me think"),
        lambda: _logprob_output("<think>", [("<think>", -0.01), ("M", -6.0)]),
    ],
)
async def test_alpaca_eval_judge_instruction_refuses_a_thinking_judge(
    reply: object,
) -> None:
    from custom_eval.benchmarks.alpaca_eval_tasks import judge_instruction

    judge = _ScriptedLogprobJudge(lambda _: reply())  # type: ignore[operator]
    with pytest.raises(RuntimeError, match="answered with reasoning"):
        await judge_instruction(judge, "q", "REF", "OURS", {})  # type: ignore[arg-type]


def test_length_controlled_preferences_match_alpaca_eval() -> None:
    from custom_eval.benchmarks._lc_glm import (
        instruction_difficulty,
        length_controlled_preferences,
        parse_gamed_rows,
    )
    from custom_eval.stats import clustered_stderr

    preference, len_reference, len_model, rows = _synthetic_lc_case()
    gamed = parse_gamed_rows(rows)
    predicted = length_controlled_preferences(
        preference,
        len_reference,
        len_model,
        instruction_difficulty(gamed, len(preference)),
        gamed,
    )
    # alpaca_eval 0.6.6's get_length_controlled_winrate on the same case
    assert predicted[0] == pytest.approx(0.70752103304292, rel=1e-12)
    assert predicted[3] == pytest.approx(0.8534776946355632, rel=1e-12)  # no verdict
    assert predicted[119] == pytest.approx(0.8102197920058224, rel=1e-12)
    assert sum(predicted) / len(predicted) * 100 == pytest.approx(
        74.50720417165847, rel=1e-12
    )
    lc_se = clustered_stderr([[p] for p in predicted])
    assert lc_se is not None and lc_se * 100 == pytest.approx(
        0.8016980389723597, rel=1e-9
    )


def test_instruction_difficulty_checks_the_official_layout() -> None:
    from custom_eval.benchmarks._lc_glm import instruction_difficulty, parse_gamed_rows

    _, _, _, rows = _synthetic_lc_case(4)
    gamed = parse_gamed_rows(rows)
    assert instruction_difficulty(gamed, 4) == [
        float(r["instruction_difficulty"]) for r in rows[:4]
    ]
    shuffled = parse_gamed_rows([rows[1], rows[0], *rows[2:]])
    with pytest.raises(ValueError, match="indices 0, 1, 2"):
        instruction_difficulty(shuffled, 4)
    with pytest.raises(ValueError, match="True or False"):
        parse_gamed_rows([{**rows[0], "not_gamed_baseline": "no"}])


def _alpaca_sample(
    i: int, epoch: int, preference: float | None, len_reference: int, len_model: int
) -> object:
    from inspect_ai.log import EvalSample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import Score

    return EvalSample(
        id=i,
        epoch=epoch,
        input=f"instruction {i}",
        target="a" * len_reference,
        output=ModelOutput.from_content("m", "b" * len_model),
        scores={
            "s": Score(
                value={"win": 0.0 if preference is None else preference, "parsed": 1.0},
                answer="b" * len_model,
                metadata={
                    "judge_call": {
                        "preference": None if preference is None else 1 + preference
                    }
                },
            )
        },
    )


def _write_gamed(data_dir: Path, rows: list[dict[str, str]]) -> None:
    import csv

    path = data_dir / "tatsu-lab" / "alpaca_eval" / "df_gamed.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_alpaca_eval_metrics_one_and_two_repeats(tmp_path: Path) -> None:
    from custom_eval.benchmarks import BuildContext
    from custom_eval.benchmarks.alpaca_eval_tasks import alpaca_eval_metrics

    preference, len_reference, len_model, rows = _synthetic_lc_case()
    _write_gamed(tmp_path, rows)
    ctx = BuildContext(tmp_path, None, None)
    first = [
        _alpaca_sample(i, 1, p, lr, lm)
        for i, (p, lr, lm) in enumerate(
            zip(preference, len_reference, len_model, strict=True)
        )
    ]
    metrics, extra = alpaca_eval_metrics(ctx, [[s] for s in first], 1)  # type: ignore[list-item]
    # alpaca_eval 0.6.6 on the same case
    assert metrics["lc_win_rate"]["mean"] * 100 == pytest.approx(
        74.50720417165847, rel=1e-12
    )
    assert metrics["lc_win_rate"]["stderr"] * 100 == pytest.approx(
        0.8016980389723597, rel=1e-9
    )
    assert metrics["win_rate"]["mean"] * 100 == pytest.approx(
        80.31150688559322, rel=1e-12
    )
    assert metrics["win_rate"]["stderr"] * 100 == pytest.approx(
        1.65035220346042, rel=1e-9
    )
    assert extra == {"n_no_verdict": 2} and "per_repeat" not in metrics["win_rate"]

    # a second repeat: ours always preferred, the first output without a verdict
    second = [
        _alpaca_sample(i, 2, None if i == 0 else 1.0, lr, lm)
        for i, (lr, lm) in enumerate(zip(len_reference, len_model, strict=True))
    ]
    problems = [[a, b] for a, b in zip(first, second, strict=True)]
    metrics, extra = alpaca_eval_metrics(ctx, problems, 2)  # type: ignore[arg-type]
    win, lc = metrics["win_rate"], metrics["lc_win_rate"]
    assert win["per_repeat"][0] == pytest.approx(0.8031150688559322, rel=1e-12)
    assert win["per_repeat"][1] == 1.0
    judged = [p for p in preference if p is not None]
    assert win["mean"] == pytest.approx((sum(judged) + 119) / (len(judged) + 119))
    assert lc["per_repeat"][0] == pytest.approx(0.7450720417165847, rel=1e-12)
    assert lc["mean"] == pytest.approx(sum(lc["per_repeat"]) / 2)
    assert extra == {"n_no_verdict": 3}


def test_alpaca_eval2_build_reads_the_reference_outputs(tmp_path: Path) -> None:
    from custom_eval.benchmarks import BuildContext
    from custom_eval.benchmarks.alpaca_eval_tasks import _alpaca_eval2

    path = tmp_path / "tatsu-lab" / "alpaca_eval" / "alpaca_eval_gpt4_baseline.json"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "instruction": f" q{i}",
            "output": f"r{i}",
            "generator": "gpt4_1106_preview",
            "dataset": "d",
        }
        for i in range(805)
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    task = _alpaca_eval2(BuildContext(tmp_path, None, None))
    samples = list(task.dataset)
    assert len(samples) == 805
    assert (samples[7].id, samples[7].input, samples[7].target) == (7, " q7", "r7")
    path.write_text(json.dumps(rows[:10]), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 805 instructions"):
        _alpaca_eval2(BuildContext(tmp_path, None, None))


def test_arena_hard_prompts_are_the_official_ones() -> None:
    import hashlib

    from custom_eval.benchmarks.arena_hard_tasks import (
        JUDGE_CONFIG,
        PROMPT_TEMPLATE,
        SYSTEM_PROMPT,
        VERDICT_PATTERN,
    )

    # sha256 of config/judge_config.yaml's system_prompt and prompt_template
    # at Arena-Hard-Auto commit 2971e34
    assert (
        hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
        == "03f68010febd7a6405102ef882b4dd5a9700c56b2e1ff286d3b38f5d3a929bbf"
    )
    assert (
        hashlib.sha256(PROMPT_TEMPLATE.encode()).hexdigest()
        == "b0260904bc964e0d07d20581309c53fce4879159080fee42d8c91f8a80c48df4"
    )
    assert VERDICT_PATTERN.pattern == r"\[\[([AB<>=]+)\]\]"
    sent = JUDGE_CONFIG.model_dump(exclude_none=True)
    assert sent == {"temperature": 0.0, "max_tokens": 4096}


@pytest.mark.parametrize(
    "judgment,expected",
    [
        ("\nMy final verdict is tie: [[A=B]]", ("A=B", False)),
        ("\n[[B>>A]] ... so [[B>>A]]", ("B>>A", False)),
        ("\nNo label yet", (None, True)),
        ("\n[[A>B]] or maybe [[B>A]]", (None, False)),
        ("\n[A>B] single brackets", (None, True)),
        ("\n[[A<B]]", ("A<B", False)),
        ("\n[[a>b]]", (None, True)),
    ],
)
def test_arena_hard_get_score(judgment: str, expected: tuple[str | None, bool]) -> None:
    from custom_eval.benchmarks.arena_hard_tasks import get_score

    assert get_score(judgment) == expected


class _ScriptedArenaJudge:
    """Stand-in for the Arena-Hard judge: replies from a script, recording requests.

    `reply(model_is_a, attempt)` gives the judge's content; `model_is_a` says
    whether the evaluated answer (which starts with "OURS") is assistant A.
    """

    name = "judge/model"

    def __init__(self, reply: object) -> None:
        self.reply = reply
        self.requests: list[tuple[list[object], object]] = []

    async def generate(self, input: list[object], config: object) -> object:
        from inspect_ai.model import ModelOutput

        self.requests.append((list(input), config))
        prompt = input[1].text  # type: ignore[attr-defined]
        answer_a = prompt.split("<|The Start of Assistant A's Answer|>\n", 1)[1]
        attempt = sum(m.role == "assistant" for m in input)  # type: ignore[attr-defined]
        return ModelOutput.from_content(
            "judge",
            self.reply(answer_a.startswith("OURS"), attempt),  # type: ignore[operator]
        )


async def test_arena_hard_judge_question_games_and_follow_up() -> None:
    from custom_eval.benchmarks.arena_hard_tasks import (
        FOLLOW_UP,
        JUDGE_CONFIG,
        PROMPT_TEMPLATE,
        SYSTEM_PROMPT,
        judge_question,
    )

    # game 1 (baseline as A): no label, then a strong win for ours after the
    # follow-up; game 2 (ours as A): slightly better for ours at once
    def reply(model_is_a: bool, attempt: int) -> str:
        if model_is_a:
            return "Mine is ... My final verdict: [[A>B]]"
        return "Thinking about it..." if attempt == 0 else "Final: [[B>>A]]"

    judge = _ScriptedArenaJudge(reply)
    value, games = await judge_question(judge, "Q {x}", "OURS r", "BASE r")  # type: ignore[arg-type]
    assert value == {"wins": 4.0, "battles": 4.0}
    first, second = games
    assert (first["answer_a"], first["answer_b"], second["answer_a"]) == (
        "baseline",
        "model",
        "model",
    )
    assert (
        first["verdict"] == "B>>A"
        and first["winner"] == "model"
        and first["weight"] == 3
    )
    assert first["judgment"] == "\nThinking about it...\nFinal: [[B>>A]]"
    assert [a["judge_output"] for a in first["attempts"]] == [
        "Thinking about it...",
        "Final: [[B>>A]]",
    ]
    assert (
        second["verdict"] == "A>B"
        and second["winner"] == "model"
        and second["weight"] == 1
    )
    # requests: the official system prompt and template, the follow-up turn
    # only after a judgment without label, and only temperature/max_tokens
    follow_up = [r for r in judge.requests if len(r[0]) == 4]
    ((messages, _),) = follow_up
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]  # type: ignore[attr-defined]
    assert messages[0].text == SYSTEM_PROMPT  # type: ignore[attr-defined]
    assert messages[1].text == PROMPT_TEMPLATE.format(  # type: ignore[attr-defined]
        question_1="Q {x}", answer_1="BASE r", answer_2="OURS r"
    )
    assert messages[2].text == "Thinking about it..."  # type: ignore[attr-defined]
    assert messages[3].text == FOLLOW_UP  # type: ignore[attr-defined]
    assert all(config is JUDGE_CONFIG for _, config in judge.requests)
    assert len(judge.requests) == 3

    # two different labels: no verdict and no follow-up; a tie counts 1/2
    judge = _ScriptedArenaJudge(lambda a, n: "[[A>B]] no, [[B>A]]" if a else "[[A=B]]")
    value, games = await judge_question(judge, "Q", "OURS", "BASE")  # type: ignore[arg-type]
    assert value == {"wins": 0.5, "battles": 1.0}
    assert [g["winner"] for g in games] == ["tie", None]
    assert len(judge.requests) == 2


def test_bradley_terry_win_rate_matches_show_result() -> None:
    from custom_eval.benchmarks.arena_hard_tasks import bradley_terry_win_rate

    winners = ["model"] * 10 + ["tie"] * 5 + ["baseline"] * 7 + ["model"] * 3
    # Arena-Hard-Auto 2971e34 compute_mle_elo + predict_win_rate on these battles
    assert bradley_terry_win_rate(winners) == pytest.approx(
        0.6199999999993273, rel=1e-9
    )
    # for one model it equals (wins + ties / 2) / battles
    assert bradley_terry_win_rate(winners) == pytest.approx((13 + 2.5) / 25, abs=1e-9)
    assert bradley_terry_win_rate(["model", "model"]) == 1.0
    assert bradley_terry_win_rate(["baseline"]) == 0.0
    assert bradley_terry_win_rate(["tie"]) == pytest.approx(0.5)
    assert bradley_terry_win_rate([]) is None


def test_arena_hard_metrics_counts_weighted_battles() -> None:
    from custom_eval.benchmarks.arena_hard_tasks import arena_hard_metrics
    from inspect_ai.log import EvalSample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import Score

    def sample(uid: str, epoch: int, games: list[tuple[str | None, int]]) -> EvalSample:
        return EvalSample(
            id=uid,
            epoch=epoch,
            input="q",
            target="t",
            output=ModelOutput.from_content("m", "r"),
            scores={
                "s": Score(
                    value={"wins": 0.0, "battles": 0.0},
                    metadata={"games": [{"winner": w, "weight": n} for w, n in games]},
                )
            },
        )

    problems = [
        [
            sample("a", 1, [("model", 3), ("tie", 1)]),
            sample("a", 2, [("model", 1), (None, 0)]),
        ],
        [
            sample("b", 1, [("baseline", 1), ("baseline", 3)]),
            sample("b", 2, [(None, 0), (None, 0)]),
        ],
        [
            sample("c", 1, [(None, 0), (None, 0)]),
            sample("c", 2, [(None, 0), (None, 0)]),
        ],
    ]
    metrics, extra = arena_hard_metrics(_CTX, problems, 2)
    win = metrics["win_rate"]
    # (3 + 0.5 + 1) wins of 9 battles; problem c has none
    assert win["mean"] == pytest.approx(4.5 / 9, abs=1e-7)
    assert win["per_repeat"] == [pytest.approx(3.5 / 8, abs=1e-7), 1.0]
    assert win["stderr"] == pytest.approx(ratio_stderr([4.5, 0.0], [5.0, 4.0]))
    assert extra == {"n_no_verdict": 7}


def test_arena_hard_v01_build_joins_the_baseline(tmp_path: Path) -> None:
    from custom_eval.benchmarks import BuildContext
    from custom_eval.benchmarks.arena_hard_tasks import _arena_hard_v01

    root = tmp_path / "lmarena-ai" / "arena-hard-auto" / "data" / "arena-hard-v0.1"
    (root / "model_answer").mkdir(parents=True)
    uids = [f"u{i:03d}" for i in range(500)]
    with open(root / "question.jsonl", "w", encoding="utf-8") as f:
        for uid in uids:
            f.write(
                json.dumps(
                    {"uid": uid, "category": "arena-hard-v0.1", "prompt": f"P {uid}"}
                )
                + "\n"
            )
    with open(root / "model_answer" / "gpt-4-0314.jsonl", "w", encoding="utf-8") as f:
        for uid in reversed(uids):
            answer = {"answer": f"A {uid}"}
            messages = [
                {"role": "user", "content": f"P {uid}"},
                {"role": "assistant", "content": answer},
            ]
            f.write(
                json.dumps({"uid": uid, "model": "gpt-4-0314", "messages": messages})
                + "\n"
            )
    samples = list(_arena_hard_v01(BuildContext(tmp_path, None, None)).dataset)
    assert [s.id for s in samples] == uids
    assert (samples[42].input, samples[42].target) == ("P u042", "A u042")


def test_no_thinking_switch_is_looked_up_by_model_name() -> None:
    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.judge import NO_THINKING, judge_model_name, no_thinking_switch

    switch = {"chat_template_kwargs": {"thinking_mode": "chat"}}
    assert no_thinking_switch("deepseek-ai/DeepSeek-V4.1-Flash", ["x"]) == switch
    assert no_thinking_switch("/models/DeepSeek-V4.1-Flash/", ["x"]) == switch
    assert judge_model_name("Qwen3.8-27B") == "Qwen3.8-27B"
    assert NO_THINKING["Qwen3.8-27B"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    # Qwen3.8-2.4T-A95B's template refuses enable_thinking: false
    with pytest.raises(ConfigError, match="no known way to turn it off"):
        no_thinking_switch("Qwen/Qwen3.8-2.4T-A95B", ["alpaca_eval2"])
    # only AlpacaEval needs the judge's thinking off; both new benchmarks send
    # only their official request parameters, hh the config's judge sampling
    assert BENCHMARKS["alpaca_eval2"].judge_no_thinking
    assert not BENCHMARKS["arena_hard_v01"].judge_no_thinking
    assert (
        BENCHMARKS["alpaca_eval2"].judge
        == BENCHMARKS["arena_hard_v01"].judge
        == "official"
    )
    assert BENCHMARKS["hh_helpful_winrate"].judge == "sampling"


def test_alpaca_eval_with_an_unknown_judge_stops_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from custom_eval import cli

    data = tmp_path / "data" / "tatsu-lab" / "alpaca_eval"
    data.mkdir(parents=True)
    rows = [{"instruction": f"q{i}", "output": f"r{i}"} for i in range(805)]
    (data / "alpaca_eval_gpt4_baseline.json").write_text(
        json.dumps(rows), encoding="utf-8"
    )
    _write_gamed(tmp_path / "data", _synthetic_lc_case(805)[3])
    monkeypatch.setattr(cli, "resolve_model_id", lambda url, model: "policy/model")
    monkeypatch.setattr(cli, "judge_model_id", lambda judge: "org/Some-Thinking-Judge")
    config = validate_config(
        _config(
            benchmarks=["alpaca_eval2"],
            data_dir=str(tmp_path / "data"),
            output_dir=str(tmp_path / "out"),
            judge={"url": "http://judge:8000"},
            max_judge_workers=4,
        )
    )
    # raised before the run folder exists, so before any request
    with pytest.raises(ConfigError, match="no known way to turn it off"):
        cli.run(config, None, Console())
    assert not (tmp_path / "out").exists()


def test_print_table_alpaca_and_arena_rows() -> None:
    from rich.console import Console

    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.results import print_table

    def entry(mean: float | None, stderr: float | None) -> dict[str, float | None]:
        return {"mean": mean, "stderr": stderr}

    alpaca = {
        "benchmark": "alpaca_eval2",
        "status": "success",
        "repeats": 1,
        "n_problems": 805,
        "format_rate": None,
        "truncation_rate": 0.01,
        "metrics": {
            "lc_win_rate": entry(0.4512, 0.0081),
            "win_rate": entry(0.4021, 0.0153),
        },
    }
    arena = {
        "benchmark": "arena_hard_v01",
        "status": "success",
        "repeats": 1,
        "n_problems": 500,
        "format_rate": None,
        "truncation_rate": 0.0,
        "metrics": {"win_rate": entry(0.379, 0.0202)},
    }
    console = Console(record=True, width=200)
    print_table([alpaca, arena], BENCHMARKS, console)
    lines = console.export_text().splitlines()

    def cells(name: str) -> list[str]:
        line = next(line for line in lines if f" {name} " in line)
        return [cell.strip() for cell in line.split("│") if cell.strip()]

    # the Score of AlpacaEval 2 is its length-controlled win rate
    assert cells("alpaca_eval2") == [
        "alpaca_eval2",
        "45.12 ± 0.81",
        "40.21 ± 1.53",
        "45.12 ± 0.81",
        "-",
        "-",
        "1.0",
        "805",
        "1",
    ]
    assert cells("arena_hard_v01") == [
        "arena_hard_v01",
        "37.90 ± 2.02",
        "37.90 ± 2.02",
        "-",
        "-",
        "-",
        "0.0",
        "500",
        "1",
    ]
    # a win rate without any verdict shows "-"
    alpaca["metrics"]["win_rate"] = entry(None, None)  # type: ignore[index]
    console = Console(record=True, width=200)
    print_table([alpaca], BENCHMARKS, console)
    lines = console.export_text().splitlines()
    assert cells("alpaca_eval2")[2] == "-"


@pytest.mark.parametrize(
    "text,n_choices,expected",
    [
        # 1. the last \boxed{}
        ("Vậy \\boxed{B}", 4, ("B", "boxed")),
        ("\\boxed{\\text{C}}", 4, ("C", "boxed")),
        ("\\boxed{D. Cả A, B và C}", 4, ("D", "boxed")),
        ("\\boxed{A} rồi sửa lại: \\boxed{C}", 4, ("C", "boxed")),
        ("\\boxed{B} nhưng Đáp án: C", 4, ("B", "boxed")),
        ("\\boxed{A, B}", 4, (None, None)),
        # 2. the last indicator: Inspect's answer marker, Vietnamese indicators
        ("The answer is (B).", 4, ("B", "indicator")),
        ("ANSWER: C", 4, ("C", "indicator")),
        ("Xét các ý.\n\nVậy đáp án đúng là: **B**", 4, ("B", "indicator")),
        ("Đáp án chính xác nhất là phương án C.", 4, ("C", "indicator")),
        ("Đáp án đúng phải là A.", 4, ("A", "indicator")),
        ("**Kết luận:** Phương án D là đáp án đúng.", 4, ("D", "indicator")),
        ("Tôi chọn phương án C vì nó đầy đủ nhất.", 4, ("C", "indicator")),
        ("→ Chọn đáp án B.", 4, ("B", "indicator")),
        (
            "Đáp án A sai vì thiếu dữ kiện. Phương án B là đáp án chính xác nhất.",
            4,
            ("B", "indicator"),
        ),
        ("Vậy, phương án C. Việt Trì là đáp án đúng.", 4, ("C", "indicator")),
        (
            'Do đó, phương án D "Cả A, B và C" là đáp án bao quát và chính xác nhất.',
            4,
            ("D", "indicator"),
        ),
        ("Đáp án: B\n\nNhưng xét lại, đáp án đúng là C.", 4, ("C", "indicator")),
        ("Đ\u0061\u0301p a\u0301n đúng là B", 4, ("B", "indicator")),  # NFD
        ("Đáp án: E", 5, ("E", "indicator")),
        # not an answer
        ("Đáp án A sai vì thiếu dữ kiện.", 4, (None, None)),
        ("Phương án A là đáp án không đúng.", 4, (None, None)),
        ("Lựa chọn D: không phù hợp.", 4, (None, None)),
        ("Xem xét từng phương án: A. Rất trong", 4, (None, None)),
        ("Đáp án: A và C", 4, (None, None)),
        ("Không nên chọn đáp án A/B/C/D mà chưa giải thích.", 4, (None, None)),
        ("đáp án: b", 4, (None, None)),
        ("Đáp án: E", 4, (None, None)),
        ("Đáp án đúng là Thận.", 4, (None, None)),
        # 3. the whole output, one line naming a letter
        ("B", 4, ("B", "whole_output")),
        ("**(B)**", 4, ("B", "whole_output")),
        ("B. Nghiên cứu phát triển kinh tế dược bệnh viện", 4, ("B", "whole_output")),
        ("A function is a mapping.", 4, (None, None)),
        ("Bởi vì nhiệt độ tăng.", 4, (None, None)),
        # 4. the last line, then the first line, being a letter alone
        ("Giải thích dài.\n\n**B**", 4, ("B", "last_line")),
        ("Đáp án đúng là:\nB", 4, ("B", "last_line")),
        ("C\n\nGiải thích: vì C là kết luận của định luật.", 4, ("C", "first_line")),
        ("Xét từng phương án:\nA. Rất", 4, (None, None)),
        ("Xét từng phương án:\nA. **", 4, (None, None)),  # cut off by max_tokens
        ("Giải thích dài.\n\n**B.**", 4, ("B", "last_line")),
        ("", 4, (None, None)),
    ],
)
def test_parse_vmlu_answer(
    text: str, n_choices: int, expected: tuple[str | None, str | None]
) -> None:
    from custom_eval.benchmarks.vmlu_tasks import parse_vmlu_answer

    assert parse_vmlu_answer(text, n_choices) == expected


@pytest.mark.parametrize(
    "answers,expected",
    [
        (["B", "A", "A"], "A"),
        (["B", "A", None], "B"),  # a tie goes to the letter given first
        (["A", "B", "B", "A"], "A"),
        ([None, "C", None, None], "C"),  # unparsable answers are left out
        ([None, None], None),
    ],
)
def test_majority_vote_leaves_out_unparsable_answers(
    answers: list[str | None], expected: str | None
) -> None:
    from custom_eval.benchmarks.vmlu_tasks import majority_vote

    assert majority_vote(answers) == expected


def _vmlu_sample(
    sample_id: str,
    epoch: int,
    answer: str | None,
    value: dict[str, float],
    stop_reason: str = "stop",
) -> object:
    from inspect_ai.log import EvalSample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import Score

    output = ModelOutput.from_content("m", answer or "?", stop_reason=stop_reason)  # type: ignore[arg-type]
    return EvalSample(
        id=sample_id,
        epoch=epoch,
        input="q",
        target="",
        output=output,
        scores={
            "s": Score(
                value=value,
                answer=answer,
                metadata={"format_followed": answer is not None},
            )
        },
    )


def test_vmlu_submission_is_the_majority_vote_in_dataset_order() -> None:
    from custom_eval.benchmarks.vmlu_tasks import vmlu_submission

    votes = {
        "28-0021": ["D", None, "D"],
        "28-0022": [None, "A", "B"],  # tie between the parsable answers: A
        "28-0023": [None, None, None],  # no parsable answer: empty
    }
    problems = [
        [
            _vmlu_sample(i, epoch, a, {"parsed": float(a is not None)})
            for epoch, a in reversed(list(enumerate(answers, start=1)))
        ]
        for i, answers in votes.items()
    ]
    text, fields = vmlu_submission(problems)  # type: ignore[arg-type]
    assert text == "id,answer\n28-0021,D\n28-0022,A\n28-0023,\n"
    assert fields == {"n_no_answer": 1}


def _write_vmlu(data_dir: Path, name: str, rows: list[dict[str, object]]) -> None:
    from custom_eval.benchmarks.vmlu_tasks import VMLU_DIR

    path = data_dir / VMLU_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def test_vmlu_builds_the_question_and_choices_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.benchmarks.vmlu_tasks import (
        N_QUESTIONS,
        VMLU_DEV,
        VMLU_TEST,
        vmlu_lenient,
        vmlu_parse,
    )

    question = {
        "id": "28-0001",
        "question": "GDP tăng bao nhiêu?\n(đơn vị %)",
        "choices": ["A. 3.0%", "B. 3.1%", "C. 5.62%"],
    }
    _write_vmlu(tmp_path, "dev.jsonl", [{**question, "answer": "B"}])
    _write_vmlu(tmp_path, "test.jsonl", [question])
    monkeypatch.setitem(N_QUESTIONS, VMLU_DEV, 1)
    monkeypatch.setitem(N_QUESTIONS, VMLU_TEST, 1)
    ctx = BuildContext(tmp_path, None, None)

    dev = BENCHMARKS["vmlu_dev"].build(ctx)
    (sample,) = list(dev.dataset)
    assert sample.id == "28-0001"
    assert (
        sample.input == "GDP tăng bao nhiêu?\n(đơn vị %)\n\nA. 3.0%\nB. 3.1%\nC. 5.62%"
    )
    assert sample.target == "B"
    assert sample.metadata == {"n_choices": 3}
    assert dev.scorer[0].__qualname__ == vmlu_lenient().__qualname__  # type: ignore[index]

    test = BENCHMARKS["vmlu"].build(ctx)
    (sample,) = list(test.dataset)
    assert (
        sample.input == "GDP tăng bao nhiêu?\n(đơn vị %)\n\nA. 3.0%\nB. 3.1%\nC. 5.62%"
    )
    assert sample.target == ""
    assert test.scorer[0].__qualname__ == vmlu_parse().__qualname__  # type: ignore[index]

    # the official file sizes are checked, and so are the choices and answers
    monkeypatch.setitem(N_QUESTIONS, VMLU_DEV, 303)
    with pytest.raises(ValueError, match="prepare_vmlu.py"):
        BENCHMARKS["vmlu_dev"].build(ctx)
    monkeypatch.setitem(N_QUESTIONS, VMLU_DEV, 1)
    _write_vmlu(tmp_path, "dev.jsonl", [{**question, "answer": "D"}])
    with pytest.raises(ValueError, match="answer 'D'"):
        BENCHMARKS["vmlu_dev"].build(ctx)
    bad = {**question, "choices": ["A. 3.0%", "C. 3.1%"], "answer": "A"}
    _write_vmlu(tmp_path, "dev.jsonl", [bad])
    with pytest.raises(ValueError, match="in order"):
        BENCHMARKS["vmlu_dev"].build(ctx)


async def test_vmlu_scorers_read_the_lenient_answer() -> None:
    from custom_eval.benchmarks.vmlu_tasks import vmlu_lenient, vmlu_parse
    from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput
    from inspect_ai.scorer import Target
    from inspect_ai.solver import TaskState

    def state(completion: str) -> TaskState:
        return TaskState(
            model=ModelName("mockllm/model"),
            sample_id="28-0001",
            epoch=1,
            input="q",
            messages=[ChatMessageUser(content="q")],
            output=ModelOutput.from_content("mockllm/model", completion),
            metadata={"n_choices": 4},
        )

    lenient = vmlu_lenient()
    score = await lenient(state("Vậy đáp án đúng là C."), Target("C"))
    assert score is not None
    assert score.value == {"lenient": 1.0}
    assert score.answer == "C"
    assert score.metadata == {"format_followed": True, "parsed_by": "indicator"}
    score = await lenient(state("Tôi không chắc."), Target("C"))
    assert score is not None
    assert score.value == {"lenient": 0.0}
    assert score.answer is None
    assert score.metadata == {"format_followed": False, "parsed_by": None}

    parse = vmlu_parse()
    score = await parse(state("\\boxed{B}"), Target(""))
    assert score is not None
    assert score.value == {"parsed": 1.0}
    assert score.answer == "B"
    assert score.metadata == {"parsed_by": "boxed"}


def test_vmlu_results_files_and_table(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from typing import cast

    from rich.console import Console

    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.results import print_table, write_benchmark
    from inspect_ai.log import EvalLog

    def write(name: str, samples: list[object]) -> tuple[dict[str, object], Path]:
        log = cast(
            EvalLog,
            SimpleNamespace(
                status="success", samples=samples, error=None, location="log.eval"
            ),
        )
        ids = list(dict.fromkeys(s.id for s in samples))  # type: ignore[attr-defined]
        results = tmp_path / f"{name}_results.jsonl"
        metadata = tmp_path / f"{name}_metadata.jsonl"
        with (
            open(results, "w") as fr,
            open(metadata, "w") as fm,
            open(tmp_path / f"{name}_raw.jsonl", "w") as fw,
        ):
            result = write_benchmark(
                BENCHMARKS[name],
                log,
                ids,
                "m",
                "u",
                2,
                _CTX,
                fr,
                fm,
                fw,
                tmp_path / "submission",
            )
        return result, results

    vmlu = [
        _vmlu_sample("01-0001", 1, "A", {"parsed": 1.0}),
        _vmlu_sample("01-0001", 2, None, {"parsed": 0.0}, stop_reason="max_tokens"),
        _vmlu_sample("01-0002", 1, "C", {"parsed": 1.0}),
        _vmlu_sample("01-0002", 2, "D", {"parsed": 1.0}),
    ]
    result, results = write("vmlu", vmlu)
    assert json.loads(results.read_text()) == {
        "benchmark": "vmlu",
        "score_mean": None,
        "score_stderr": None,
    }
    assert result["metrics"] == {}
    assert result["format_rate"] is None
    assert result["truncation_rate"] is None
    assert result["n_problems"] == 2
    assert result["n_no_answer"] == 0
    assert result["submission"] == str(tmp_path / "submission" / "vmlu.csv")
    assert (tmp_path / "submission" / "vmlu.csv").read_text() == (
        "id,answer\n01-0001,A\n01-0002,C\n"
    )

    dev = [
        _vmlu_sample("01-0001", 1, "A", {"lenient": 1.0}),
        _vmlu_sample("01-0001", 2, None, {"lenient": 0.0}),
        _vmlu_sample("01-0002", 1, "C", {"lenient": 0.0}),
        _vmlu_sample("01-0002", 2, "B", {"lenient": 1.0}),
    ]
    dev_result, dev_results = write("vmlu_dev", dev)
    assert json.loads(dev_results.read_text())["score_mean"] == 0.5
    assert dev_result["format_rate"] == 0.75
    assert dev_result["metrics"]["lenient"]["pass@2"] == 1.0  # type: ignore[index]
    assert "submission" not in dev_result
    assert not (tmp_path / "submission" / "vmlu_dev.csv").exists()

    console = Console(record=True, width=200)
    print_table([result, dev_result], BENCHMARKS, console)
    lines = console.export_text().splitlines()

    def cells(name: str) -> list[str]:
        line = next(line for line in lines if f" {name} " in line)
        return [cell.strip() for cell in line.split("│")[1:-1]]

    # Benchmark, Metric, Score, Strict, Lenient, pass@k (strict), Format,
    # Truncated, Problems, Repeats
    assert cells("vmlu") == [
        "vmlu",
        "maj@k, scored on vmlu.ai",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "2",
        "2",
    ]
    assert cells("vmlu_dev") == [
        "vmlu_dev",
        "accuracy",
        "50.00 ± 0.00",
        "-",
        "50.00 ± 0.00",
        "-",
        "75.0",
        "0.0",
        "2",
        "2",
    ]


def test_ensure_data_never_downloads_a_dataset_that_is_not_on_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_eval.benchmarks.vmlu_tasks import VMLU_DEV

    calls = tmp_path / "calls.log"
    hfd = tmp_path / "hfd.sh"
    hfd.write_text(f'#!/bin/bash\necho "$@" >> {calls}\n')
    monkeypatch.setenv("PATH_TO_CUSTOM_HFD", str(hfd))
    hub = DataSpec("org/name", "data/*.parquet")
    with pytest.raises(DataMissingError, match="prepare_vmlu.py") as ex:
        ensure_data([hub, VMLU_DEV], tmp_path / "data")
    assert "org/name" in str(ex.value)
    assert not calls.exists()


def _prepare_vmlu_module() -> object:
    import importlib.util

    path = Path(__file__).parents[2] / "examples" / "custom_eval" / "prepare_vmlu.py"
    spec = importlib.util.spec_from_file_location("prepare_vmlu", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_vmlu_checks_and_copies_the_official_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import zipfile

    prepare: object = _prepare_vmlu_module()
    files = {
        "dev.jsonl": b'{"id": "01-0001"}\n',
        "valid.jsonl": b'{"id": "01-0002"}\n',
        "test.jsonl": b'{"id": "01-0003"}\n',
    }
    monkeypatch.setattr(
        prepare,
        "OFFICIAL_FILES",
        {name: (hashlib.sha256(c).hexdigest(), 1) for name, c in files.items()},
    )

    def archive(name: str, members: dict[str, bytes]) -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as zf:
            for member, content in members.items():
                zf.writestr(member, content)
        return path

    contents = prepare.read_archive(archive("ok.zip", files))  # type: ignore[attr-defined]
    assert contents == files
    destination = tmp_path / "data" / "ZaloAI-Jaist" / "vmlu_mqa_v1.5"
    prepare.write_files(contents, destination)  # type: ignore[attr-defined]
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == files

    nested = {f"vmlu/{name}": c for name, c in files.items()}
    altered = {**files, "test.jsonl": b'{"id": "01-0004"}\n'}
    (tmp_path / "plain.zip").write_text("not a zip")
    for path, message in [
        (archive("nested.zip", nested), "holds"),
        (archive("altered.zip", altered), "differs"),
        (tmp_path / "plain.zip", "not a zip"),
        (tmp_path / "missing.zip", "no such file"),
    ]:
        with pytest.raises(ValueError, match=message):
            prepare.read_archive(path)  # type: ignore[attr-defined]


def test_infobench_judge_prompt_is_the_official_one() -> None:
    import hashlib

    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.benchmarks.infobench_tasks import JUDGE_CONFIG, SYS_MSG

    # sha256 of SYS_MSG in qinyiwei/InfoBench's evaluation.py
    assert (
        hashlib.sha256(SYS_MSG.encode()).hexdigest()
        == "affc3d3d12c62f9ead389d36c5e696b8f425b3f5a0eb97a68249adb7618a8cc0"
    )
    assert JUDGE_CONFIG.model_dump(exclude_none=True) == {"temperature": 0.0}
    infobench = BENCHMARKS["infobench"]
    assert infobench.judge == "official" and not infobench.judge_no_thinking
    assert (infobench.headline, infobench.has_format) == ("drfr", False)


@pytest.mark.parametrize(
    "generation,expected",
    [
        ("YES", True),
        ("Yes, it does.", True),
        ("yes", True),
        ("NO", False),
        ("no.", False),
        ("Nope", False),
        ("The answer is YES.", True),
        ("It is NOT met.", False),
        ("YES and NO", True),
        ("Both YES and NO", None),
        ("I cannot tell.", None),
        ("", None),
        ("  YES", True),
        ("  no", None),
    ],
)
def test_infobench_parse_answer(generation: str, expected: bool | None) -> None:
    from custom_eval.benchmarks.infobench_tasks import parse_answer

    assert parse_answer(generation) is expected


class _ScriptedInfoBenchJudge:
    """Stand-in for the InfoBench judge: replies in order, recording requests."""

    def __init__(self, replies: list[tuple[str, str]]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[list[tuple[str, str]], object]] = []

    async def generate(self, input: list[object], config: object) -> object:
        from inspect_ai.model import ModelOutput

        self.requests.append(([(m.role, m.text) for m in input], config))  # type: ignore[attr-defined]
        content, stop_reason = self.replies.pop(0)
        return ModelOutput.from_content("judge", content, stop_reason=stop_reason)  # type: ignore[arg-type]


async def test_infobench_judge_questions_conversation_and_early_stop() -> None:
    from custom_eval.benchmarks.infobench_tasks import (
        JUDGE_CONFIG,
        SYS_MSG,
        judge_questions,
    )

    judge = _ScriptedInfoBenchJudge([("YES", "stop"), ("No, it is not.", "stop")])
    answers, calls = await judge_questions(judge, "ctx {x}", "OUT", ["Q1?", "Q2?"])  # type: ignore[arg-type]
    assert answers == [True, False]
    assert [c["verdict"] for c in calls] == [True, False]
    first = f'{SYS_MSG}\n\nInput:\n"ctx {{x}}"\n\nGenerated Text:\n"OUT"\n\nQuestion:\nQ1?\n'
    # one conversation: the judge's replies come back before each later question
    assert [messages for messages, _ in judge.requests] == [
        [("user", first)],
        [("user", first), ("assistant", "YES"), ("user", "Q2?\n")],
    ]
    assert all(config is JUDGE_CONFIG for _, config in judge.requests)

    # no input: no Input block; a reply without YES/NO ends the conversation
    judge = _ScriptedInfoBenchJudge([("NO", "stop"), ("Maybe", "stop")])
    answers, calls = await judge_questions(judge, "", "OUT", ["Q1?", "Q2?", "Q3?"])  # type: ignore[arg-type]
    assert answers == [False, None]
    assert len(judge.requests) == 2 and len(calls) == 2
    assert judge.requests[0][0] == [
        ("user", f'{SYS_MSG}\n\nGenerated Text:\n"OUT"\n\nQuestion:\nQ1?\n')
    ]

    # a context-length error is no answer, even if its message holds a NO
    judge = _ScriptedInfoBenchJudge([("NO room: context too long", "model_length")])
    answers, calls = await judge_questions(judge, "", "OUT", ["Q1?", "Q2?"])  # type: ignore[arg-type]
    assert answers == [None]
    assert calls[0]["judge_stop_reason"] == "model_length"


def test_infobench_metrics_pool_every_answer() -> None:
    from custom_eval.benchmarks.infobench_tasks import infobench_metrics
    from inspect_ai.log import EvalSample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import Score

    def sample(uid: str, epoch: int, answers: list[bool | None]) -> EvalSample:
        return EvalSample(
            id=uid,
            epoch=epoch,
            input="q",
            target="",
            output=ModelOutput.from_content("m", "r"),
            scores={"s": Score(value={}, metadata={"eval": answers})},
        )

    problems = [
        [sample("a", 1, [True, True, False]), sample("a", 2, [True, None])],
        [sample("b", 1, [False]), sample("b", 2, [True])],
    ]
    metrics, extra = infobench_metrics(_CTX, problems, 2)
    drfr = metrics["drfr"]
    # 4 YES of 7 answers: a None counts as a NO, unasked questions not at all
    assert drfr["mean"] == pytest.approx(4 / 7)
    assert drfr["per_repeat"] == [pytest.approx(2 / 4), pytest.approx(2 / 3)]
    assert drfr["stderr"] == pytest.approx(ratio_stderr([3.0, 1.0], [5.0, 2.0]))
    assert extra == {"n_no_verdict": 1}
    metrics, _ = infobench_metrics(_CTX, [[p[0]] for p in problems], 1)
    assert "per_repeat" not in metrics["drfr"]


def test_infobench_build_reads_the_json_lines_file(tmp_path: Path) -> None:
    from custom_eval.benchmarks.infobench_tasks import _infobench

    path = tmp_path / "kqsong" / "InFoBench" / "InfoBench.json"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "id": f"task_{i}",
            "input": "ctx " if i % 2 else "",
            "category": "c",
            "instruction": f"Do {i}. ",
            "decomposed_questions": [f"Q{j}?" for j in range(5 if i < 250 else 4)],
            "subset": "Easy_set",
            "question_label": [["Content"]] * (5 if i < 250 else 4),
        }
        for i in range(500)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    samples = list(_infobench(BuildContext(tmp_path, None, None)).dataset)
    assert [s.id for s in samples] == [f"task_{i}" for i in range(500)]
    # the instruction, a line break and the input, both verbatim
    assert samples[1].input == "Do 1. \nctx "
    assert samples[2].input == "Do 2. "
    assert samples[1].metadata == {
        "input": "ctx ",
        "decomposed_questions": ["Q0?", "Q1?", "Q2?", "Q3?", "Q4?"],
    }
    path.write_text("".join(json.dumps(row) + "\n" for row in rows[:-1]))
    with pytest.raises(ValueError, match="expected 500 instructions"):
        _infobench(BuildContext(tmp_path, None, None))


def test_followbench_benchmark_and_judge_config() -> None:
    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.benchmarks.followbench_tasks import JUDGE_CONFIG

    # official llm_eval.py: temperature 0.0, --max_tokens 1024, nothing else
    assert JUDGE_CONFIG.model_dump(exclude_none=True) == {
        "temperature": 0.0,
        "max_tokens": 1024,
    }
    followbench = BENCHMARKS["followbench"]
    # the judge answers with its thinking off (custom_eval.judge.NO_THINKING)
    assert followbench.judge == "official" and followbench.judge_no_thinking
    assert (followbench.headline, followbench.table) == ("score", "followbench")
    assert not followbench.has_format and followbench.metrics == ()


def test_followbench_evaluation_prompt_is_the_official_one() -> None:
    from custom_eval.benchmarks.followbench_tasks import evaluation_prompt, follow_up

    # gpt4_based_evaluation.situation_evaluation_prompt, level 1
    assert evaluation_prompt("situation", ["I0 {x}", "I1"], "A\nB") == (
        "Given an initial instruction, we add one situation constraint (information "
        "to describe a specific situation/background) and obtain the final "
        "instruction with 1 additional constraint.\n\n#Initial Instruction#\nI0 {x}"
        "\n\n#Initial Instruction + 1 constraint#\nI1\n\n#Answer of Initial "
        "Instruction + 1 constraint#\nA\nB\n\n#System#\n1) Please identify the 1 "
        "added constraint.\n2) Please descriminate if the #Answer of Initial "
        "Instruction + 1 constraint# satisfies the 1 added constraint.\n3) In the "
        "final line, only output a Python LIST with 1 element ('YES' or 'NO') "
        "indicating whether the answer satisfies the 1 added constraint."
    )
    # mixed_evaluation_prompt, level 3
    assert evaluation_prompt("mixed", ["I0", "I1", "I2", "I3"], "ANS") == (
        "Given an initial instruction, we add one constraint per time and obtain the "
        "final instruction with 3 additional constraints.\n\n#Initial Instruction#\n"
        "I0\n\n#Initial Instruction + 1 constraint#\nI1\n\n#Initial Instruction + 2 "
        "constraints#\nI2\n\n#Initial Instruction + 3 constraints#\nI3\n\n#Answer of "
        "Initial Instruction + 3 constraints#\nANS\n\n#System#\n1) Please identify "
        "all 3 added constraints.\n2) For the 3 added constraints, discriminate if "
        "the #Answer of Initial Instruction + 3 constraints# satisfies each "
        "constraint.\n3) In the final line, only output a Python LIST with 3 "
        "elements ('YES' or 'NO') indicating whether the answer satisfies each "
        "constraint."
    )
    assert evaluation_prompt("format", ["I0", "I1"], "A").startswith(
        "Given an initial instruction, we add one format constraint and obtain"
    )
    # the retry's follow-up turn is the prompt's own step 3
    for level in range(1, 6):
        path = [f"I{n}" for n in range(level + 1)]
        assert evaluation_prompt("style", path, "A").endswith("\n3) " + follow_up(level))


@pytest.mark.parametrize(
    "generation,level,expected",
    [
        ("['YES']", 1, (1, 1.0)),
        ("Analysis...\n['NO']", 1, (0, 0.0)),
        ("YES and NO", 1, (1, 1.0)),
        ("```\n['NO']\n```", 1, (0, 0.0)),
        ("No verdict here", 1, None),
        ("['YES', 'NO', 'YES']", 3, (0, 2 / 3)),
        ('["YES", "YES"]', 2, (1, 1.0)),
        ("```python\n['YES', 'PARTIAL', 'N/A', 'MAYBE', 'UNKNOWN']\n```", 5, (0, 0.2)),
        ("Final answer: ['YES', 'YES'] (both met)", 2, (1, 1.0)),
        ("['YES', 'NO']\nThat is all.", 2, None),
        ("['YES', 'NO']", 3, None),
        ("['YES', 'maybe']", 2, None),
        ("[YES, NO]", 2, None),
        # upstream's eval would run the slice; literal_eval runs no code
        ("['YES', 'YES', 'NO'][:2]", 2, None),
        ("", 2, None),
    ],
)
def test_followbench_parse_verdict(
    generation: str, level: int, expected: tuple[int, float] | None
) -> None:
    from custom_eval.benchmarks.followbench_tasks import parse_verdict

    verdict = parse_verdict(generation, level)
    if expected is None:
        assert verdict is None
    else:
        assert verdict is not None
        assert verdict[0] == expected[0]
        assert verdict[1] == pytest.approx(expected[1])


def test_followbench_rule_check_dispatch() -> None:
    from custom_eval.benchmarks.followbench_tasks import rule_check

    template = "{instruction}\n{{'Bot': '{answer}'}}"
    # example rows: the output must match the template without the instruction
    assert rule_check("example", "xsum", 1, template, 1, "{'Bot': 'Sports'}")
    assert not rule_check("example", "xsum", 1, template, 1, "Sports")
    assert not rule_check("example", "xsum", 1, template, 1, "{'Bot': 'A'}\nB")
    # other rows: by source, whatever the file category
    assert rule_check("content", "E2E", 3, "name[Aromi]", 2, "name[Aromi]")
    assert not rule_check("content", "E2E", 3, "name[Aromi]", 2, "name[Aromi] ")
    assert rule_check("content", "CONLL2003", 1, "['a', 'b']", 4, "b")
    assert rule_check("situation", "BBH_time", 1, "01/02/2003", 1, "So 01/02/2003")
    assert rule_check("mixed", "gigaword", 1, "", 1, "one two three four five six seven eight")
    # format rows 22 and 30
    assert rule_check("format", "koala", 22, "", 1, "a.\n\nb.\n\nc.")
    assert not rule_check("format", "koala", 22, "", 1, "a.\n\nb.")
    assert rule_check("format", "oasst", 30, "", 1, "**x**")


class _ScriptedFollowBenchJudge:
    """Stand-in for the FollowBench judge: replies in order, recording requests."""

    def __init__(self, replies: list[tuple[str, str]]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[list[tuple[str, str]], object]] = []

    async def generate(self, input: list[object], config: object) -> object:
        from inspect_ai.model import ModelOutput

        self.requests.append(([(m.role, m.text) for m in input], config))  # type: ignore[attr-defined]
        content, stop_reason = self.replies.pop(0)
        return ModelOutput.from_content("judge", content, stop_reason=stop_reason)  # type: ignore[arg-type]


async def test_followbench_judge_instruction_retries_with_follow_up() -> None:
    from custom_eval.benchmarks.followbench_tasks import (
        JUDGE_CONFIG,
        evaluation_prompt,
        follow_up,
        judge_instruction,
    )
    from custom_eval.judge import NO_THINKING
    from inspect_ai.model import GenerateConfig

    switch = NO_THINKING["Qwen3.6-27B"]
    config = JUDGE_CONFIG.merge(GenerateConfig(extra_body=switch))
    prompt = evaluation_prompt("style", ["I0", "I1", "I2"], "OUT")

    # a readable verdict: one user message, no system message, the official
    # parameters and the thinking-off switch only
    judge = _ScriptedFollowBenchJudge([("1) ...\n['YES', 'NO']", "stop")])
    verdict, calls = await judge_instruction(judge, "style", ["I0", "I1", "I2"], "OUT", switch)  # type: ignore[arg-type]
    assert verdict == (0, 0.5)
    assert calls == [
        {"judge_output": "1) ...\n['YES', 'NO']", "judge_stop_reason": "stop", "verdict": [0, 0.5]}
    ]
    assert judge.requests == [([("user", prompt)], config)]
    assert config.model_dump(exclude_none=True) == {
        "temperature": 0.0,
        "max_tokens": 1024,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }

    # unreadable: the reply stays and the prompt's step 3 follows, twice at most
    judge = _ScriptedFollowBenchJudge(
        [("analysis, no list", "max_tokens"), ("['YES']", "stop"), ("['YES', 'YES']", "stop")]
    )
    verdict, calls = await judge_instruction(judge, "style", ["I0", "I1", "I2"], "OUT", switch)  # type: ignore[arg-type]
    assert verdict == (1, 1.0)
    assert [c["verdict"] for c in calls] == [None, None, [1, 1.0]]
    assert [messages for messages, _ in judge.requests] == [
        [("user", prompt)],
        [("user", prompt), ("assistant", "analysis, no list"), ("user", follow_up(2))],
        [
            ("user", prompt),
            ("assistant", "analysis, no list"),
            ("user", follow_up(2)),
            ("assistant", "['YES']"),
            ("user", follow_up(2)),
        ],
    ]
    assert all(c == config for _, c in judge.requests)


async def test_followbench_judge_instruction_errors_without_a_verdict() -> None:
    from custom_eval.benchmarks.followbench_tasks import (
        JudgeVerdictError,
        judge_instruction,
    )

    # three unreadable replies: the sample errors
    judge = _ScriptedFollowBenchJudge([("maybe", "stop")] * 3)
    with pytest.raises(JudgeVerdictError, match="no readable verdict .* in 3 calls"):
        await judge_instruction(judge, "content", ["I0", "I1"], "OUT", {})  # type: ignore[arg-type]
    assert len(judge.requests) == 3

    # a context-length error is not retried, even if its text holds a verdict
    judge = _ScriptedFollowBenchJudge([("['YES'] context too long", "model_length")])
    with pytest.raises(JudgeVerdictError, match="context is too small"):
        await judge_instruction(judge, "content", ["I0", "I1"], "OUT", {})  # type: ignore[arg-type]
    assert len(judge.requests) == 1


def _followbench_sample(
    category: str,
    example_id: int,
    level: int,
    epoch: int,
    hard: float,
    soft: float,
    judge_calls: int = 0,
) -> object:
    from inspect_ai.log import EvalSample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import Score

    return EvalSample(
        id=f"{category}/{example_id}/{level}",
        epoch=epoch,
        input="q",
        target="",
        output=ModelOutput.from_content("m", "r"),
        scores={
            "s": Score(
                value={"hard": hard, "soft": soft},
                metadata={
                    "category": category,
                    "example_id": example_id,
                    "level": level,
                    "satisfied": [int(hard), soft],
                    **({"judge_calls": [{}] * judge_calls} if judge_calls else {}),
                },
            )
        },
    )


def test_followbench_metrics_average_categories_then_levels() -> None:
    from custom_eval.benchmarks.followbench_tasks import (
        CATEGORIES,
        followbench_metrics,
    )

    # two groups per category; satisfied: content group 1 at levels 1-3 (and
    # half of level 4's constraints), example group 2 at level 1; content
    # group 2 level 5's verdict needed a follow-up turn
    def values(category: str, group: int, level: int) -> tuple[float, float]:
        if category == "content" and group == 1 and level <= 3:
            return 1.0, 1.0
        if category == "content" and group == 1 and level == 4:
            return 0.0, 0.5
        if category == "example" and group == 2 and level == 1:
            return 1.0, 1.0
        return 0.0, 0.0

    def problems(repeats: int) -> list[list[object]]:
        return [
            [
                _followbench_sample(
                    c,
                    g,
                    level,
                    r,
                    *(values(c, g, level) if r == 1 else (0.0, 0.0)),
                    judge_calls=2 if (c, g, level) == ("content", 2, 5) else 1,
                )
                for r in range(1, repeats + 1)
            ]
            for c in CATEGORIES
            for g in (1, 2)
            for level in range(1, 6)
        ]

    metrics, extra = followbench_metrics(_CTX, problems(1), 1)  # type: ignore[arg-type]
    # HSR: strata (category, level) at 1/2: content L1-L3, example L1 -> 2/30
    assert metrics["hsr"]["mean"] == pytest.approx(1 / 15)
    assert metrics["ssr"]["mean"] == pytest.approx(2.25 / 30)
    assert metrics["score"]["mean"] == pytest.approx((1 / 15 + 0.075) / 2)
    # four strata of variance 1/2 over 2 problems, each weighted 1/30
    assert metrics["hsr"]["stderr"] == pytest.approx(1 / 30)
    assert metrics["hsr_l1"]["mean"] == pytest.approx((0.5 + 0.5) / 6)
    assert metrics["ssr_l4"]["mean"] == pytest.approx(0.25 / 6)
    assert metrics["hsr_content"]["mean"] == pytest.approx(0.3)
    assert metrics["ssr_content"]["mean"] == pytest.approx(0.35)
    assert metrics["hsr_style"]["mean"] == 0.0
    # CSL: content groups 3 and 0, example groups 0 and 1, others 0
    assert metrics["csl"]["mean"] == pytest.approx((1.5 + 0.5) / 6)
    assert "per_repeat" not in metrics["hsr"]
    assert extra == {"n_retried": 1}

    # repeat 2 satisfies nothing: each repeat's value, pooled as their mean
    metrics, extra = followbench_metrics(_CTX, problems(2), 2)  # type: ignore[arg-type]
    assert metrics["hsr"]["per_repeat"] == [pytest.approx(1 / 15), 0.0]
    assert metrics["hsr"]["mean"] == pytest.approx(1 / 30)
    assert metrics["csl"]["per_repeat"] == [pytest.approx(1 / 3), 0.0]
    assert metrics["csl"]["mean"] == pytest.approx(1 / 6)
    assert extra == {"n_retried": 2}


def _followbench_files(root: Path, swap: bool = False) -> None:
    from custom_eval.benchmarks.followbench_tasks import CATEGORIES, GROUPS

    folder = root / "YuxinJiang" / "FollowBench" / "data_en"
    folder.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        rows = []
        for group in range(1, GROUPS[category] + 1):
            source = {"content": "E2E", "situation": "vicuna"}.get(category, "oasst")
            if category == "content" and group % 2 == 0:
                source = "quora"
            for level in range(1 if category == "example" else 0, 6):
                rows.append(
                    {
                        "example_id": group,
                        "category": category,
                        "source": source,
                        "level": level,
                        "instruction": f"{category} {group} L{level} {{x}}",
                        "target": f"target {category} {group} {level}",
                    }
                )
        if swap and category == "style":
            rows[1], rows[2] = rows[2], rows[1]
        (folder / f"{category}_constraints.json").write_text(
            json.dumps(rows), encoding="utf-8"
        )


def test_followbench_build_samples(tmp_path: Path) -> None:
    from custom_eval.benchmarks.followbench_tasks import _followbench

    _followbench_files(tmp_path)
    samples = list(_followbench(BuildContext(tmp_path, None, None)).dataset)
    assert len(samples) == 820
    by_id = {s.id: s for s in samples}
    assert samples[0].id == "content/1/1" and samples[-1].id == "mixed/17/5"
    # the user message is the instruction, verbatim
    assert by_id["style/3/2"].input == "style 3 L2 {x}"
    # judged rows carry the evolution path from level 0
    assert by_id["content/2/3"].metadata == {
        "category": "content",
        "example_id": 2,
        "level": 3,
        "source": "quora",
        "rule_based": False,
        "evolve_instructions": [f"content 2 L{n} {{x}}" for n in range(4)],
    }
    # rule-based: a rule source, every example row, format rows 22 and 30
    assert by_id["content/1/2"].metadata["rule_based"]
    assert by_id["content/1/2"].metadata["target"] == "target content 1 2"
    assert by_id["example/40/5"].metadata["rule_based"]
    assert by_id["format/22/1"].metadata["rule_based"]
    assert by_id["format/30/5"].metadata["rule_based"]
    assert not by_id["format/21/1"].metadata["rule_based"]
    assert sum(s.metadata["rule_based"] for s in samples) == 13 * 5 + 200 + 10
    _followbench_files(tmp_path, swap=True)
    with pytest.raises(ValueError, match="expected 30 groups of levels 0..5"):
        _followbench(BuildContext(tmp_path, None, None))


def test_print_table_followbench_rows() -> None:
    from rich.console import Console

    from custom_eval.benchmarks import BENCHMARKS
    from custom_eval.results import print_table

    def entry(mean: float, stderr: float | None = None) -> dict[str, float | None]:
        return {"mean": mean, "stderr": stderr}

    metrics = {
        "score": entry(0.753, 0.011),
        "hsr": entry(0.734, 0.012),
        "ssr": entry(0.772, 0.01),
        "csl": entry(3.3, 0.1),
        **{f"hsr_l{n}": entry(0.8 - n / 100) for n in range(1, 6)},
        **{f"ssr_l{n}": entry(0.9 - n / 100) for n in range(1, 6)},
    }
    result = {
        "benchmark": "followbench",
        "status": "success",
        "repeats": 2,
        "n_problems": 820,
        "format_rate": None,
        "truncation_rate": 0.005,
        "metrics": metrics,
    }
    console = Console(record=True, width=200)
    print_table([result], BENCHMARKS, console)
    text = console.export_text()
    assert "FollowBench (%, mean ± stderr; CSL in levels)" in text
    assert "Results (%" not in text and "Win rates" not in text
    lines = text.splitlines()
    header = next(line for line in lines if "Benchmark" in line)
    assert [cell.strip() for cell in header.split("┃") if cell.strip()] == [
        "Benchmark",
        "Score",
        "Metric",
        "Avg",
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
        "CSL",
        "Truncated",
        "Problems",
        "Repeats",
    ]
    rows = [
        [cell.strip() for cell in line.split("│")[1:-1]]
        for line in lines
        if " HSR " in line or " SSR " in line
    ]
    assert rows == [
        [
            "followbench",
            "75.30 ± 1.10",
            "HSR",
            "73.40 ± 1.20",
            "79.00",
            "78.00",
            "77.00",
            "76.00",
            "75.00",
            "3.30 ± 0.10",
            "0.5",
            "820",
            "2",
        ],
        ["", "", "SSR", "77.20 ± 1.00", "89.00", "88.00", "87.00", "86.00", "85.00"]
        + [""] * 4,
    ]
    failed = {"benchmark": "followbench", "status": "error"}
    console = Console(record=True, width=200)
    print_table([failed], BENCHMARKS, console)
    line = next(line for line in console.export_text().splitlines() if " followbench " in line)
    assert [cell.strip() for cell in line.split("│") if cell.strip()] == [
        "followbench",
        "error",
        *["-"] * 11,
    ]
