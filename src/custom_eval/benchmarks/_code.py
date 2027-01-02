import json
import secrets
import sys
from pathlib import Path

from custom_eval._ccexec import WALL_TIME_FACTOR
from custom_eval._score_pool import score_slots
from inspect_ai.util import sandbox

PROGRAM_TIMEOUT_S = 10
"""Wall-clock limit for one HumanEval / MBPP test program."""

PLUS_PROGRAM_TIMEOUT_S = 60
"""Wall-clock limit for one HumanEval+ / MBPP+ test program (all EvalPlus inputs
in one run; the slowest reference solution takes about 13 s)."""

LCB_TEST_TIMEOUT_S = 6
"""LiveCodeBench per-test timeout (the official default)."""

LCB_TIMEOUT_MARGIN_S = 60
"""Slack over the LiveCodeBench runner's own global timeout before the process is killed."""

CF_HARD_LIMIT_MARGIN_S = 10
"""Piston's hard limit over a Codeforces problem's time limit (Open-R1's `run_timeout`)."""

CF_CHECKER_TIMEOUT_S = 10
"""The Codeforces `run` script's limit for one checker run."""

CODE_CONTESTS_TEST_MARGIN_S = 5
"""Slack per test over a CodeContests test run's wall-clock limit, for the
runner's kill timeout."""

BIGCODEBENCH_TIMEOUT_S = 242
"""Longest a BigCodeBench check can take before its own kill: the official
runner's 241 s for the test suite plus its 1 s join slack."""

BIGCODEBENCH_TIMEOUT_MARGIN_S = 60
"""Slack over `BIGCODEBENCH_TIMEOUT_S` before the runner process is killed
(interpreter and library start-up, the runner's own clean-up)."""

BIGCODEBENCH_CHECK = Path(__file__).parents[1] / "_vendor" / "bigcodebench" / "check.py"
"""The vendored BigCodeBench runner, run by the BigCodeBench environment's Python."""

MAX_DETAIL_CHARS = 2000
"""Truncation for stderr / error text kept in score metadata."""


def _fence_lines(lines: list[str]) -> list[int]:
    """Indices of the fence lines: lines containing three backticks."""
    return [i for i, line in enumerate(lines) if "```" in line]


def has_code_block(text: str) -> bool:
    """Whether `text` has a fenced code block: at least two fence lines.

    The same fences `extract_code` uses, so True exactly when it takes the code
    from a fenced block.

    Args:
        text: Final model output (reasoning excluded).

    Returns:
        Whether there is a fenced code block.
    """
    return len(_fence_lines(text.split("\n"))) >= 2


def extract_code(text: str) -> str:
    """Code in `text`: the last fenced block if there is one, else the text itself.

    Fences are found as in LiveCodeBench's `extract_code`: lines containing
    three backticks; the code is what lies between the last two such lines.

    Args:
        text: Text holding the code.

    Returns:
        The code.
    """
    lines = text.split("\n")
    fences = _fence_lines(lines)
    if len(fences) >= 2:
        return "\n".join(lines[fences[-2] + 1 : fences[-1]])
    return text


async def run_program(program: str, timeout: int) -> tuple[bool, dict[str, object]]:
    """Run a Python test program in the sample's local sandbox, holding a scoring slot.

    Args:
        program: Solution followed by its tests.
        timeout: Wall-clock limit in seconds.

    Returns:
        (passed, details for score metadata).
    """
    token = secrets.token_hex(16)
    await sandbox().write_file("program.py", program)
    try:
        async with score_slots():
            result = await sandbox().exec(
                [sys.executable, "-m", "custom_eval._pyexec", "program.py", token],
                timeout=timeout,
                timeout_retry=False,
            )
    except TimeoutError:
        return False, {"status": "timeout"}
    passed = result.returncode == 0 and token in result.stdout.split()
    return passed, {
        "status": "passed" if passed else "failed",
        "returncode": result.returncode,
        "stderr": result.stderr[-MAX_DETAIL_CHARS:],
    }


async def run_lcb(
    problem_path: str, n_tests: int, code: str
) -> tuple[bool, dict[str, object]]:
    """Grade code with the vendored LiveCodeBench runner in the local sandbox, holding a scoring slot.

    Args:
        problem_path: JSON file with the problem's encoded tests and `fn_name`.
        n_tests: Number of tests (sets the kill timeout).
        code: Extracted code.

    Returns:
        (passed, details for score metadata).
    """
    await sandbox().write_file("solution.py", code)
    runner_timeout = (LCB_TEST_TIMEOUT_S + 1) * n_tests + 5
    try:
        async with score_slots():
            result = await sandbox().exec(
                [
                    sys.executable,
                    "-m",
                    "custom_eval._vendor.lcb.check",
                    problem_path,
                    "solution.py",
                    "result.json",
                    str(LCB_TEST_TIMEOUT_S),
                ],
                timeout=runner_timeout + LCB_TIMEOUT_MARGIN_S,
                timeout_retry=False,
            )
    except TimeoutError:
        return False, {"status": "runner_timeout"}
    try:
        output = json.loads(await sandbox().read_file("result.json"))
    except FileNotFoundError:
        raise RuntimeError(
            f"LiveCodeBench runner wrote no result (exit {result.returncode}): "
            f"{result.stderr[-MAX_DETAIL_CHARS:]}"
        ) from None
    results = output["results"]
    # lcb_runner/evaluation/pass_k_utils.py: a generation passes when every result is > 0
    passed = len(results) > 0 and all(
        isinstance(r, bool | int | float) and r > 0 for r in results
    )
    metadata = output["metadata"]
    return passed, {
        "status": "passed" if passed else "failed",
        "tests_passed": sum(1 for r in results if r is True),
        "n_tests": output["n_tests"],
        "error_code": metadata["error_code"] if "error_code" in metadata else None,
        "error_message": str(metadata["error_message"])[:MAX_DETAIL_CHARS]
        if "error_message" in metadata
        else None,
    }


async def run_codeforces(
    problem_path: str, n_tests: int, time_limit: float, code: str
) -> tuple[bool, dict[str, object]]:
    """Grade code with the Codeforces runner in the local sandbox, holding a scoring slot.

    Args:
        problem_path: JSON file with the problem's limits, checker and tests
            file.
        n_tests: Number of tests (sets the kill timeout).
        time_limit: The problem's time limit per test, in seconds.
        code: Extracted code.

    Returns:
        (passed, details for score metadata).
    """
    await sandbox().write_file("solution.py", code)
    runner_timeout = (
        n_tests * (time_limit + CF_HARD_LIMIT_MARGIN_S + CF_CHECKER_TIMEOUT_S) + 5
    )
    try:
        async with score_slots():
            result = await sandbox().exec(
                [
                    sys.executable,
                    "-m",
                    "custom_eval._vendor.codeforces.check",
                    problem_path,
                    "solution.py",
                    "result.json",
                ],
                timeout=round(runner_timeout + LCB_TIMEOUT_MARGIN_S),
                timeout_retry=False,
            )
    except TimeoutError:
        return False, {"status": "runner_timeout"}
    try:
        output = json.loads(await sandbox().read_file("result.json"))
    except FileNotFoundError:
        raise RuntimeError(
            f"Codeforces runner wrote no result (exit {result.returncode}): "
            f"{result.stderr[-MAX_DETAIL_CHARS:]}"
        ) from None
    failure = output["failure"]
    return output["passed"], {
        "status": "passed" if output["passed"] else "failed",
        "tests_passed": output["tests_passed"],
        "n_tests": output["n_tests"],
        "failed_test": failure["test"] if failure is not None else None,
        "error_message": failure["detail"][-MAX_DETAIL_CHARS:]
        if failure is not None
        else None,
    }


async def run_code_contests(
    problem_path: str, n_tests: int, time_limit_s: float, code: str
) -> tuple[bool, dict[str, object]]:
    """Grade code on a CodeContests problem's tests in the local sandbox, holding a scoring slot.

    Runs `custom_eval._ccexec` (one fresh interpreter per test, the problem's
    limits, the official output check, stopping at the first failing test).

    Args:
        problem_path: JSON file with the problem's tests and limits.
        n_tests: Number of tests (sets the kill timeout).
        time_limit_s: The problem's time limit (sets the kill timeout).
        code: Extracted code.

    Returns:
        (passed, details for score metadata).
    """
    await sandbox().write_file("solution.py", code)
    kill_timeout = n_tests * (
        WALL_TIME_FACTOR * time_limit_s + CODE_CONTESTS_TEST_MARGIN_S
    )
    try:
        async with score_slots():
            result = await sandbox().exec(
                [
                    sys.executable,
                    "-m",
                    "custom_eval._ccexec",
                    problem_path,
                    "solution.py",
                    "result.json",
                ],
                timeout=int(kill_timeout) + 1,
                timeout_retry=False,
            )
    except TimeoutError:
        return False, {"status": "runner_timeout"}
    try:
        output = json.loads(await sandbox().read_file("result.json"))
    except FileNotFoundError:
        raise RuntimeError(
            f"CodeContests runner wrote no result (exit {result.returncode}): "
            f"{result.stderr[-MAX_DETAIL_CHARS:]}"
        ) from None
    details: dict[str, object] = {
        "status": output["status"],
        "tests_passed": output["tests_passed"],
        "n_tests": output["n_tests"],
    }
    if "failed_test" in output:
        details["failed_test"] = output["failed_test"]
    if "stderr" in output:
        details["stderr"] = output["stderr"][-MAX_DETAIL_CHARS:]
    return bool(output["passed"]), details


async def run_bigcodebench(
    python: str, test_path: str, entry_point: str, solution: str
) -> tuple[bool, dict[str, object]]:
    """Grade a BigCodeBench solution with the vendored official runner, holding a scoring slot.

    The runner runs in the local sandbox with the BigCodeBench environment's
    Python (`-I`, so the suite's environment variables and paths do not leak
    in).

    Args:
        python: The BigCodeBench environment's Python (`bigcodebench_python`).
        test_path: File holding the task's `test` (its `TestCases` class).
        entry_point: The task's function name.
        solution: The program to test (calibrated: the code prompt, `pass`,
            then the extracted code).

    Returns:
        (passed, details for score metadata).
    """
    await sandbox().write_file("solution.py", solution)
    try:
        async with score_slots():
            result = await sandbox().exec(
                [
                    python,
                    "-I",
                    str(BIGCODEBENCH_CHECK),
                    test_path,
                    entry_point,
                    "solution.py",
                    "result.json",
                ],
                timeout=BIGCODEBENCH_TIMEOUT_S + BIGCODEBENCH_TIMEOUT_MARGIN_S,
                timeout_retry=False,
            )
    except TimeoutError:
        return False, {"status": "runner_timeout"}
    try:
        output = json.loads(await sandbox().read_file("result.json"))
    except FileNotFoundError:
        # the runner writes its output to runner.log, not to the pipes
        try:
            log = await sandbox().read_file("runner.log")
        except FileNotFoundError:
            log = result.stderr
        raise RuntimeError(
            f"BigCodeBench runner wrote no result (exit {result.returncode}): "
            f"{log[-MAX_DETAIL_CHARS:]}"
        ) from None
    # the runner kills its own process group once result.json is written, so
    # its exit code is not read. bigcodebench/evaluate.py: a solution passes
    # when its status is "pass"
    passed = output["status"] == "pass"
    return passed, {
        "status": output["status"],
        "details": {
            name: str(trace)[-MAX_DETAIL_CHARS:]
            for name, trace in output["details"].items()
        },
    }
