import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

FLOAT_PRECISION = 1e-5
"""Absolute tolerance between two numeric tokens (`kDoublePrecision` in the
official `ValuesMatch`)."""

INTERPRETER_MEMORY_BYTES = 32 << 20
"""Address space granted over the problem's memory limit, as the official
harness grants it "for the interpreter / binary itself"."""

FILE_SIZE_LIMIT_BYTES = 64 << 20
"""Largest file a test run may write, stdout and stderr included (the official
`set_rlimit_fsize`)."""

WALL_TIME_FACTOR = 30
"""Wall-clock limit of a test run, in multiples of the problem's time limit
(the official `set_walltime_limit`)."""

MAX_DETAIL_CHARS = 2000
"""Truncation for stderr kept in the result."""

_SPLIT = re.compile(rb"[ \n\t\r\v]+")
_NUMBER = re.compile(
    rb"-?(?:(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|inf|infinity|nan(?:\([0-9a-z_]*\))?)"
)


def _tokens(text: bytes) -> list[bytes]:
    """`SplitAndLowercase`: split on spaces, newlines, tabs, CR and VT; drop empty parts; ASCII-lowercase."""
    return [part.lower() for part in _SPLIT.split(text) if part]


def _number(token: bytes) -> float | None:
    """`absl::SimpleAtod` on a lowercased token: its value, or None if not a number.

    An optional leading `+` (not followed by `-`), then what `absl::from_chars`
    (general format) reads in full: a decimal number with an optional exponent,
    `inf`, `infinity` or `nan` with an optional `(chars)`.
    """
    if token.startswith(b"+"):
        token = token[1:]
        if token.startswith(b"-"):
            return None
    if not _NUMBER.fullmatch(token):
        return None
    if b"nan" in token:
        return math.nan
    return float(token)


def _values_match(a: bytes, b: bytes) -> bool:
    """`ValuesMatch`: equal strings, or two numbers within `FLOAT_PRECISION`."""
    x, y = _number(a), _number(b)
    if x is None or y is None:
        return a == b
    return abs(x - y) < FLOAT_PRECISION


def outputs_match(output: bytes, expected: bytes) -> bool:
    """The official CodeContests output check (`OutputsMatch`, `execution/tester_sandboxer.cc`).

    Whitespace-separated tokens, compared case-insensitively (ASCII); two
    numeric tokens match within an absolute `FLOAT_PRECISION` (integers
    included, as doubles).

    Args:
        output: The program's stdout.
        expected: The test's expected output.

    Returns:
        Whether they match.
    """
    out, exp = _tokens(output), _tokens(expected)
    if out == exp:
        return True
    if len(out) != len(exp):
        return False
    return all(_values_match(a, b) for a, b in zip(out, exp))


def cpu_limit_seconds(time_limit_s: float) -> int:
    """The CPU limit the official harness sets: whole seconds of the time limit, at least 1."""
    return max(1, int(time_limit_s))


def _limits(cpu_s: int, memory_bytes: int) -> None:
    """Resource limits of a test run, set in the child before the interpreter starts."""
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    address_space = memory_bytes + INTERPRETER_MEMORY_BYTES
    resource.setrlimit(resource.RLIMIT_AS, (address_space, address_space))
    resource.setrlimit(
        resource.RLIMIT_FSIZE, (FILE_SIZE_LIMIT_BYTES, FILE_SIZE_LIMIT_BYTES)
    )
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_test(
    code_path: str,
    test_input: str,
    time_limit_s: float,
    memory_bytes: int,
    workdir: Path,
) -> dict[str, Any]:
    """Run the solution once on `test_input` in a fresh interpreter.

    Args:
        code_path: The solution's file.
        test_input: The test's standard input.
        time_limit_s: The problem's time limit.
        memory_bytes: The problem's memory limit.
        workdir: Directory for the run's stdin, stdout and stderr files.

    Returns:
        `status` (`ok`; `timeout` past the wall-clock limit; `killed` by a
        signal: the CPU or file-size limit, or a crash; `error` for a non-zero
        exit, a memory-limit `MemoryError` included), `returncode` (None after
        a timeout), `stdout` (bytes), `stderr`, `seconds` (wall clock).
    """
    stdin_path = workdir / "stdin.txt"
    stdin_path.write_text(test_input, encoding="utf-8")
    cpu_s = cpu_limit_seconds(time_limit_s)
    wall_s = WALL_TIME_FACTOR * time_limit_s
    with (
        open(stdin_path, "rb") as stdin,
        tempfile.TemporaryFile(dir=workdir) as stdout,
        tempfile.TemporaryFile(dir=workdir) as stderr,
    ):
        start = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, "-m", "custom_eval._ccchild", code_path],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            cwd=workdir,
            start_new_session=True,
            preexec_fn=lambda: _limits(cpu_s, memory_bytes),
        )
        try:
            returncode: int | None = proc.wait(timeout=wall_s)
        except subprocess.TimeoutExpired:
            returncode = None
        try:
            # also ends any process the solution left running
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if returncode is None:
            proc.wait()
        seconds = time.monotonic() - start
        stdout.seek(0)
        out = stdout.read()
        stderr.seek(0)
        err = stderr.read()[-MAX_DETAIL_CHARS:].decode("utf-8", "replace")
    if returncode is None:
        status = "timeout"
    elif returncode < 0:
        status = "killed"
    elif returncode != 0:
        status = "error"
    else:
        status = "ok"
    return {
        "status": status,
        "returncode": returncode,
        "stdout": out,
        "stderr": err,
        "seconds": seconds,
    }


def check(problem: dict[str, Any], code_path: str, workdir: Path) -> dict[str, Any]:
    """Grade a solution on a problem's tests, in order, stopping at the first failure.

    The solution is first compiled (`py_compile`, as the official harness
    does); a syntax error fails every test. A test passes when the run exits
    with status 0 within the limits and its output matches (`outputs_match`).

    Args:
        problem: `tests` (list of `[input, output]`), `time_limit_s`,
            `memory_limit_bytes`.
        code_path: The solution's file.
        workdir: Working directory for the runs.

    Returns:
        `passed`, `n_tests`, `tests_passed` (before the first failure), and for
        a failure its `failed_test` index, `status` (`compile_error`,
        `timeout`, `killed`, `error`, `wrong_answer`) and `stderr`.
    """
    tests = problem["tests"]
    result: dict[str, Any] = {"passed": False, "n_tests": len(tests), "tests_passed": 0}
    with open(code_path, encoding="utf-8", errors="surrogateescape") as f:
        source = f.read()
    try:
        compile(source, code_path, "exec")
    except (SyntaxError, ValueError) as ex:
        result.update(status="compile_error", stderr=f"{type(ex).__name__}: {ex}")
        return result
    for i, (test_input, expected) in enumerate(tests):
        run = run_test(
            code_path,
            test_input,
            problem["time_limit_s"],
            problem["memory_limit_bytes"],
            workdir,
        )
        status = run["status"]
        if status == "ok" and not outputs_match(
            run["stdout"], expected.encode("utf-8")
        ):
            status = "wrong_answer"
        if status != "ok":
            result.update(
                failed_test=i,
                status=status,
                returncode=run["returncode"],
                seconds=run["seconds"],
                stderr=run["stderr"],
            )
            return result
        result["tests_passed"] = i + 1
    result.update(passed=True, status="passed")
    return result


def main() -> None:
    """`python -m custom_eval._ccexec <problem.json> <code.py> <result.json>`.

    Grades the solution (`check`) and writes the result as JSON.
    """
    problem_path, code_path, result_path = sys.argv[1:4]
    with open(problem_path, encoding="utf-8") as f:
        problem = json.load(f)
    result = check(problem, os.path.abspath(code_path), Path.cwd())
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
