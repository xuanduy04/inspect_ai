# Runner entry point for Codeforces grading, run as a fresh process:
#
#     python -m custom_eval._vendor.codeforces.check <problem.json> <code.py> <result.json>
#
# Ports Open-R1's `score_submission` (src/open_r1/utils/competitive_programming/
# cf_scoring.py, Apache-2.0) with scoring_mode="pass_fail" and test_batch_size=1:
# the tests run one at a time, in order (official tests, then generated tests),
# stopping at the first failure; the code passes only if every test passes. Each
# test is `score_single_test_case`: the files piston receives (main.py,
# checker.py if any, input.txt, correct_output.txt, grader_config) in a fresh
# folder, then the vendored piston `run` script (PISTON_LANGUAGE=python3, the
# solution and checker run by this interpreter, no reliability_guard) under
# piston's hard limit of time_limit + 10 s; a test passes when the script exits
# 0 and its stdout, stripped, is "1". Empty code fails without running
# (`no_submission_reward`). Results go to a file, not stdout.

import json
import os
import signal
import subprocess
import sys
import tempfile

import pyarrow.parquet as pq

RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run")
HARD_LIMIT_MARGIN_S = 10
MAX_DETAIL_CHARS = 2000


def run_test(problem, code, test, folder):
    """Run one test in `folder`; return (passed, detail)."""
    files = {
        "main.py": code,
        "input.txt": test["input"],
        "correct_output.txt": test["output"],
        "grader_config": "\n".join(
            f"{key}={value}"
            for key, value in {
                "TIME_LIMIT": problem["time_limit"],
                "MEMORY_LIMIT": problem["memory_limit"],
                "INPUT_MODE": problem["input_mode"],
            }.items()
        ),
    }
    if problem["checker"]:
        files["checker.py"] = problem["checker"]
    for name, content in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(content)
    env = {
        **os.environ,
        "PISTON_LANGUAGE": "python3",
        "CF_PYTHON": sys.executable,
    }
    stderr_path = os.path.join(folder, "run.stderr")
    with open(stderr_path, "w+b") as stderr:
        proc = subprocess.Popen(
            ["bash", RUN, "main.py"],
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            stdout, _ = proc.communicate(
                timeout=problem["time_limit"] + HARD_LIMIT_MARGIN_S
            )
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return False, "hard time limit exceeded"
        stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, stderr.tell() - MAX_DETAIL_CHARS))
        detail = stderr.read().decode("utf-8", "replace")
    passed = proc.returncode == 0 and stdout.decode("utf-8", "replace").strip() == "1"
    return passed, detail


def main():
    problem_path, code_path, result_path = sys.argv[1:4]
    with open(problem_path, encoding="utf-8") as f:
        problem = json.load(f)
    with open(code_path, encoding="utf-8") as f:
        code = f.read()
    tests = pq.ParquetFile(problem["tests_path"])
    n_tests = tests.metadata.num_rows
    passed_tests = 0
    failure = None
    if not code:
        failure = {"test": None, "detail": "no code"}
    else:
        # one test per row group, read one at a time
        for i in range(tests.metadata.num_row_groups):
            for test in tests.read_row_group(i, columns=["input", "output"]).to_pylist():
                with tempfile.TemporaryDirectory(dir=".") as folder:
                    ok, detail = run_test(problem, code, test, folder)
                if not ok:
                    failure = {"test": passed_tests, "detail": detail}
                    break
                passed_tests += 1
            if failure is not None:
                break
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "passed": failure is None and passed_tests == n_tests,
                "tests_passed": passed_tests,
                "n_tests": n_tests,
                "failure": failure,
            },
            f,
        )


if __name__ == "__main__":
    main()
