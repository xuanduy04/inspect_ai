import os
import runpy
import subprocess
import sys


def _guard() -> None:
    """Disable destructive functions before the solution runs.

    LiveCodeBench's `reliability_guard`
    (`custom_eval._vendor.lcb.testing_util`), without its memory limits (set by
    the parent as the official harness sets them) and keeping `quit`, `help`
    and `resource`, which a solution may use.
    It is repeated here because importing `testing_util` imports numpy, which
    costs a test about 0.4 s of CPU time.
    """
    import faulthandler
    import shutil

    faulthandler.disable()
    os.environ["OMP_NUM_THREADS"] = "1"
    for name in (
        "kill",
        "system",
        "putenv",
        "remove",
        "removedirs",
        "rmdir",
        "fchdir",
        "setuid",
        "fork",
        "forkpty",
        "killpg",
        "rename",
        "renames",
        "truncate",
        "replace",
        "unlink",
        "fchmod",
        "fchown",
        "chmod",
        "chown",
        "chroot",
        "lchflags",
        "lchmod",
        "lchown",
        "getcwd",
        "chdir",
    ):
        setattr(os, name, None)
    shutil.rmtree = None  # type: ignore[assignment]
    shutil.move = None  # type: ignore[assignment]
    shutil.chown = None  # type: ignore[assignment]
    subprocess.Popen = None  # type: ignore[assignment,misc]
    for module in ("ipdb", "joblib", "psutil", "tkinter"):
        sys.modules[module] = None  # type: ignore[assignment]


def main() -> None:
    """`python -m custom_eval._ccchild <code.py>`: run a solution on one test.

    Started by `custom_eval._ccexec.run_test` with the test's input as stdin
    and the problem's limits already set. Runs the solution as `__main__`
    (as `python code.py` would), after `_guard`; kept apart from
    `custom_eval._ccexec` so a test run imports little.
    """
    code_path = os.path.abspath(sys.argv[1])  # before `_guard` disables getcwd
    _guard()
    sys.argv = [code_path]
    runpy.run_path(code_path, run_name="__main__")


if __name__ == "__main__":
    main()
