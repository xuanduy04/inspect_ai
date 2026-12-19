import argparse
import hashlib
import os
import sys
import zipfile
from pathlib import Path

DEFAULT_DATA_DIR = "../../data/inspect_ai_benchmarks"
"""`data_dir` of `examples/custom_eval/config.yaml`."""

DATASET_DIR = "ZaloAI-Jaist/vmlu_mqa_v1.5"
"""Folder under the data directory that the suite's `vmlu`, `vmlu_dev` and
`vmlu_valid` benchmarks read (the suite's `<data_dir>/<org>/<name>` layout)."""

OFFICIAL_FILES = {
    "dev.jsonl": (
        "e4eb5a51a75639bdcc080c96556b09fcfb875033aec867844c15d308ed3c1f0b",
        303,
    ),
    "valid.jsonl": (
        "02082d081e8e57b5a1c4c91b11e3caefea2f0f92937d649f5cc61b065bae5e8c",
        744,
    ),
    "test.jsonl": (
        "f625e503b6e6713759d8f9ae259724a0b0ce2261fb1e0e0428724d52e184aa3e",
        9833,
    ),
}
"""The files of the official Vi-MQA v1.5 archive (`vmlu_mqa_v1.5.zip` from
vmlu.ai): name -> (sha256, number of questions). The archive holds exactly
these three files, at its top level."""


def read_archive(archive: Path) -> dict[str, bytes]:
    """Read the three files of the official archive and check they are the official ones.

    Args:
        archive: The archive downloaded from vmlu.ai.

    Returns:
        Each file's name and content.

    Raises:
        ValueError: If the archive is missing or not a zip file, does not hold
            exactly the official files, or a file's content differs from the
            official one (another version, or a damaged download).
    """
    if not archive.is_file():
        raise ValueError(f"{archive}: no such file")
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"{archive} is not a zip archive")
    with zipfile.ZipFile(archive) as zf:
        names = sorted(info.filename for info in zf.infolist() if not info.is_dir())
        if names != sorted(OFFICIAL_FILES):
            raise ValueError(
                f"{archive} holds {names}, but the official Vi-MQA v1.5 archive holds "
                f"exactly {sorted(OFFICIAL_FILES)}"
            )
        contents = {name: zf.read(name) for name in OFFICIAL_FILES}
    for name, content in contents.items():
        sha256, _ = OFFICIAL_FILES[name]
        if hashlib.sha256(content).hexdigest() != sha256:
            raise ValueError(
                f"{name} in {archive} differs from the official Vi-MQA v1.5 file "
                f"(sha256 {hashlib.sha256(content).hexdigest()}, expected {sha256}): "
                "download the archive from vmlu.ai again"
            )
    return contents


def write_files(contents: dict[str, bytes], destination: Path) -> None:
    """Write the files into `destination`, each replaced atomically.

    Each file is written to a temporary name in `destination` first, then
    renamed, so an interrupted run never leaves a partial file under the final
    name. Other files in `destination` are left alone.

    Args:
        contents: Each file's name and content.
        destination: The dataset folder (created if missing).
    """
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        partial = destination / f".{name}.partial"
        with open(partial, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(partial, destination / name)


def main() -> None:
    """Entry point: unpack the official VMLU archive into the suite's data directory."""
    parser = argparse.ArgumentParser(
        description=(
            "Unpack the official VMLU Vi-MQA v1.5 archive (vmlu_mqa_v1.5.zip, "
            "downloaded from vmlu.ai with your account) into the data directory "
            "of custom-eval, where the vmlu, vmlu_dev and vmlu_valid benchmarks "
            "read it. The files are checked against the official ones (sha256) "
            "and copied unchanged."
        )
    )
    parser.add_argument(
        "archive", type=Path, help="the archive downloaded from vmlu.ai"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(DEFAULT_DATA_DIR),
        help=(
            "the data_dir of your run config; a relative path is read from the "
            "current directory, as custom-eval reads data_dir (default: "
            f"{DEFAULT_DATA_DIR}, the example config's)"
        ),
    )
    args = parser.parse_args()
    try:
        contents = read_archive(args.archive)
    except (OSError, ValueError, zipfile.BadZipFile) as ex:
        sys.exit(f"error: {ex}")
    destination = args.data_dir / DATASET_DIR
    write_files(contents, destination)
    for name, (_, questions) in OFFICIAL_FILES.items():
        print(f"{destination / name}: {questions} questions")
    print(f"VMLU is ready under data_dir: {args.data_dir}")


if __name__ == "__main__":
    main()
