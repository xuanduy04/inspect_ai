import math
from pathlib import Path
from typing import Any

import yaml
from typing_extensions import NotRequired, TypedDict


class JudgeConfig(TypedDict):
    """LLM judge served by vLLM, for the benchmarks that need one.

    Each judged benchmark hard-codes its judge prompt and how it reads the
    verdict (e.g. `hh_helpful_winrate` uses DPO's prompt); the config only says
    where the judge is served and how to sample it.

    Attributes:
        url: Base URL of the vLLM server serving the judge (with or without the
            trailing `/v1`).
        model: Served model id to use. If absent, the server must serve exactly
            one model.
        sampling: Request parameters for the judge. Absent keys are not sent.
    """

    url: str
    model: NotRequired[str]
    sampling: NotRequired[dict[str, Any]]


class RunConfig(TypedDict):
    r"""One evaluation run: one model, a list of benchmarks and their system prompts.

    Attributes:
        url: Base URL of the vLLM server (with or without the trailing `/v1`).
            A URL on the command line (the argument after the config, or
            `--url`) replaces it.
        model: Served model id to evaluate. If absent, the server must serve
            exactly one model. `--model` replaces it. The `config.yaml` saved
            in a run folder always holds the served model id.
        benchmark_system_prompts: System prompts, each inserted verbatim as the
            first message of every sample of its benchmarks. `default`
            (required) is the prompt of every benchmark not listed; every other
            key is a name in `benchmarks`, whose prompt replaces `default` for
            that benchmark. `null` sends no system message.
        answer: Deprecated and ignored. Answers are no longer read between
            configurable markers: math reads the last `\boxed{}`, code the last
            fenced block, and IFEval / IFBench the whole final output.
        data_dir: Root directory holding the datasets in the Hub layout
            (`<data_dir>/<org>/<name>/...`).
        output_dir: Parent directory of the run folders. Every run writes its
            `results.jsonl`, `results_metadata.jsonl`, `output_raw/` and logs
            to a new folder in it (see `custom_eval.results.create_run_dir`);
            `--resume` continues a run in its folder.
        exp_name: Prefix of the run folder's name; empty or null for none
            (default "").
        max_generation_workers: Maximum concurrent generation requests to the
            vLLM server, across all benchmarks. A run uses at most its number
            of samples (problems x repeats, summed over the benchmarks).
        max_score_workers: Maximum concurrent scoring jobs (math checks,
            instruction checks, code tests), across all benchmarks. Scoring
            never holds a generation worker.
        max_judge_workers: Maximum concurrent requests to the LLM judge's vLLM
            server, across all benchmarks, separate from
            `max_generation_workers` (the evaluated model's); required when a
            benchmark that needs the judge is listed.
        benchmarks: Benchmarks to run
            (see `custom_eval.benchmarks.BENCHMARKS`).
        repeats: Generations per problem. `default` is the count of every
            benchmark not listed (1 without it); every other key is a name in
            `benchmarks`, whose count replaces `default` for that benchmark.
            Without `repeats`, every benchmark gets 1.
        sampling: Request parameters. Absent keys are not sent, so the server's
            defaults apply.
        judge: LLM judge; required when a benchmark that needs one is listed.
        bigcodebench_python: Python of the environment that runs
            `bigcodebench_instruct`'s tests (built by
            `examples/custom_eval/bigcodebench/build_bigcodebench_env.sh`);
            required when that benchmark is listed. It may change on resume.
    """

    url: str
    model: NotRequired[str]
    benchmark_system_prompts: dict[str, str | None]
    answer: NotRequired[Any]
    data_dir: str
    output_dir: str
    exp_name: NotRequired[str | None]
    max_generation_workers: int
    max_score_workers: int
    max_judge_workers: NotRequired[int]
    benchmarks: list[str]
    repeats: NotRequired[dict[str, int]]
    sampling: NotRequired[dict[str, Any]]
    judge: NotRequired[JudgeConfig]
    bigcodebench_python: NotRequired[str]


DEFAULT_KEY = "default"
"""Key of `benchmark_system_prompts` and `repeats` holding the value of every
benchmark the map does not list."""


class ConfigError(ValueError):
    """Raised when a run config is invalid."""


def _check_keys(
    section: str,
    data: dict[str, Any],
    required: dict[str, tuple[type, ...]],
    optional: dict[str, tuple[type, ...]],
) -> None:
    unknown = sorted(set(data) - set(required) - set(optional))
    if unknown:
        raise ConfigError(f"{section}: unknown key(s) {unknown}")
    missing = sorted(set(required) - set(data))
    if missing:
        raise ConfigError(f"{section}: missing required key(s) {missing}")
    for key, value in data.items():
        types = required[key] if key in required else optional[key]
        # bool is an int subclass; never accept it where a number is meant
        if isinstance(value, bool) and bool not in types:
            raise ConfigError(f"{section}.{key}: expected {types}, got {value!r}")
        if not isinstance(value, types):
            raise ConfigError(f"{section}.{key}: expected {types}, got {value!r}")


def _check_sampling(section: str, sampling: dict[str, Any]) -> None:
    for key in sampling:
        if not isinstance(key, str):
            raise ConfigError(f"{section}.sampling: keys must be strings, got {key!r}")
    if "n" in sampling:
        raise ConfigError(f"{section}.sampling: use 'repeats' instead of 'n'")
    if "stream" in sampling:
        raise ConfigError(f"{section}.sampling: 'stream' is not supported")


def validate_config(data: Any) -> RunConfig:
    """Validate a parsed run config.

    Args:
        data: Parsed YAML.

    Returns:
        The validated config.

    Raises:
        ConfigError: If the config is invalid.
    """
    if not isinstance(data, dict):
        raise ConfigError("config: expected a mapping at the top level")
    _check_keys(
        "config",
        data,
        required={
            "url": (str,),
            "benchmark_system_prompts": (dict,),
            "data_dir": (str,),
            "output_dir": (str,),
            "max_generation_workers": (int,),
            "max_score_workers": (int,),
            "benchmarks": (list,),
        },
        optional={
            "model": (str,),
            "answer": (object,),
            "exp_name": (str, type(None)),
            "max_judge_workers": (int,),
            "repeats": (dict,),
            "sampling": (dict,),
            "judge": (dict,),
            "bigcodebench_python": (str,),
        },
    )
    if data["max_generation_workers"] < 1:
        raise ConfigError("config.max_generation_workers: must be >= 1")
    if data["max_score_workers"] < 1:
        raise ConfigError("config.max_score_workers: must be >= 1")
    if "max_judge_workers" in data and data["max_judge_workers"] < 1:
        raise ConfigError("config.max_judge_workers: must be >= 1")
    if not data["benchmarks"] or not all(
        isinstance(b, str) for b in data["benchmarks"]
    ):
        raise ConfigError("config.benchmarks: expected a non-empty list of names")
    if len(set(data["benchmarks"])) != len(data["benchmarks"]):
        raise ConfigError("config.benchmarks: duplicate benchmark names")
    prompts = data["benchmark_system_prompts"]
    if DEFAULT_KEY not in prompts:
        raise ConfigError(
            f"config.benchmark_system_prompts: missing required key {DEFAULT_KEY!r}"
        )
    for name, prompt in prompts.items():
        if name != DEFAULT_KEY and name not in data["benchmarks"]:
            raise ConfigError(
                f"config.benchmark_system_prompts: {name!r} is neither "
                f"{DEFAULT_KEY!r} nor in config.benchmarks"
            )
        if not isinstance(prompt, str | None):
            raise ConfigError(
                f"config.benchmark_system_prompts.{name}: expected a string "
                f"or null, got {prompt!r}"
            )
    if "repeats" in data:
        for name, count in data["repeats"].items():
            if name != DEFAULT_KEY and name not in data["benchmarks"]:
                raise ConfigError(
                    f"config.repeats: {name!r} is neither {DEFAULT_KEY!r} nor in "
                    "config.benchmarks"
                )
            # bool is an int subclass; never accept it as a count
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ConfigError(
                    f"config.repeats.{name}: expected an integer >= 1, got {count!r}"
                )
    if "sampling" in data:
        _check_sampling("config", data["sampling"])
    if "judge" in data:
        judge = data["judge"]
        _check_keys(
            "config.judge",
            judge,
            required={"url": (str,)},
            optional={"model": (str,), "sampling": (dict,)},
        )
        if "sampling" in judge:
            _check_sampling("config.judge", judge["sampling"])
    return data  # type: ignore[return-value]


def load_config(path: str | Path, overrides: dict[str, str]) -> RunConfig:
    """Load a run config file (YAML), set `overrides` on top, then validate.

    Args:
        path: Path to the YAML file.
        overrides: Keys that replace the file's (the command line's URL and
            `--model`), as if written in the file; empty for none.

    Returns:
        The validated config.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if isinstance(data, dict):
        data = {**data, **overrides}
    return validate_config(data)


class _ConfigDumper(yaml.SafeDumper):
    """YAML dumper that writes multi-line strings as block literals (`|`)."""


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    # PyYAML falls back to a quoted style for a string a block literal can't
    # hold exactly (e.g. trailing spaces), so the round trip stays exact
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_ConfigDumper.add_representer(str, _represent_str)


def save_config(config: RunConfig, path: Path) -> None:
    """Write a run config to a YAML file that `load_config` reads back unchanged.

    Keys are written in `RunConfig` order. Comments and YAML anchors of the
    original file are not kept (an anchored value is written out in full).

    Args:
        config: The config to save.
        path: The file to write.
    """
    order = list(RunConfig.__annotations__)
    ordered = dict(sorted(config.items(), key=lambda item: order.index(item[0])))
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(
            ordered,
            f,
            Dumper=_ConfigDumper,
            sort_keys=False,
            default_flow_style=False,
            allow_unicode=True,
            width=math.inf,
        )


def system_prompt(config: RunConfig, benchmark: str) -> str | None:
    """System prompt of one benchmark of the run.

    Args:
        config: The run config.
        benchmark: Benchmark name, as listed in `benchmarks`.

    Returns:
        The benchmark's `benchmark_system_prompts` entry if it has one, else
        the `default` entry (None sends no system message).
    """
    prompts = config["benchmark_system_prompts"]
    return prompts[benchmark] if benchmark in prompts else prompts[DEFAULT_KEY]


def repeats(config: RunConfig, benchmark: str) -> int:
    """Generations per problem of one benchmark of the run.

    Args:
        config: The run config.
        benchmark: Benchmark name, as listed in `benchmarks`.

    Returns:
        The benchmark's `repeats` entry if it has one, else the `default`
        entry, else 1 (also when the config has no `repeats`).
    """
    if "repeats" not in config:
        return 1
    counts = config["repeats"]
    if benchmark in counts:
        return counts[benchmark]
    return counts[DEFAULT_KEY] if DEFAULT_KEY in counts else 1


def exp_name(config: RunConfig) -> str:
    """Run folder name prefix: `exp_name` if set, else "" (also for null)."""
    if "exp_name" not in config:
        return ""
    name = config["exp_name"]
    return name if name is not None else ""
