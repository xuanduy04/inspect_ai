import argparse
import sys
from pathlib import Path

from rich.console import Console

from custom_eval._score_pool import configure_score_workers
from custom_eval.benchmarks import BENCHMARKS, BuildContext
from custom_eval.config import (
    ConfigError,
    JudgeConfig,
    RunConfig,
    exp_name,
    load_config,
    repeats,
    save_config,
    system_prompt,
)
from custom_eval.download import DataMissingError, ensure_data
from custom_eval.judge import (
    JUDGE_ROLE,
    judge_model,
    judge_model_id,
    no_thinking_switch,
)
from custom_eval.model import (
    ModelLookupError,
    api_base,
    connect_model,
    resolve_model_id,
    resolve_scheme,
)
from custom_eval.results import (
    create_run_dir,
    output_paths,
    print_table,
    write_benchmark,
)
from custom_eval.solver import system_prompt_generate
from inspect_ai import eval_set, task_with
from inspect_ai.log import read_eval_log

GENERATION_POOL = "generation"
"""Connection pool of the evaluated model, capped by `max_generation_workers`
(the judge's is `JUDGE_ROLE`, capped by `max_judge_workers`)."""

TABLE_WIDTH = 160
"""Console width used when stdout is not a terminal."""

RETRY_ON_ERROR = 3
"""Times a sample is retried after an error before its benchmark attempt fails."""

RETRY_ATTEMPTS = 3
"""Times a failed benchmark is resumed within one invocation before giving up."""

RESUME_KEYS = (
    "model",
    "benchmark_system_prompts",
    "benchmarks",
    "repeats",
    "sampling",
    "judge",
)
"""Config keys that must be unchanged to resume a run (they change what is generated
or how it is scored). `model` is compared as the served model id, which both
configs hold (see `run`). `url`, `data_dir`, `bigcodebench_python`,
`max_generation_workers`, `max_score_workers` and `max_judge_workers` may
change; `output_dir` and `exp_name` are not used by a resume (the run folder is
given)."""


def check_resume(config: RunConfig, run_dir: Path) -> None:
    """Check that the run folder `run_dir` holds an earlier attempt of the same run.

    Args:
        config: The new config, with `model` set to the served model id.
        run_dir: The run folder given to `--resume`.

    Raises:
        ConfigError: If `run_dir` holds no run, or a different run.
    """
    previous_path = run_dir / "config.yaml"
    if not previous_path.exists():
        raise ConfigError(f"--resume: {run_dir} holds no run (no config.yaml)")
    previous = load_config(previous_path, {})
    changed = [
        key
        for key in RESUME_KEYS
        if (key in previous) != (key in config)
        or (key in previous and previous[key] != config[key])  # type: ignore[literal-required]
    ]
    if "model" in changed and "model" in previous and "model" in config:
        changed[changed.index("model")] = (
            f"model ({previous['model']} -> {config['model']})"
        )
    if changed:
        raise ConfigError(
            f"--resume: {run_dir} holds a different run (changed: "
            f"{', '.join(changed)}); restore the config to resume, or start a new "
            "run without --resume"
        )


def run(config: RunConfig, resume_dir: Path | None, console: Console) -> int:
    """Run one evaluation, or resume one: every benchmark of the config against one model.

    The config's `model` is set to the served model id. A new run gets a new
    run folder in `output_dir` (see `create_run_dir`) and saves that config
    there as `config.yaml`. A resumed run checks against it
    (see `check_resume`) and continues in `resume_dir`: finished benchmarks are
    reused and failed or interrupted ones resume from their completed samples.
    `results.jsonl`, `results_metadata.jsonl` and `output_raw/` are rewritten
    from the logs each time.

    Args:
        config: Validated run config.
        resume_dir: Run folder to resume, or None for a new run.
        console: Console for the results table.

    Returns:
        Process exit code (0 if every benchmark succeeded).
    """
    unknown = [b for b in config["benchmarks"] if b not in BENCHMARKS]
    if unknown:
        raise ConfigError(
            f"config.benchmarks: unknown {unknown}; available: {sorted(BENCHMARKS)}"
        )
    benchmarks = [BENCHMARKS[b] for b in config["benchmarks"]]
    judged = [b.name for b in benchmarks if b.judge is not None]
    if judged and "judge" not in config:
        raise ConfigError(f"config.judge: required by {judged}")
    if judged and "max_judge_workers" not in config:
        raise ConfigError(f"config.max_judge_workers: required by {judged}")

    data_dir = Path(config["data_dir"])
    ensure_data([spec for b in benchmarks for spec in b.data], data_dir)

    if "answer" in config:
        console.print(
            "[yellow]Warning:[/yellow] config.answer is deprecated and ignored: "
            "math reads the last \\boxed{}, code the last fenced code block, and "
            "IFEval/IFBench the whole final output",
            highlight=False,
        )

    config = config.copy()
    # a URL without http:// or https:// gets the scheme its server answers on;
    # the full URLs are what the run records (and what a resume compares)
    url = resolve_scheme(config["url"])
    config["url"] = url
    if "judge" in config:
        judge_config: JudgeConfig = config["judge"].copy()
        judge_config["url"] = resolve_scheme(judge_config["url"])
        config["judge"] = judge_config
    model_id = resolve_model_id(url, config["model"] if "model" in config else None)
    # the served model is part of the run, also when the config names none
    config["model"] = model_id
    sampling = config["sampling"] if "sampling" in config else {}
    if resume_dir is not None:
        check_resume(config, resume_dir)
    console.print(
        f"{'Resuming' if resume_dir is not None else 'Evaluating'} "
        f"[bold]{model_id}[/bold] at {api_base(url)}"
    )

    judge = config["judge"] if "judge" in config else None
    ctx = BuildContext(
        data_dir=data_dir,
        judge=judge,
        bigcodebench_python=config["bigcodebench_python"]
        if "bigcodebench_python" in config
        else None,
    )
    configure_score_workers(config["max_score_workers"])
    n_repeats = [repeats(config, b.name) for b in benchmarks]
    seed = sampling["seed"] if "seed" in sampling else None
    # each benchmark gets its own system prompt and repeats (see
    # `system_prompt` and `repeats`); a task's repeats are its epochs
    tasks = [
        task_with(
            b.build(ctx),
            solver=system_prompt_generate(system_prompt(config, b.name), seed),
            epochs=n,
        )
        for b, n in zip(benchmarks, n_repeats, strict=True)
    ]
    # samples of each task: its problems x its repeats
    n_samples = [
        len(task.dataset) * n for task, n in zip(tasks, n_repeats, strict=True)
    ]

    # at most every sample of every benchmark is in flight at once (max_samples
    # below), so the cap is at most the run's number of samples
    generation_workers = min(config["max_generation_workers"], sum(n_samples))
    model = connect_model(url, model_id, sampling, generation_workers, GENERATION_POOL)
    if judge is not None:
        # connect now so a bad judge URL fails before generation starts
        judge_id = judge_model_id(judge)
        no_thinking = [b.name for b in benchmarks if b.judge_no_thinking]
        if no_thinking:
            # a judge whose thinking cannot be turned off stops the whole run
            no_thinking_switch(judge_id, no_thinking)
        # `sampling` judges carry the config's judge sampling; `official` ones
        # only what the benchmark's official implementation sends. Both share
        # the judge's cap, max_judge_workers, which is separate from the
        # evaluated model's
        judges = {
            kind: judge_model(
                judge, judge_id, kind == "sampling", config["max_judge_workers"]
            )
            for kind in {b.judge for b in benchmarks if b.judge is not None}
        }
        tasks = [
            task_with(task, model_roles={JUDGE_ROLE: judges[b.judge]})
            if b.judge is not None
            else task
            for b, task in zip(benchmarks, tasks, strict=True)
        ]

    if resume_dir is None:
        run_dir = create_run_dir(config["output_dir"], exp_name(config), model_id)
        save_config(config, run_dir / "config.yaml")
    else:
        run_dir = resume_dir
    # unwrapped, so the path can be copied for --resume
    console.print(f"Run folder: {run_dir}", soft_wrap=True, markup=False)
    results_path, metadata_path, raw_dir, log_dir, submission_dir = output_paths(
        run_dir
    )

    # eval_set reuses the logs in log_dir: finished benchmarks are kept as they
    # are, failed or interrupted ones resume (completed samples are reused,
    # only the rest are generated and scored).
    # Generation and scoring are separate pools: every sample may be active at
    # once (max_samples, per task: the largest task's samples), so a sample
    # being scored never holds back another's generation. Requests are capped
    # by generation_workers (the model's max_connections) and, separately,
    # judge requests by max_judge_workers (the judge's); CPU scoring by
    # max_score_workers (score slots, and max_subprocesses so Inspect's own
    # subprocess cap is not lower). No epochs here: each task carries its own.
    _, headers = eval_set(
        tasks,
        log_dir=str(log_dir),
        model=model,
        max_tasks=len(tasks),
        max_samples=max(n_samples),
        max_subprocesses=config["max_score_workers"],
        retry_on_error=RETRY_ON_ERROR,
        retry_attempts=RETRY_ATTEMPTS,
    )

    results = []
    raw_dir.mkdir(exist_ok=True)
    with (
        open(results_path, "w", encoding="utf-8") as fr,
        open(metadata_path, "w", encoding="utf-8") as fm,
    ):
        by_task = {log.eval.task: log for log in headers}
        for benchmark, task, n in zip(benchmarks, tasks, n_repeats, strict=True):
            log = read_eval_log(by_task[benchmark.name].location)
            sample_ids = [sample.id for sample in task.dataset]
            with open(raw_dir / f"{benchmark.name}.jsonl", "w", encoding="utf-8") as fw:
                results.append(
                    write_benchmark(
                        benchmark,
                        log,
                        sample_ids,
                        model_id,
                        url,
                        n,
                        ctx,
                        fr,
                        fm,
                        fw,
                        submission_dir,
                    )
                )
    print_table(results, BENCHMARKS, console)
    console.print(
        f"Results: {results_path}\nMetadata: {metadata_path}\n"
        f"Outputs: {raw_dir}\nLogs: {log_dir}"
    )
    for result in results:
        if "submission" in result:
            # unwrapped, so the path can be copied
            console.print(
                f"Submission ({result['benchmark']}): {result['submission']}",
                soft_wrap=True,
                markup=False,
            )
    return 0 if all(r["status"] == "success" for r in results) else 1


def main() -> None:
    """Entry point: `custom-eval <config.yaml> [URL] [options]` (see `--help`)."""
    parser = argparse.ArgumentParser(
        prog="custom-eval",
        description="Evaluate a vLLM-served model on the suite's benchmarks.",
    )
    parser.add_argument("config", type=Path, help="run config (YAML)")
    parser.add_argument(
        "url",
        nargs="?",
        metavar="URL",
        help="vLLM server URL, used instead of the config's `url` (same as -u)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="RUN_DIR",
        help="continue the run in this run folder instead of starting a new run",
    )
    parser.add_argument(
        "-u",
        "--url",
        dest="url_option",
        metavar="URL",
        help="vLLM server URL, used instead of the config's `url`",
    )
    parser.add_argument(
        "-m",
        "--model",
        metavar="MODEL",
        help="served model id to evaluate, used instead of the config's `model`",
    )
    args = parser.parse_args()
    if args.url is not None and args.url_option is not None:
        parser.error("give the URL either as an argument or with -u/--url, not both")
    overrides: dict[str, str] = {}
    if args.url is not None:
        overrides["url"] = args.url
    if args.url_option is not None:
        overrides["url"] = args.url_option
    if args.model is not None:
        overrides["model"] = args.model
    console = Console()
    if not console.is_terminal:
        # logs redirected to a file: don't squeeze the table into 80 columns
        console = Console(width=TABLE_WIDTH)
    try:
        config = load_config(args.config, overrides)
        code = run(config, args.resume, console)
    except ConfigError as ex:
        console.print(f"[red]Config error:[/red] {ex}")
        sys.exit(2)
    except (DataMissingError, ModelLookupError) as ex:
        console.print(f"[red]Error:[/red] {ex}")
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
