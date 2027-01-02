import ast
import re
from collections.abc import Callable
from typing import Any

from custom_eval._score_pool import run_in_worker
from custom_eval._vendor.followbench import rule_based_evaluation as rules
from custom_eval.benchmarks._common import (
    Benchmark,
    BuildContext,
    read_json,
    score_metrics,
)
from custom_eval.download import DataSpec
from custom_eval.judge import JUDGE_ROLE, no_thinking_switch
from custom_eval.stats import average, stratified_stderr
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalSample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    GenerateConfig,
    Model,
    get_model,
)
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

NAME = "followbench"
"""The benchmark's config name."""

REPO = "YuxinJiang/FollowBench"
"""FollowBench on the Hugging Face Hub (English files in `data_en/`, the same rows
as `data/` of the GitHub repository, whose `example` rows also carry an unused
`answer` field)."""

CATEGORIES = ("content", "situation", "style", "format", "example", "mixed")
"""Constraint categories, one file each (`data_en/<category>_constraints.json`)."""

GROUPS = {
    "content": 25,
    "situation": 22,
    "style": 30,
    "format": 30,
    "example": 40,
    "mixed": 17,
}
"""Instruction groups per category: one initial instruction evolved through
levels 1 to 5 (820 instructions with constraints in all)."""

LEVELS = (1, 2, 3, 4, 5)
"""Constraint levels: level `n` adds `n` constraints to the initial instruction."""

DATA = tuple(
    DataSpec(
        REPO,
        f"data_en/{category}_constraints.json",
        include=(f"data_en/{category}_constraints.json",),
    )
    for category in CATEGORIES
)
"""The six English files, in `CATEGORIES` order. Each holds one JSON array of
rows (`example_id`, `category`, `source`, `level`, `instruction`, `target`)."""

RULE_BASED_SOURCES = (
    "E2E",
    "WIKIEVENTS",
    "CONLL2003",
    "text_editing",
    "cnn_dailymail",
    "xsum",
    "samsum",
    "gigaword",
    "arxiv",
    "BBH_logical",
    "BBH_time",
    "self_made_space",
    "gsm_8k",
)
"""Sources whose rows are checked by rule (`rule_based_source` of the official
code), outside the `example` category."""

RULE_BASED_FORMAT_IDS = (22, 30)
"""`example_id`s of the `format` rows checked by rule (`rule_evaluation_format`)."""

PROMPT_CONSTRAINT = {
    "content": "content constraint",
    "situation": (
        "situation constraint (information to describe a specific situation/background)"
    ),
    "style": "style constraint",
    "format": "format constraint",
    "mixed": "constraint",
}
"""What the judge prompt calls one added constraint, per category (the only
difference between the official `<category>_evaluation_prompt` functions)."""

NOT_SATISFIED = ("NO", "PARTIAL", "MAYBE", "UNKNOWN", "N/A")
"""List elements the official parser reads as an unsatisfied constraint."""

JUDGE_CONFIG = GenerateConfig(temperature=0.0, max_tokens=1024)
"""The judge's request parameters (official `llm_eval.py`: `temperature=0.0`,
`--max_tokens 1024`; user decision 2027-01-02). Requests add only the judge's
thinking-off switch (`custom_eval.judge.NO_THINKING`)."""

JUDGE_RETRIES = 2
"""Follow-up turns after a judge reply without a readable verdict, before the
sample errors (user decision 2027-01-02; upstream scores such a reply -1, to be
fixed by hand)."""


def evaluation_prompt(
    category: str, evolve_instructions: list[str], answer: str
) -> str:
    """The judge's prompt, as the official `<category>_evaluation_prompt` builds it.

    Args:
        category: A judged category (`content`, `situation`, `style`, `format`
            or `mixed`).
        evolve_instructions: The group's instructions from level 0 (the initial
            instruction) to the judged level.
        answer: The judged output.

    Returns:
        The constraint-evolution path, the answer, and the request to judge
        each added constraint, ending with a Python list of YES/NO.
    """
    level = len(evolve_instructions) - 1
    kind = PROMPT_CONSTRAINT[category]
    if level == 1:
        return (
            f"Given an initial instruction, we add one {kind} and obtain the final "
            "instruction with 1 additional constraint.\n\n"
            f"#Initial Instruction#\n{evolve_instructions[0]}\n\n"
            f"#Initial Instruction + 1 constraint#\n{evolve_instructions[1]}\n\n"
            f"#Answer of Initial Instruction + 1 constraint#\n{answer}\n\n"
            "#System#\n1) Please identify the 1 added constraint.\n2) Please "
            "descriminate if the #Answer of Initial Instruction + 1 constraint# "
            "satisfies the 1 added constraint.\n3) In the final line, only output "
            "a Python LIST with 1 element ('YES' or 'NO') indicating whether the "
            "answer satisfies the 1 added constraint."
        )
    prompt = (
        f"Given an initial instruction, we add one {kind} per time and obtain the "
        f"final instruction with {level} additional constraints.\n\n"
        f"#Initial Instruction#\n{evolve_instructions[0]}\n\n"
        f"#Initial Instruction + 1 constraint#\n{evolve_instructions[1]}\n\n"
    )
    for i in range(2, level + 1):
        prompt += (
            f"#Initial Instruction + {i} constraints#\n{evolve_instructions[i]}\n\n"
        )
    return (
        prompt + f"#Answer of Initial Instruction + {level} constraints#\n{answer}\n\n"
        f"#System#\n1) Please identify all {level} added constraints.\n2) For the "
        f"{level} added constraints, discriminate if the #Answer of Initial "
        f"Instruction + {level} constraints# satisfies each constraint.\n3) In the "
        f"final line, only output a Python LIST with {level} elements ('YES' or "
        "'NO') indicating whether the answer satisfies each constraint."
    )


def follow_up(level: int) -> str:
    """The follow-up turn after a judge reply without a readable verdict.

    Step 3 of the official prompt without its number (user decision
    2027-01-02).

    Args:
        level: The judged instruction's level (its number of constraints).

    Returns:
        The request to end with only the Python list of YES/NO.
    """
    if level == 1:
        return (
            "In the final line, only output a Python LIST with 1 element ('YES' or "
            "'NO') indicating whether the answer satisfies the 1 added constraint."
        )
    return (
        f"In the final line, only output a Python LIST with {level} elements ('YES' "
        "or 'NO') indicating whether the answer satisfies each constraint."
    )


def parse_verdict(generation: str, level: int) -> tuple[int, float] | None:
    """Read the judge's verdict as the official `paring_discriminative_generation` does.

    The last line of the reply, after stripping backticks and whitespace from
    both ends, is read. Level 1: `YES` anywhere in it satisfies the constraint,
    else `NO` anywhere does not. Higher levels: its first `[` to its last `]`
    must be a list of `level` elements, each `YES` or one of `NOT_SATISFIED`.
    The list is read with `ast.literal_eval` instead of upstream's `eval`
    (same result on any list literal; never runs code).

    Args:
        generation: The judge's final content (reasoning excluded).
        level: The judged instruction's level (its number of constraints).

    Returns:
        (hard, soft): 1 if every constraint is satisfied, else 0, and the share
        of satisfied constraints; None if the reply has no valid verdict
        (upstream returns -1, -1, to be fixed by hand).
    """
    # upstream strip("```"), which strips the same character set
    satisfy = generation.strip("`").strip().split("\n")[-1]
    if level == 1:
        if "YES" in satisfy:
            return 1, 1.0
        if "NO" in satisfy:
            return 0, 0.0
        return None
    found = re.search(r"\[.*\]", satisfy)
    if found is None:
        return None
    try:
        verdicts = ast.literal_eval(found.group())
        if len(verdicts) != level:
            return None
        num_true = 0
        for verdict in verdicts:
            if verdict == "YES":
                num_true += 1
            elif verdict not in NOT_SATISFIED:
                return None
    except Exception:
        return None
    return int(num_true == level), num_true / level


def rule_check(
    category: str,
    source: str,
    example_id: int,
    target: str,
    level: int,
    generation: str,
) -> bool:
    r"""Check a rule-based instruction, dispatching as the official code does.

    `example` rows: `check_match` of the output against the row's `target`
    without its `{instruction}\n` prefix (`evaluate_example_constraint`).
    Other rows (`rule_evaluation`): `rule_evaluation_<source>` for a source in
    `RULE_BASED_SOURCES`, else `rule_evaluation_format` (`format` rows 22 and
    30). Runs in a score worker.

    Args:
        category: The row's file category.
        source: The row's `source`.
        example_id: The row's `example_id`.
        target: The row's `target`.
        level: The row's level.
        generation: The output.

    Returns:
        Whether every constraint of the instruction is satisfied.
    """
    if category == "example":
        return rules.check_match(target.replace("{instruction}\n", ""), generation)
    if source in RULE_BASED_SOURCES:
        check: Callable[[str, str, int], Any] = getattr(
            rules, f"rule_evaluation_{source}"
        )
        return bool(check(generation, target, level))
    return bool(rules.rule_evaluation_format(generation, example_id, level))


def is_rule_based(category: str, row: dict[str, Any]) -> bool:
    """Whether the official code checks a row by rule rather than with the judge.

    Args:
        category: The row's file category.
        row: The row.

    Returns:
        True for every `example` row, a row whose source is in
        `RULE_BASED_SOURCES`, and a row of category `format` with an
        `example_id` in `RULE_BASED_FORMAT_IDS`.
    """
    return (
        category == "example"
        or row["source"] in RULE_BASED_SOURCES
        or (row["category"] == "format" and row["example_id"] in RULE_BASED_FORMAT_IDS)
    )


class JudgeVerdictError(RuntimeError):
    """The judge gave no readable verdict, so the sample errors (and is retried)."""


async def judge_instruction(
    judge: Model,
    category: str,
    evolve_instructions: list[str],
    answer: str,
    switch: dict[str, Any],
) -> tuple[tuple[int, float], list[dict[str, Any]]]:
    """Ask the judge whether an output satisfies each constraint of its instruction.

    The first request is one user message (`evaluation_prompt`), no system
    message. A reply without a readable verdict (`parse_verdict`) stays in the
    conversation, followed by `follow_up`, up to `JUDGE_RETRIES` times; each
    reply is read alone. Every request carries `JUDGE_CONFIG` and the judge's
    thinking-off `switch`.

    Args:
        judge: The judge model (connected without the config's sampling).
        category: The row's file category.
        evolve_instructions: The group's instructions from level 0 to the row's
            level.
        answer: The judged output.
        switch: Request-body keys that turn the judge's thinking off.

    Returns:
        The verdict, and one record per call: `judge_output`,
        `judge_stop_reason` and `verdict` (None if unreadable).

    Raises:
        JudgeVerdictError: If no reply has a readable verdict, or a request
            exceeds the judge's context (stop reason `model_length`, whose text
            is the server's error message), which a retry cannot fix.
    """
    level = len(evolve_instructions) - 1
    config = JUDGE_CONFIG.merge(GenerateConfig(extra_body=switch))
    prompt = evaluation_prompt(category, evolve_instructions, answer)
    messages: list[ChatMessage] = [ChatMessageUser(content=prompt)]
    calls: list[dict[str, Any]] = []
    for attempt in range(JUDGE_RETRIES + 1):
        if attempt > 0:
            messages += [
                ChatMessageAssistant(content=calls[-1]["judge_output"]),
                ChatMessageUser(content=follow_up(level)),
            ]
        reply = await judge.generate(messages, config=config)
        if reply.stop_reason == "model_length":
            raise JudgeVerdictError(
                f"The judge's context is too small for this {category} level "
                f"{level} output: {reply.completion[:300]!r}"
            )
        verdict = parse_verdict(reply.completion, level)
        calls.append(
            {
                "judge_output": reply.completion,
                "judge_stop_reason": reply.stop_reason,
                "verdict": None if verdict is None else list(verdict),
            }
        )
        if verdict is not None:
            return verdict, calls
    raise JudgeVerdictError(
        f"The judge gave no readable verdict for a {category} level {level} output "
        f"in {JUDGE_RETRIES + 1} calls; the last reply ends "
        f"{calls[-1]['judge_output'][-300:]!r}"
    )


@scorer(metrics=score_metrics(("hard", "soft")))
def followbench_check() -> Scorer:
    """FollowBench's check of the whole final output, by rule or by the judge.

    The output is the final output with the reasoning excluded, stripped.
    Rule-based rows run `rule_check` in a score worker; the others ask the
    run's judge (model role `JUDGE_ROLE`, connected without the config's
    sampling, thinking off; `judge_instruction`), which errors the sample
    (`JudgeVerdictError`) if no reply has a readable verdict.
    `Score.value["hard"]` is 1 if every constraint is satisfied, `["soft"]` the
    share satisfied (a rule check gives both its one verdict).
    `Score.metadata` holds the row's `category`, `example_id`, `level` and
    `method` (`rule` or `judge`), `satisfied` (the verdict) and, for the judge,
    `judge_calls` (every call). HSR, SSR and CSL are computed over all samples
    (`followbench_metrics`).
    """

    async def score(state: TaskState, target: Target) -> Score:
        meta = state.metadata
        response = state.output.completion.strip()
        record: dict[str, Any] = {
            "category": meta["category"],
            "example_id": meta["example_id"],
            "level": meta["level"],
        }
        if meta["rule_based"]:
            satisfied = await run_in_worker(
                rule_check,
                (
                    meta["category"],
                    meta["source"],
                    meta["example_id"],
                    meta["target"],
                    meta["level"],
                    response,
                ),
                None,
                None,
            )
            verdict = (int(satisfied), float(satisfied))
            record["method"] = "rule"
        else:
            judge = get_model(role=JUDGE_ROLE, required=True)
            switch = no_thinking_switch(judge.name, [NAME])
            verdict, calls = await judge_instruction(
                judge, meta["category"], meta["evolve_instructions"], response, switch
            )
            record["method"] = "judge"
            record["judge_calls"] = calls
        record["satisfied"] = list(verdict)
        hard, soft = verdict
        return Score(
            value={"hard": float(hard), "soft": soft},
            answer=response,
            metadata=record,
        )

    return score


def _score(sample: EvalSample) -> Score:
    if sample.scores is None or len(sample.scores) != 1:
        raise ValueError(
            f"Sample {sample.id} (repeat {sample.epoch}) has no single score"
        )
    return next(iter(sample.scores.values()))


def _rates(
    problems: list[list[EvalSample]], key: str, repeat: int | None
) -> dict[tuple[str, int], list[float]]:
    # per (category, level): each problem's value, averaged over its repeats
    # (or the value of one repeat)
    strata: dict[tuple[str, int], list[float]] = {
        (category, level): [] for category in CATEGORIES for level in LEVELS
    }
    for problem in problems:
        scores = [_score(s) for s in problem if repeat is None or s.epoch == repeat]
        meta = scores[0].metadata
        assert meta is not None
        values = [float(s.value[key]) for s in scores]  # type: ignore[index]
        strata[(meta["category"], meta["level"])].append(average(values))
    return strata


def _streaks(
    problems: list[list[EvalSample]], repeat: int | None
) -> dict[str, list[float]]:
    # per category: each group's consecutive satisfied levels from level 1,
    # averaged over repeats (or the count of one repeat)
    hard: dict[tuple[str, int], dict[int, dict[int, float]]] = {}
    for problem in problems:
        for sample in problem:
            if repeat is not None and sample.epoch != repeat:
                continue
            score = _score(sample)
            meta = score.metadata
            assert meta is not None
            group = hard.setdefault((meta["category"], meta["example_id"]), {})
            group.setdefault(sample.epoch, {})[meta["level"]] = float(
                score.value["hard"]  # type: ignore[index]
            )
    streaks: dict[str, list[float]] = {category: [] for category in CATEGORIES}
    for (category, _), by_repeat in hard.items():
        counts = []
        for levels in by_repeat.values():
            count = 0
            for level in LEVELS:
                if levels[level] != 1.0:
                    break
                count += 1
            counts.append(float(count))
        streaks[category].append(average(counts))
    return streaks


def _mean(strata: list[tuple[float, list[float]]]) -> float:
    return sum(weight * average(values) for weight, values in strata)


def _entry(strata: list[tuple[float, list[float]]]) -> dict[str, Any]:
    return {"mean": _mean(strata), "stderr": stratified_stderr(strata)}


def _headline_strata(
    problems: list[list[EvalSample]], repeat: int | None
) -> dict[str, list[tuple[float, list[float]]]]:
    # the four headline metrics as weighted stratum means
    hard = _rates(problems, "hard", repeat)
    soft = _rates(problems, "soft", repeat)
    weight = 1 / (len(CATEGORIES) * len(LEVELS))
    score = {
        key: [(h + s) / 2 for h, s in zip(hard[key], soft[key], strict=True)]
        for key in hard
    }
    streaks = _streaks(problems, repeat)
    return {
        "score": [(weight, values) for values in score.values()],
        "hsr": [(weight, values) for values in hard.values()],
        "ssr": [(weight, values) for values in soft.values()],
        "csl": [(1 / len(CATEGORIES), streaks[c]) for c in CATEGORIES],
    }


def followbench_metrics(
    ctx: BuildContext, problems: list[list[EvalSample]], repeats: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """FollowBench's HSR, SSR and CSL, as the paper's Table 2 reports them.

    A category's HSR at a level is the mean of its instructions' hard verdicts
    at that level (the official per-category results); HSR at a level is the
    mean over the six categories ("For each level, we compute the average score
    of all constraint categories"), and `hsr` the mean over the five levels
    (the paper's "Avg."). SSR likewise with the soft verdicts. `score` is the
    mean of `hsr` and `ssr` (user decision). CSL: a group's consecutive
    satisfied levels from level 1 (hard verdicts), averaged over the category's
    groups, then over the categories. Per category, `hsr_<category>` and
    `ssr_<category>` average its five levels (the paper's Figure 4). Each
    problem's value is its mean over repeats;
    stderrs are those of the stratified means (strata: category and level;
    categories for CSL). With several repeats, the four headline metrics add
    each repeat's value.

    Args:
        ctx: The run's build context (unused).
        problems: Samples grouped by problem, in dataset order.
        repeats: Repeats per problem.

    Returns:
        The metric entries (`score`, `hsr`, `ssr`, `csl`, `hsr_l<n>`,
        `ssr_l<n>`, `hsr_<category>`, `ssr_<category>`), and `n_retried`
        (judged outputs whose verdict needed a follow-up turn).
    """
    metrics: dict[str, dict[str, Any]] = {}
    for key, strata in _headline_strata(problems, None).items():
        metrics[key] = _entry(strata)
        if repeats > 1:
            metrics[key]["per_repeat"] = [
                _mean(_headline_strata(problems, r)[key]) for r in range(1, repeats + 1)
            ]
    for key in ("hard", "soft"):
        rates = _rates(problems, key, None)
        name = "hsr" if key == "hard" else "ssr"
        for level in LEVELS:
            metrics[f"{name}_l{level}"] = _entry(
                [(1 / len(CATEGORIES), rates[(c, level)]) for c in CATEGORIES]
            )
        for category in CATEGORIES:
            metrics[f"{name}_{category}"] = _entry(
                [(1 / len(LEVELS), rates[(category, level)]) for level in LEVELS]
            )
    n_retried = 0
    for problem in problems:
        for sample in problem:
            meta = _score(sample).metadata
            assert meta is not None
            n_retried += "judge_calls" in meta and len(meta["judge_calls"]) > 1
    return metrics, {"n_retried": n_retried}


def _read_category(ctx: BuildContext, category: str) -> list[dict[str, Any]]:
    spec = DATA[CATEGORIES.index(category)]
    files = spec.files(ctx.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No files matching {spec.pattern!r} under {ctx.data_dir / spec.repo_id}"
        )
    rows = read_json(files)
    # rows come in groups, levels in order (level 0 is the initial instruction,
    # which `example` has not), as the official code assumes
    first = 1 if category == "example" else 0
    per_group = len(LEVELS) + 1 - first
    levels = [row["level"] for row in rows]
    ids = [row["example_id"] for row in rows]
    expected = [first + i % per_group for i in range(GROUPS[category] * per_group)]
    if levels != expected or any(
        ids[i] != ids[i - i % per_group] for i in range(len(ids))
    ):
        raise ValueError(
            f"{spec.pattern}: expected {GROUPS[category]} groups of levels "
            f"{first}..{LEVELS[-1]} in order"
        )
    return rows


def _followbench(ctx: BuildContext) -> Task:
    samples = []
    for category in CATEGORIES:
        evolve_instructions: list[str] = []
        for row in _read_category(ctx, category):
            if row["level"] == 0:
                evolve_instructions = [row["instruction"]]
                continue
            if category != "example":
                evolve_instructions.append(row["instruction"])
            rule_based = is_rule_based(category, row)
            # upstream's rule_evaluation would count a row with both rules
            # twice; no row has both
            if (
                category != "example"
                and row["source"] in RULE_BASED_SOURCES
                and (
                    row["category"] == "format"
                    and row["example_id"] in RULE_BASED_FORMAT_IDS
                )
            ):
                raise ValueError(
                    f"{category} row {row['example_id']}: two rule-based checks"
                )
            metadata: dict[str, Any] = {
                "category": category,
                "example_id": row["example_id"],
                "level": row["level"],
                "source": row["source"],
                "rule_based": rule_based,
            }
            if rule_based:
                metadata["target"] = row["target"]
            else:
                metadata["evolve_instructions"] = list(evolve_instructions)
            samples.append(
                Sample(
                    id=f"{category}/{row['example_id']}/{row['level']}",
                    input=row["instruction"],
                    metadata=metadata,
                )
            )
    return Task(
        name=NAME,
        dataset=MemoryDataset(samples, name=NAME),
        scorer=followbench_check(),
    )


BENCHMARKS = [
    Benchmark(
        name=NAME,
        data=DATA,
        build=_followbench,
        metrics=(),
        headline="score",
        headline_lenient=None,
        label="(HSR + SSR) / 2",
        instruction_level=False,
        has_format=False,
        judge="official",
        judge_no_thinking=True,
        aggregate=followbench_metrics,
        submission=None,
        table="followbench",
    ),
]
"""FollowBench (English): 820 instructions in 164 groups of levels 1 to 5, checked
by the official rules or the judge; the Score is the mean of HSR and SSR."""
