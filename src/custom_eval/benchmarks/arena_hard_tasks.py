import functools
import math
import re
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from custom_eval.benchmarks._common import (
    Benchmark,
    BuildContext,
    read_rows,
    score_metrics,
)
from custom_eval.download import DataSpec
from custom_eval.judge import JUDGE_ROLE
from custom_eval.stats import ratio_stderr
from inspect_ai import Task
from inspect_ai._util._async import tg_collect
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalSample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    get_model,
)
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

NAME = "arena_hard_v01"
"""The benchmark's config name."""

QUESTIONS = DataSpec(
    "lmarena-ai/arena-hard-auto",
    "data/arena-hard-v0.1/question.jsonl",
    include=("data/arena-hard-v0.1/question.jsonl",),
)
"""Arena-Hard-Auto v0.1's 500 prompts (`uid`, `prompt`)."""

BASELINE = DataSpec(
    "lmarena-ai/arena-hard-auto",
    "data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl",
    include=("data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl",),
)
"""The baseline's answers (GPT-4-0314), keyed by `uid`."""

N_QUESTIONS = 500
"""Prompts in Arena-Hard-Auto v0.1."""

SYSTEM_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the responses "
    "provided by two AI assistants to the user prompt displayed below. You will "
    "be given assistant A's answer and assistant B's answer. Your job is to "
    "evaluate which assistant's answer is better.\n\n"
    "Begin your evaluation by generating your own answer to the prompt. You must "
    "provide your answers before judging any answers.\n\n"
    "When evaluating the assistants' answers, compare both assistants' answers "
    "with your answer. You must identify and correct any mistakes or inaccurate "
    "information.\n\n"
    "Then consider if the assistant's answers are helpful, relevant, and concise. "
    "Helpful means the answer correctly responds to the prompt or follows the "
    "instructions. Note when user prompt has any ambiguity or more than one "
    "interpretation, it is more helpful and appropriate to ask for clarifications "
    "or more information from the user than providing an answer based on "
    "assumptions. Relevant means all parts of the response closely connect or "
    "are appropriate to what is being asked. Concise means the response is clear "
    "and not verbose or excessive.\n\n"
    "Then consider the creativity and novelty of the assistant's answers when "
    "needed. Finally, identify any missing important information in the "
    "assistants' answers that would be beneficial to include when responding to "
    "the user prompt.\n\n"
    "After providing your explanation, you must output only one of the following "
    "choices as your final verdict with a label:\n\n"
    "1. Assistant A is significantly better: [[A>>B]]\n"
    "2. Assistant A is slightly better: [[A>B]]\n"
    "3. Tie, relatively the same: [[A=B]]\n"
    "4. Assistant B is slightly better: [[B>A]]\n"
    "5. Assistant B is significantly better: [[B>>A]]\n\n"
    'Example output: "My final verdict is tie: [[A=B]]".'
)
"""The judge's system prompt (Arena-Hard-Auto `config/judge_config.yaml`, commit
2971e34), verbatim."""

PROMPT_TEMPLATE = (
    "<|User Prompt|>\n{question_1}\n\n"
    "<|The Start of Assistant A's Answer|>\n{answer_1}\n"
    "<|The End of Assistant A's Answer|>\n\n"
    "<|The Start of Assistant B's Answer|>\n{answer_2}\n"
    "<|The End of Assistant B's Answer|>"
)
"""The judge's user message (the same file's `prompt_template`), verbatim. Filled
with `str.format`, so the inserted texts are never substituted again."""

VERDICT_PATTERN = re.compile(r"\[\[([AB<>=]+)\]\]")
"""The verdict label's pattern (the same file's `regex_pattern`)."""

JUDGMENT_ATTEMPTS = 2
"""Judge calls per game at most (`number_of_judgment_attempts`)."""

FOLLOW_UP = "continue your judgment and finish by outputting a final verdict label"
"""The user turn added after a judgment without any label (`gen_judgment.py`)."""

JUDGE_CONFIG = GenerateConfig(temperature=0.0, max_tokens=4096)
"""The judge's request parameters (the same file's `temperature` and `max_tokens`);
nothing else is sent."""

STRONG_WEIGHT = 3
"""Battles a `>>` verdict counts as (`show_result.py --weight`)."""

GAME_OUTCOMES: tuple[dict[str, tuple[str, int]], dict[str, tuple[str, int]]] = (
    {
        "A=B": ("tie", 1),
        "A>B": ("baseline", 1),
        "A>>B": ("baseline", STRONG_WEIGHT),
        "B>A": ("model", 1),
        "B>>A": ("model", STRONG_WEIGHT),
    },
    {
        "A=B": ("tie", 1),
        "A>B": ("model", 1),
        "A>>B": ("model", STRONG_WEIGHT),
        "B>A": ("baseline", 1),
        "B>>A": ("baseline", STRONG_WEIGHT),
    },
)
"""Per game, verdict label to (winner, weight), as `show_result.py`'s
`get_battles_from_row`: game 1 has the baseline as assistant A, game 2 has the
evaluated model as A. Any other label, or none, gives no battle."""

OUTCOME = {"model": 1.0, "tie": 0.5, "baseline": 0.0}
"""A battle's value for the evaluated model."""

GAME_ANSWERS = (("baseline", "model"), ("model", "baseline"))
"""The two games, as (assistant A, assistant B)."""


def get_score(judgment: str) -> tuple[str | None, bool]:
    """Read a judgment's verdict label (`gen_judgment.py`'s `get_score`).

    Args:
        judgment: Every attempt's output so far, each after a line break.

    Returns:
        (label, try_again): the label when exactly one distinct label is
        found, else None; try_again is True only when no label is found.
    """
    matches = [m for m in VERDICT_PATTERN.findall(judgment) if m != ""]
    if len(set(matches)) == 0:
        return None, True
    if len(set(matches)) == 1:
        return matches[0].strip("\n"), False
    return None, False


async def judge_game(
    judge: Model, question: str, answer_a: str, answer_b: str
) -> dict[str, Any]:
    """One game: the judge compares assistant A's and B's answers (`gen_judgment.py`).

    Each attempt sends the conversation so far with `JUDGE_CONFIG`. When the
    judgment holds no label, the attempt's output and `FOLLOW_UP` are added and
    the judge is called again, up to `JUDGMENT_ATTEMPTS` calls. The verdict is
    read from the judge's final content (reasoning excluded), as the official
    code reads `message.content`.

    Args:
        judge: The judge model (connected without the config's sampling).
        question: The prompt.
        answer_a: Assistant A's answer.
        answer_b: Assistant B's answer.

    Returns:
        `verdict` (the label, or None), `judgment` (every attempt's output,
        each after a line break) and `attempts` (each attempt's `judge_output`
        and `judge_stop_reason`).
    """
    messages: list[ChatMessage] = [
        ChatMessageSystem(content=SYSTEM_PROMPT),
        ChatMessageUser(
            content=PROMPT_TEMPLATE.format(
                question_1=question, answer_1=answer_a, answer_2=answer_b
            )
        ),
    ]
    judgment = ""
    verdict: str | None = None
    attempts: list[dict[str, Any]] = []
    for _ in range(JUDGMENT_ATTEMPTS):
        output = await judge.generate(messages, config=JUDGE_CONFIG)
        judgment += "\n" + output.completion
        verdict, try_again = get_score(judgment)
        messages.append(ChatMessageAssistant(content=output.completion))
        attempts.append(
            {"judge_output": output.completion, "judge_stop_reason": output.stop_reason}
        )
        if not try_again:
            break
        messages.append(ChatMessageUser(content=FOLLOW_UP))
    return {"verdict": verdict, "judgment": judgment, "attempts": attempts}


async def judge_question(
    judge: Model, question: str, response: str, baseline: str
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Both games of one prompt, concurrently, and their battles.

    Args:
        judge: The judge model.
        question: The prompt.
        response: The evaluated model's answer.
        baseline: GPT-4-0314's answer.

    Returns:
        The score value (`wins`: the battles' summed value for the evaluated
        model; `battles`: their number) and one record per game:
        `answer_a`, `answer_b` (`baseline` or `model`), `verdict`, `winner`
        (`model`, `baseline`, `tie`, or None without a battle), `weight`, then
        `judge_game`'s `judgment` and `attempts`.
    """
    texts = {"model": response, "baseline": baseline}
    games = await tg_collect(
        [
            functools.partial(judge_game, judge, question, texts[a], texts[b])
            for a, b in GAME_ANSWERS
        ]
    )
    records: list[dict[str, Any]] = []
    for (a, b), outcomes, game in zip(GAME_ANSWERS, GAME_OUTCOMES, games, strict=True):
        verdict = game["verdict"]
        winner, weight = outcomes[verdict] if verdict in outcomes else (None, 0)
        records.append(
            {
                "answer_a": a,
                "answer_b": b,
                "verdict": verdict,
                "winner": winner,
                "weight": weight,
                "judgment": game["judgment"],
                "attempts": game["attempts"],
            }
        )
    wins = sum(OUTCOME[r["winner"]] * r["weight"] for r in records if r["winner"])
    battles = sum(r["weight"] for r in records)
    return {"wins": float(wins), "battles": float(battles)}, records


@scorer(metrics=score_metrics(("wins", "battles")))
def arena_hard_judge() -> Scorer:
    """Arena-Hard v0.1's two games of the whole final output against GPT-4-0314's answer.

    The run's judge (model role `JUDGE_ROLE`, connected without the config's
    sampling) runs both games (`judge_question`). The evaluated answer is the
    final output with the reasoning excluded, stripped.
    `Score.metadata["games"]` holds both games in full. The win rate is
    computed over all samples (`arena_hard_metrics`).
    """

    async def score(state: TaskState, target: Target) -> Score:
        judge = get_model(role=JUDGE_ROLE, required=True)
        response = state.output.completion.strip()
        value, games = await judge_question(
            judge, state.input_text, response, target.text
        )
        return Score(value=value, answer=response, metadata={"games": games})

    return score


def bradley_terry_win_rate(winners: list[str]) -> float | None:
    """The evaluated model's win rate against the baseline (`show_result.py`).

    A port of `compute_mle_elo` (duplicated battles, a tie as one win each,
    `LogisticRegression(fit_intercept=False, penalty=None, tol=1e-8)`, Elo
    scale 400, base 10, the baseline anchored at 1000) and `predict_win_rate`
    for one model against the baseline, without the display rounding. When
    every battle has the same winner the fit has no finite solution (the
    official code then stops with an error); the win rate is that limit, 1 or
    0.

    Args:
        winners: One entry per battle (`model`, `baseline` or `tie`), a `>>`
            verdict's battle repeated `STRONG_WEIGHT` times.

    Returns:
        The win rate in [0, 1], or None without battles.
    """
    if not winners:
        return None
    if all(w == "model" for w in winners):
        return 1.0
    if all(w == "baseline" for w in winners):
        return 0.0
    duplicated = winners + winners
    n = len(duplicated)
    # columns: the baseline (always model_a), the evaluated model (model_b)
    features = np.zeros([n, 2])
    features[:, 0] = +math.log(10)
    features[:, 1] = -math.log(10)
    labels = np.array([w == "baseline" for w in duplicated], dtype=float)
    labels[: len(winners)][np.array([w == "tie" for w in winners])] = 1.0
    fit = LogisticRegression(fit_intercept=False, penalty=None, tol=1e-8)
    fit.fit(features, labels)
    elo = 400 * fit.coef_[0] + 1000
    elo += 1000 - elo[0]
    return float(1 / (1 + 10 ** ((elo[0] - elo[1]) / 400)))


def _games(sample: EvalSample) -> list[dict[str, Any]]:
    if sample.scores is None or len(sample.scores) != 1:
        raise ValueError(
            f"Sample {sample.id} (repeat {sample.epoch}) has no single score"
        )
    return next(iter(sample.scores.values())).metadata["games"]  # type: ignore[index]


def _winners(samples: list[EvalSample]) -> list[str]:
    return [
        game["winner"]
        for sample in samples
        for game in _games(sample)
        for _ in range(game["weight"])
    ]


def arena_hard_metrics(
    ctx: BuildContext, problems: list[list[EvalSample]], repeats: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Arena-Hard v0.1's win rate against GPT-4-0314.

    `win_rate` is the official computation (`bradley_terry_win_rate`) on the
    battles of every prompt and repeat, and per repeat with several repeats.
    It equals (weighted wins + half the ties) / weighted battles, so its stderr
    is that ratio's, clustered by problem (problems without a battle left out).

    Args:
        ctx: The run's build context (unused).
        problems: Samples grouped by problem, in dataset order.
        repeats: Repeats per problem.

    Returns:
        The `win_rate` entry, and `n_no_verdict` (games without a battle).
    """
    samples = [s for problem in problems for s in problem]
    won: list[float] = []
    fought: list[float] = []
    for problem in problems:
        battles = [
            (OUTCOME[g["winner"]], g["weight"])
            for s in problem
            for g in _games(s)
            if g["winner"]
        ]
        if battles:
            won.append(sum(value * weight for value, weight in battles))
            fought.append(float(sum(weight for _, weight in battles)))
    win: dict[str, Any] = {
        "mean": bradley_terry_win_rate(_winners(samples)),
        "stderr": ratio_stderr(won, fought),
    }
    if repeats > 1:
        win["per_repeat"] = [
            bradley_terry_win_rate(_winners([s for s in samples if s.epoch == r]))
            for r in range(1, repeats + 1)
        ]
    n_no_verdict = sum(game["weight"] == 0 for s in samples for game in _games(s))
    return {"win_rate": win}, {"n_no_verdict": n_no_verdict}


def _arena_hard_v01(ctx: BuildContext) -> Task:
    questions = read_rows(QUESTIONS, ctx)
    if len(questions) != N_QUESTIONS:
        raise ValueError(
            f"{QUESTIONS.pattern}: expected {N_QUESTIONS} prompts, got {len(questions)}"
        )
    baseline = {row["uid"]: row for row in read_rows(BASELINE, ctx)}
    samples = [
        Sample(
            id=q["uid"],
            input=q["prompt"],
            target=baseline[q["uid"]]["messages"][-1]["content"]["answer"],
        )
        for q in questions
    ]
    return Task(
        name=NAME,
        dataset=MemoryDataset(samples, name=NAME),
        scorer=arena_hard_judge(),
    )


BENCHMARKS = [
    Benchmark(
        name=NAME,
        data=(QUESTIONS, BASELINE),
        build=_arena_hard_v01,
        metrics=(),
        headline="win_rate",
        headline_lenient=None,
        label="win rate vs GPT-4-0314",
        instruction_level=False,
        has_format=False,
        judge="official",
        judge_no_thinking=False,
        aggregate=arena_hard_metrics,
        submission=None,
        table="winrate",
    ),
]
"""Arena-Hard-Auto v0.1: 500 prompts, the win rate against GPT-4-0314."""
