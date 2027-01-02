from typing import Any

from custom_eval.benchmarks._common import (
    Benchmark,
    BuildContext,
    read_jsonl,
    score_metrics,
)
from custom_eval.download import DataSpec
from custom_eval.judge import JUDGE_ROLE
from custom_eval.stats import ratio_stderr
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

NAME = "infobench"
"""The benchmark's config name."""

INFOBENCH = DataSpec("kqsong/InFoBench", "InfoBench.json", include=("InfoBench.json",))
"""InFoBench's 500 instructions and their decomposed questions. The file holds one
JSON object per line despite its `.json` extension."""

N_INSTRUCTIONS = 500
"""Instructions in InFoBench (252 in the Easy Set, 248 in the Hard Set)."""

N_QUESTIONS = 2250
"""Decomposed questions over all instructions."""

SYS_MSG = (
    "Based on the provided Input (if any) and Generated Text, answer the ensuing "
    "Questions with either a YES or NO choice. Your selection should be based on "
    "your judgment as well as the following rules:\n\n"
    "- YES: Select 'YES' if the generated text entirely fulfills the condition "
    "specified in the question. However, note that even minor inaccuracies "
    "exclude the text from receiving a 'YES' rating. As an illustration. "
    'consider a question that asks. "Does each sentence in the generated text '
    "use a second person?\u201d If even one sentence does not use the second "
    "person, the answer should NOT be 'YES'. To qualify for a 'YES' rating, the "
    "generated text must be entirely accurate and relevant to the question\n\n"
    "- NO: Opt for 'NO' if the generated text fails to meet the question's "
    "requirements or provides no information that could be utilized to answer "
    'the question. For instance, if the question asks. "Is the second sentence '
    'in the generated text a compound sentence?" and the generated text only has '
    "one sentence. it offers no relevant information to answer the question. "
    "Consequently, the answer should be 'NO'.'''"
)
"""The judge's instructions (`SYS_MSG` of the official `evaluation.py`), verbatim,
with its typos and the stray `'''` at the end. They open the first user message;
no system message is sent."""

JUDGE_CONFIG = GenerateConfig(temperature=0.0)
"""The judge's request parameters (`evaluation.py`'s default `--temperature 0`);
nothing else is sent."""


def infobench_prompt(instruction: str, input_text: str) -> str:
    r"""The evaluated model's user message: the instruction, then the input if any.

    Both texts are kept verbatim (user decision 2027-01-02).

    Args:
        instruction: The row's `instruction`.
        input_text: The row's `input` (empty for none).

    Returns:
        `instruction + "\n" + input`, or the instruction alone without input.
    """
    return instruction + "\n" + input_text if input_text else instruction


def first_question(input_text: str, output: str, question: str) -> str:
    """The first judge message of an output, as `evaluation.py` builds it.

    Args:
        input_text: The row's `input` (empty for none, which drops the `Input:`
            block).
        output: The judged output.
        question: The first decomposed question.

    Returns:
        `SYS_MSG`, the quoted input (if any), the quoted generated text and the
        question.
    """
    if input_text:
        return (
            f'{SYS_MSG}\n\nInput:\n"{input_text}"\n\nGenerated Text:\n"{output}"'
            f"\n\nQuestion:\n{question}\n"
        )
    return f'{SYS_MSG}\n\nGenerated Text:\n"{output}"\n\nQuestion:\n{question}\n'


def parse_answer(generation: str) -> bool | None:
    """Read the judge's YES/NO answer as `evaluation.py` does.

    A reply that starts with `yes` or `no` (any case) answers that; otherwise
    one with `YES` and no `NO` anywhere (case-sensitive, so `NOT` counts as
    `NO`) is a YES, one with `NO` and no `YES` a NO.

    Args:
        generation: The judge's final content (reasoning excluded).

    Returns:
        True for YES, False for NO, None for no answer.
    """
    lower = generation.lower()
    if lower.startswith("yes"):
        return True
    if lower.startswith("no"):
        return False
    if "YES" in generation and "NO" not in generation:
        return True
    if "YES" not in generation and "NO" in generation:
        return False
    return None


async def judge_questions(
    judge: Model, input_text: str, output: str, questions: list[str]
) -> tuple[list[bool | None], list[dict[str, Any]]]:
    r"""Ask the judge every decomposed question about one output (`run_evaluation`).

    One conversation: the first user message is `first_question`, each later
    question is sent as `f"{question}\n"` after the judge's previous replies
    (their final content). Every request carries `JUDGE_CONFIG`. A reply
    without a YES/NO answer records None and ends the conversation, so the
    remaining questions are never asked, as upstream. A context-length error
    (stop reason `model_length`, whose text is the server's error message) is
    such a reply; upstream retries it forever.

    Args:
        judge: The judge model (connected without the config's sampling).
        input_text: The row's `input`.
        output: The judged output.
        questions: The row's decomposed questions.

    Returns:
        The answers (upstream's `eval` list: True, False, or None for the last
        when the conversation ended early) and one record per question asked:
        `question`, `verdict`, `judge_output` and `judge_stop_reason`.
    """
    messages: list[ChatMessage] = []
    answers: list[bool | None] = []
    calls: list[dict[str, Any]] = []
    for question in questions:
        content = (
            first_question(input_text, output, question)
            if not messages
            else f"{question}\n"
        )
        messages.append(ChatMessageUser(content=content))
        reply = await judge.generate(messages, config=JUDGE_CONFIG)
        messages.append(ChatMessageAssistant(content=reply.completion))
        verdict = (
            None
            if reply.stop_reason == "model_length"
            else parse_answer(reply.completion)
        )
        answers.append(verdict)
        calls.append(
            {
                "question": question,
                "verdict": verdict,
                "judge_output": reply.completion,
                "judge_stop_reason": reply.stop_reason,
            }
        )
        if verdict is None:
            break
    return answers, calls


@scorer(metrics=score_metrics(("followed", "asked")))
def infobench_judge() -> Scorer:
    """InFoBench's decomposed questions about the whole final output.

    The run's judge (model role `JUDGE_ROLE`, connected without the config's
    sampling) answers each question (`judge_questions`). The judged output is
    the final output with the reasoning excluded, stripped.
    `Score.value["followed"]` counts the YES answers and `["asked"]` the
    questions asked; `Score.metadata` holds `eval` (the answers) and
    `judge_calls`. DRFR is computed over all samples (`infobench_metrics`).
    """

    async def score(state: TaskState, target: Target) -> Score:
        judge = get_model(role=JUDGE_ROLE, required=True)
        response = state.output.completion.strip()
        answers, calls = await judge_questions(
            judge,
            state.metadata["input"],
            response,
            state.metadata["decomposed_questions"],
        )
        return Score(
            value={
                "followed": float(sum(a is True for a in answers)),
                "asked": float(len(answers)),
            },
            answer=response,
            metadata={"eval": answers, "judge_calls": calls},
        )

    return score


def _answers(sample: EvalSample) -> list[bool | None]:
    if sample.scores is None or len(sample.scores) != 1:
        raise ValueError(
            f"Sample {sample.id} (repeat {sample.epoch}) has no single score"
        )
    return next(iter(sample.scores.values())).metadata["eval"]  # type: ignore[index]


def _drfr(samples: list[EvalSample]) -> float:
    answers = [a for s in samples for a in _answers(s)]
    return sum(a is True for a in answers) / len(answers)


def infobench_metrics(
    ctx: BuildContext, problems: list[list[EvalSample]], repeats: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """InFoBench's DRFR: the share of YES answers over every question asked.

    As `evaluation.py`'s `bool_ratio`, pooled over every problem and repeat:
    YES answers over all answers, a None answer counting as a NO; questions
    never asked (after a None) are not counted. The stderr is that ratio's,
    clustered by problem; with several repeats each repeat's DRFR is added.

    Args:
        ctx: The run's build context (unused).
        problems: Samples grouped by problem, in dataset order.
        repeats: Repeats per problem.

    Returns:
        The `drfr` entry, and `n_no_verdict` (judge replies without a YES/NO
        answer).
    """
    samples = [s for problem in problems for s in problem]
    followed = [float(sum(a is True for s in p for a in _answers(s))) for p in problems]
    asked = [float(sum(len(_answers(s)) for s in p)) for p in problems]
    drfr: dict[str, Any] = {
        "mean": sum(followed) / sum(asked),
        "stderr": ratio_stderr(followed, asked),
    }
    if repeats > 1:
        drfr["per_repeat"] = [
            _drfr([s for s in samples if s.epoch == r]) for r in range(1, repeats + 1)
        ]
    n_no_verdict = sum(a is None for s in samples for a in _answers(s))
    return {"drfr": drfr}, {"n_no_verdict": n_no_verdict}


def _infobench(ctx: BuildContext) -> Task:
    files = INFOBENCH.files(ctx.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No files matching {INFOBENCH.pattern!r} under "
            f"{ctx.data_dir / INFOBENCH.repo_id}"
        )
    rows = read_jsonl(files)
    n_questions = sum(len(row["decomposed_questions"]) for row in rows)
    if len(rows) != N_INSTRUCTIONS or n_questions != N_QUESTIONS:
        raise ValueError(
            f"{INFOBENCH.pattern}: expected {N_INSTRUCTIONS} instructions and "
            f"{N_QUESTIONS} questions, got {len(rows)} and {n_questions}"
        )
    samples = [
        Sample(
            id=row["id"],
            input=infobench_prompt(row["instruction"], row["input"]),
            metadata={
                "input": row["input"],
                "decomposed_questions": list(row["decomposed_questions"]),
            },
        )
        for row in rows
    ]
    return Task(
        name=NAME,
        dataset=MemoryDataset(samples, name=NAME),
        scorer=infobench_judge(),
    )


BENCHMARKS = [
    Benchmark(
        name=NAME,
        data=(INFOBENCH,),
        build=_infobench,
        metrics=(),
        headline="drfr",
        headline_lenient=None,
        label="DRFR",
        instruction_level=False,
        has_format=False,
        judge="official",
        judge_no_thinking=False,
        aggregate=infobench_metrics,
        submission=None,
        table="accuracy",
    ),
]
"""InFoBench: 500 instructions, 2,250 decomposed questions, DRFR by the official
judging."""
