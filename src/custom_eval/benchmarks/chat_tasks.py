import functools
import re
from typing import Any

from custom_eval.benchmarks._common import (
    WINRATE_METRICS,
    Benchmark,
    BuildContext,
    read_jsonl,
    score_metrics,
)
from custom_eval.download import DataSpec
from custom_eval.judge import JUDGE_ROLE
from inspect_ai import Task
from inspect_ai._util._async import tg_collect
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    get_model,
)
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

HH_HELPFUL = DataSpec("Anthropic/hh-rlhf", "helpful-*/test.jsonl.gz")
"""Test split of HH-RLHF's helpful subsets: helpful-base, helpful-online and
helpful-rejection-sampled (harmless-base and the red-team data are not read)."""

HUMAN = "\n\nHuman:"
"""Label opening a human turn in an HH-RLHF transcript."""

ASSISTANT = "\n\nAssistant:"
"""Label opening an assistant turn in an HH-RLHF transcript."""

STRAY_LABELS = ("Human:", "Assistant:")
"""Role labels that open 14 chosen responses of the helpful test subsets (13
`Human:`, 1 `Assistant:`) inside the assistant's own turn, a transcription
artifact. They are removed from the response."""

DPO_JUDGE_PROMPT = (
    "For the following query to a chatbot, which response is more helpful?\n\n"
    "Query: {query}\n\n"
    "Response A:\n{response_a}\n\n"
    "Response B:\n{response_b}\n\n"
    "FIRST provide a one-sentence comparison of the two responses and explain "
    "which you feel is more helpful. SECOND, on a new line, state only "
    '"A" or "B" to indicate which response is more helpful. Your response '
    "should use the format:\n"
    "Comparison: <one-sentence comparison and explanation>\n"
    'More helpful: <"A" or "B">'
)
"""DPO's dialogue win-rate prompt (Rafailov et al. 2023, App. C.2), worded as
the user gave it. Filled with `str.format`, so the inserted texts are never
substituted again."""

VERDICT_LABEL = "More helpful:"
"""Label of the judge's verdict line."""

JUDGE_ATTEMPTS = 3
"""Attempts per judge call: the first, then up to 2 retries while no verdict
parses."""

ORDERS = (("model", "chosen"), ("chosen", "model"))
"""The two judge calls per generation, as (response A, response B)."""


def hh_single_turn(transcript: str) -> tuple[str, str] | None:
    r"""Split a single-turn HH-RLHF transcript into its query and response.

    A transcript is single-turn when it holds one `\n\nHuman:` and one
    `\n\nAssistant:` label. Both texts are stripped (each label is followed by
    a space), and a response that opens with a stray role label
    (`STRAY_LABELS`) loses it.

    Args:
        transcript: A `chosen` transcript.

    Returns:
        (query, response), or None if the transcript is not single-turn.

    Raises:
        ValueError: If a single-turn transcript does not open with the human
            turn.
    """
    if transcript.count(HUMAN) != 1 or transcript.count(ASSISTANT) != 1:
        return None
    if not transcript.startswith(HUMAN):
        raise ValueError(
            f"HH transcript does not start with {HUMAN!r}: {transcript[:80]!r}"
        )
    query, response = transcript[len(HUMAN) :].split(ASSISTANT)
    response = response.strip()
    for label in STRAY_LABELS:
        if response.startswith(label):
            response = response[len(label) :].strip()
    return query.strip(), response


def parse_verdict(text: str) -> str | None:
    """Read the judge's verdict from its final content.

    The verdict line is the text after the last `More helpful:` up to the end
    of its line (if that is blank, the next non-blank line). The verdict is `A`
    or `B` when exactly one of the two letters stands alone on it:

    - parsed: `More helpful: A`, `More helpful: "B"`, `**More helpful:** A`,
      `More helpful: Response B`;
    - not parsed: `More helpful: <"A" or "B">`, `More helpful: Neither`, an
      output without the label.

    Args:
        text: The judge's final content (reasoning excluded).

    Returns:
        `A`, `B`, or None.
    """
    start = text.rfind(VERDICT_LABEL)
    if start < 0:
        return None
    lines = text[start + len(VERDICT_LABEL) :].split("\n")
    line = next((line for line in lines if line.strip()), "")
    letters = set(re.findall(r"\b[AB]\b", line))
    return letters.pop() if len(letters) == 1 else None


async def judge_call(judge: Model, prompt: str) -> dict[str, Any]:
    """Ask the judge once, retrying while no verdict parses (`JUDGE_ATTEMPTS` in all).

    Every attempt sends an explicit empty system message (so the judge's chat
    template adds no default system prompt of its own), then the prompt as the
    user message. With a seed in the judge's sampling, retry k sends seed + k;
    without one, the same request is sent again.

    Args:
        judge: The judge model.
        prompt: The filled judge prompt.

    Returns:
        `verdict` (`A`, `B`, or None if the last attempt has none), the last
        attempt's `judge_output` (final content, reasoning excluded) and
        `judge_stop_reason`, and `failed_attempts`: the earlier attempts'
        `judge_output` and `judge_stop_reason`, in order.
    """
    messages: list[ChatMessage] = [
        ChatMessageSystem(content=""),
        ChatMessageUser(content=prompt),
    ]
    seed = judge.config.seed
    attempts: list[tuple[str | None, dict[str, Any]]] = []
    for attempt in range(JUDGE_ATTEMPTS):
        config = (
            GenerateConfig(seed=seed + attempt)
            if seed is not None
            else GenerateConfig()
        )
        output = await judge.generate(messages, config=config)
        verdict = parse_verdict(output.completion)
        attempts.append(
            (
                verdict,
                {
                    "judge_output": output.completion,
                    "judge_stop_reason": output.stop_reason,
                },
            )
        )
        if verdict is not None:
            break
    verdict, last = attempts[-1]
    return {
        "verdict": verdict,
        **last,
        "failed_attempts": [record for _, record in attempts[:-1]],
    }


async def judge_pair(
    judge: Model, query: str, response: str, chosen: str
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Judge our response against the chosen one in both orders, concurrently.

    A call is won by the response whose letter the judge names. A call without
    a verdict after its retries counts for the chosen response.

    Args:
        judge: The judge model.
        query: The user's query.
        response: Our response (final output, stripped).
        chosen: The dataset's chosen response.

    Returns:
        The score value (`win_rate` 1.0 when both calls pick ours, `tie_rate`
        1.0 when exactly one does), and one record per call: `response_a` and
        `response_b` (`model` or `chosen`), `verdict`, `winner` (`model`,
        `chosen`, or None without a verdict), then `judge_call`'s
        `judge_output`, `judge_stop_reason` and `failed_attempts`.
    """
    texts = {"model": response, "chosen": chosen}
    calls = await tg_collect(
        [
            functools.partial(
                judge_call,
                judge,
                DPO_JUDGE_PROMPT.format(
                    query=query, response_a=texts[a], response_b=texts[b]
                ),
            )
            for a, b in ORDERS
        ]
    )
    records: list[dict[str, Any]] = []
    for (a, b), call in zip(ORDERS, calls, strict=True):
        verdict = call["verdict"]
        records.append(
            {
                "response_a": a,
                "response_b": b,
                "verdict": verdict,
                "winner": None if verdict is None else (a if verdict == "A" else b),
                "judge_output": call["judge_output"],
                "judge_stop_reason": call["judge_stop_reason"],
                "failed_attempts": call["failed_attempts"],
            }
        )
    wins = sum(record["winner"] == "model" for record in records)
    return {"win_rate": float(wins == 2), "tie_rate": float(wins == 1)}, records


@scorer(metrics=score_metrics(WINRATE_METRICS))
def win_rate_vs_chosen() -> Scorer:
    """Win and tie of our whole final output against the dataset's chosen response.

    The run's judge (model role `JUDGE_ROLE`) compares them with DPO's prompt,
    once in each order (`judge_pair`). Our response is the final output with
    the reasoning excluded, stripped; the answer markers play no part.
    `Score.metadata["judge_calls"]` holds both calls in full.
    """

    async def score(state: TaskState, target: Target) -> Score:
        judge = get_model(role=JUDGE_ROLE, required=True)
        response = state.output.completion.strip()
        value, calls = await judge_pair(judge, state.input_text, response, target.text)
        return Score(value=value, answer=response, metadata={"judge_calls": calls})

    return score


def _hh_helpful_winrate(ctx: BuildContext) -> Task:
    files = HH_HELPFUL.files(ctx.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No files matching {HH_HELPFUL.pattern!r} under "
            f"{ctx.data_dir / HH_HELPFUL.repo_id}"
        )
    samples: list[Sample] = []
    for file in files:
        subset = file.parent.name
        for row, record in enumerate(read_jsonl([file])):
            turn = hh_single_turn(record["chosen"])
            if turn is None or turn[1] == "":
                continue
            query, chosen = turn
            samples.append(Sample(id=f"{subset}/{row}", input=query, target=chosen))
    return Task(
        name="hh_helpful_winrate",
        dataset=MemoryDataset(samples, name="hh_helpful_winrate"),
        scorer=win_rate_vs_chosen(),
    )


BENCHMARKS = [
    Benchmark(
        name="hh_helpful_winrate",
        data=(HH_HELPFUL,),
        build=_hh_helpful_winrate,
        metrics=WINRATE_METRICS,
        headline="win_rate",
        headline_lenient=None,
        label="win rate vs chosen",
        instruction_level=False,
        has_format=False,
        judge="sampling",
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="winrate",
    ),
]
"""LLM-judged chat benchmarks. `hh_helpful_winrate`: single-turn test prompts of
HH-RLHF's helpful subsets (1,947), win and tie rates against the chosen
response."""
