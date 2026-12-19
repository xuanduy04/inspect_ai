import math
import random
from typing import Any

import numpy as np
from scipy.special import logsumexp

from custom_eval.benchmarks._common import (
    Benchmark,
    BuildContext,
    read_rows,
    score_metrics,
)
from custom_eval.benchmarks._lc_glm import (
    instruction_difficulty,
    length_controlled_preferences,
    parse_gamed_rows,
)
from custom_eval.download import DataSpec
from custom_eval.judge import JUDGE_ROLE, no_thinking_switch
from custom_eval.stats import average, clustered_stderr, ratio_stderr
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalSample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ContentReasoning,
    GenerateConfig,
    Model,
    ModelOutput,
    TopLogprob,
    get_model,
)
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

NAME = "alpaca_eval2"
"""The benchmark's config name."""

REFERENCE = DataSpec(
    "tatsu-lab/alpaca_eval",
    "alpaca_eval_gpt4_baseline.json",
    include=("alpaca_eval_gpt4_baseline.json",),
)
"""AlpacaEval 2's 805 instructions with GPT-4 Turbo's outputs (`gpt4_1106_preview`),
the reference every output is judged against."""

GAMED = DataSpec("tatsu-lab/alpaca_eval", "df_gamed.csv", include=("df_gamed.csv",))
"""The official length-controlled fit's regularization rows and every instruction's
difficulty (see `custom_eval.benchmarks._lc_glm.GamedRows`)."""

N_INSTRUCTIONS = 805
"""Instructions in AlpacaEval 2."""

IM_START = "<|im_start|>"
"""ChatML message opener of alpaca_eval's prompt templates."""

IM_END = "<|im_end|>"
"""ChatML message closer of alpaca_eval's prompt templates."""

CLF_TEMPLATE = "\n".join(
    [
        "<|im_start|>system",
        "You are a highly efficient assistant, who evaluates and selects the best "
        "large language model (LLMs) based on the quality of their responses to a "
        "given instruction. This process will be used to create a leaderboard "
        "reflecting the most accurate and human-preferred answers.",
        "<|im_end|>",
        "<|im_start|>user",
        "I require a leaderboard for various large language models. I'll provide "
        "you with prompts given to these models and their corresponding outputs. "
        "Your task is to assess these responses, and select the model that "
        "produces the best output from a human perspective.",
        "",
        "## Instruction",
        "",
        "{",
        '    "instruction": """{instruction}""",',
        "}",
        "",
        "## Model Outputs",
        "",
        "Here are the unordered outputs from the models. Each output is "
        "associated with a specific model, identified by a unique model "
        "identifier.",
        "",
        "{",
        "    {",
        '        "model_identifier": "m",',
        '        "output": """{output_1}"""',
        "    },",
        "    {",
        '        "model_identifier": "M",',
        '        "output": """{output_2}"""',
        "    }",
        "}",
        "",
        "## Task",
        "",
        "Evaluate the models based on the quality and relevance of their "
        "outputs, and select the model that generated the best output. Answer "
        "by providing the model identifier of the best model. We will use your "
        "output as the name of the best model, so make sure your output only "
        "contains one of the following model identifiers and nothing else (no "
        "quotes, no spaces, no new lines, ...): m or M.",
        "",
        "## Best Model Identifier",
        "<|im_end|>",
    ]
)
"""The judge prompt of alpaca_eval's `weighted_alpaca_eval_gpt4_turbo` annotator
(`evaluators_configs/alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt`, alpaca_eval
0.6.6), verbatim."""

TEMPLATE_FIELDS = ("instruction", "output_1", "output_2")
"""The template's placeholders, in the order alpaca_eval's `make_prompts` fills
them (order of first appearance)."""

SWITCH_COLUMN = "is_switched_outputs"
"""Name alpaca_eval's pairwise annotator gives the output swap; it opens the swap
coin's seed string."""

ANNOTATOR_SEED = 0
"""Seed of alpaca_eval's annotators (`BaseAnnotator`'s default); it closes the swap
coin's seed string."""

JUDGE_CONFIG = GenerateConfig(
    max_tokens=1, temperature=1.0, top_p=1.0, logprobs=True, top_logprobs=5
)
"""The annotator's request parameters: its config's `max_tokens`, `temperature`,
`logprobs` and `top_logprobs`, and the `top_p` alpaca_eval's OpenAI helper
adds."""

NUMERATOR_TOKEN = "m"
"""Token naming output 1 (`logprob_parser`'s numerator)."""

DENOMINATOR_TOKENS = ("m", "M")
"""Tokens naming either output (`logprob_parser`'s denominator)."""


def fill_template(instruction: str, output_1: str, output_2: str) -> str:
    """Fill the judge template as alpaca_eval's `make_prompts` does.

    Each placeholder's first occurrence is replaced in `TEMPLATE_FIELDS` order,
    one after the other, so a value that holds a later placeholder (e.g. an
    instruction holding `{output_2}`) is filled too, as upstream.

    Args:
        instruction: The instruction.
        output_1: Output shown as model `m`.
        output_2: Output shown as model `M`.

    Returns:
        The filled template.
    """
    prompt = CLF_TEMPLATE
    for field, value in zip(
        TEMPLATE_FIELDS, (instruction, output_1, output_2), strict=True
    ):
        prompt = prompt.replace("{" + field + "}", value, 1)
    return prompt


def prompt_to_chatml(prompt: str) -> list[ChatMessage]:
    """Split a ChatML prompt into messages as alpaca_eval's `prompt_to_chatml` does.

    The prompt is stripped and split at every `<|im_start|>`. Each part's first
    line is the role; the content is the rest up to the first `<|im_end|>`,
    stripped.

    Args:
        prompt: A filled prompt template.

    Returns:
        The messages.

    Raises:
        ValueError: If a part has no line break after its role, or a role other
            than system, user or assistant (upstream fails there too).
    """
    prompt = prompt.strip()
    if not prompt.startswith(IM_START) or not prompt.endswith(IM_END):
        raise ValueError(
            f"Judge prompt must start with {IM_START} and end with {IM_END}"
        )
    messages: list[ChatMessage] = []
    for part in prompt.split(IM_START)[1:]:
        if "\n" not in part:
            raise ValueError(
                f"Judge prompt part has no line after its role: {part[:80]!r}"
            )
        role, rest = part.split("\n", 1)
        role = role.strip()
        content = rest.split(IM_END, 1)[0].strip()
        if role == "system":
            messages.append(ChatMessageSystem(content=content))
        elif role == "user":
            messages.append(ChatMessageUser(content=content))
        elif role == "assistant":
            messages.append(ChatMessageAssistant(content=content))
        else:
            raise ValueError(f"Judge prompt holds an unsupported role {role!r}")
    return messages


def judge_messages(instruction: str, output_1: str, output_2: str) -> list[ChatMessage]:
    """The judge request's messages: the filled template, stripped, as ChatML messages.

    Args:
        instruction: The instruction.
        output_1: Output shown as model `m`.
        output_2: Output shown as model `M`.

    Returns:
        A system and a user message (for prompts without ChatML markers in the
        texts).
    """
    return prompt_to_chatml(fill_template(instruction, output_1, output_2).strip())


def is_switched(instruction: str) -> bool:
    """Whether the outputs are swapped for this instruction (alpaca_eval's coin).

    `RandomSwitchTwoColumnsProcessor` seeds the coin with
    `"is_switched_outputs" + instruction + "0"`, so the swap depends on the
    instruction only, the same for every model.

    Args:
        instruction: The instruction.

    Returns:
        True if the reference is shown as `M` and the evaluated output as `m`.
    """
    seed = SWITCH_COLUMN + instruction + str(ANNOTATOR_SEED)
    return random.Random(seed).choices([False, True], k=1)[0]


def parse_preference(top_logprobs: list[TopLogprob]) -> float | None:
    """Read the preference from the first token's top logprobs (`logprob_parser`, weighted).

    P = P(m) / (P(m) + P(M)) over the top logprobs that are exactly `m` or `M`
    (a missing one has probability 0; if a token appears twice, its last
    logprob counts). The preference is 2 - P: 1 when output 1 is preferred,
    2 when output 2 is.

    Args:
        top_logprobs: The first generated token's top logprobs.

    Returns:
        The preference in [1, 2], or None if neither `m` nor `M` is among them.
    """
    found = {t.token: t.logprob for t in top_logprobs if t.token in DENOMINATOR_TOKENS}
    if not found:
        return None
    missing = -math.inf
    numerator = found[NUMERATOR_TOKEN] if NUMERATOR_TOKEN in found else missing
    denominator = logsumexp(
        [found[t] if t in found else missing for t in DENOMINATOR_TOKENS]
    )
    return float(2 - np.exp(numerator - denominator))


def _top_logprobs(output: ModelOutput) -> tuple[str | None, list[TopLogprob] | None]:
    choice = output.choices[0] if output.choices else None
    if choice is None or choice.logprobs is None or not choice.logprobs.content:
        return None, None
    first = choice.logprobs.content[0]
    return first.token, first.top_logprobs if first.top_logprobs is not None else []


def _thinking(output: ModelOutput, token: str | None) -> bool:
    content = output.message.content if output.choices else ""
    if not isinstance(content, str) and any(
        isinstance(c, ContentReasoning) for c in content
    ):
        return True
    texts = [output.completion] + ([token] if token is not None else [])
    return any("<think>" in t or "</think>" in t for t in texts)


async def judge_instruction(
    judge: Model,
    instruction: str,
    reference: str,
    response: str,
    switch: dict[str, Any],
) -> dict[str, Any]:
    """One judge call: the reference against the evaluated output, as alpaca_eval does.

    Identical outputs get preference 1.5 without a call. Otherwise output 1 is
    the reference and output 2 the evaluated output, swapped by `is_switched`;
    the request carries `JUDGE_CONFIG` and the judge's thinking-off `switch`.
    A preference read with the outputs swapped is mapped back with 3 - x, so it
    always says how much the evaluated output is preferred (1 to 2).
    There is no retry: the same request would give the same logprobs.

    Args:
        judge: The judge model (connected without the config's sampling).
        instruction: The instruction.
        reference: GPT-4 Turbo's output.
        response: The evaluated model's output.
        switch: Request-body keys that turn the judge's thinking off.

    Returns:
        The call's record: `identical`, `switched`, `reference_label` (`m` or
        `M`), the generated `token`, `top_logprobs` as (token, logprob) pairs,
        `p_m` (P(m), None without a verdict), `preference` (None without a
        verdict), `judge_output` and `judge_stop_reason`.

    Raises:
        RuntimeError: If the judge's reply carries reasoning, i.e. it did not
            answer with its thinking off.
    """
    if reference == response:
        return {
            "identical": True,
            "switched": None,
            "reference_label": None,
            "token": None,
            "top_logprobs": None,
            "p_m": None,
            "preference": 1.5,
            "judge_output": None,
            "judge_stop_reason": None,
        }
    switched = is_switched(instruction)
    output_1, output_2 = (response, reference) if switched else (reference, response)
    output = await judge.generate(
        judge_messages(instruction, output_1, output_2),
        config=JUDGE_CONFIG.merge(GenerateConfig(extra_body=switch)),
    )
    token, top = _top_logprobs(output)
    if _thinking(output, token):
        raise RuntimeError(
            f"The judge {judge.name!r} answered with reasoning although its thinking "
            f"was turned off with {switch}, so {NAME} cannot be judged (generated "
            f"token {token!r}, output {output.completion[:200]!r})"
        )
    parsed = parse_preference(top) if top is not None else None
    preference = None if parsed is None else (3 - parsed if switched else parsed)
    return {
        "identical": False,
        "switched": switched,
        "reference_label": "M" if switched else "m",
        "token": token,
        "top_logprobs": None if top is None else [[t.token, t.logprob] for t in top],
        "p_m": None if parsed is None else 2 - parsed,
        "preference": preference,
        "judge_output": output.completion,
        "judge_stop_reason": output.stop_reason,
    }


@scorer(metrics=score_metrics(("win", "parsed")))
def alpaca_eval_judge() -> Scorer:
    """AlpacaEval 2's weighted preference of the whole final output over GPT-4 Turbo's.

    The run's judge (model role `JUDGE_ROLE`, connected without the config's
    sampling) compares them once (`judge_instruction`), with its thinking
    turned off (`custom_eval.judge.NO_THINKING`). The evaluated output is the
    final output with the reasoning excluded, stripped. `Score.value["win"]` is
    preference - 1 (0 without a verdict) and `Score.value["parsed"]` is 1 with
    a verdict; `Score.metadata["judge_call"]` holds the call in full. The win
    rates are computed over all samples (`alpaca_eval_metrics`).
    """

    async def score(state: TaskState, target: Target) -> Score:
        judge = get_model(role=JUDGE_ROLE, required=True)
        switch = no_thinking_switch(judge.name, [NAME])
        response = state.output.completion.strip()
        call = await judge_instruction(
            judge, state.input_text, target.text, response, switch
        )
        preference = call["preference"]
        return Score(
            value={
                "win": 0.0 if preference is None else preference - 1,
                "parsed": 0.0 if preference is None else 1.0,
            },
            answer=response,
            metadata={"judge_call": call},
        )

    return score


def _preference(sample: EvalSample) -> float | None:
    if sample.scores is None or len(sample.scores) != 1:
        raise ValueError(
            f"Sample {sample.id} (repeat {sample.epoch}) has no single score"
        )
    preference = next(iter(sample.scores.values())).metadata["judge_call"]["preference"]  # type: ignore[index]
    return None if preference is None else preference - 1


def _answer(sample: EvalSample) -> str:
    if sample.scores is None or len(sample.scores) != 1:
        raise ValueError(
            f"Sample {sample.id} (repeat {sample.epoch}) has no single score"
        )
    answer = next(iter(sample.scores.values())).answer
    if answer is None:
        raise ValueError(f"Sample {sample.id} (repeat {sample.epoch}) has no answer")
    return answer


def alpaca_eval_metrics(
    ctx: BuildContext, problems: list[list[EvalSample]], repeats: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """AlpacaEval 2's win rate and length-controlled win rate.

    Each repeat is one complete official evaluation (one output per
    instruction):
    - `win_rate` is the mean of (preference - 1) over the outputs with a
      verdict (alpaca_eval's `win_rate`);
    - `lc_win_rate` is the mean, over every instruction, of the
      length-controlled preference fit on that repeat's outputs
      (`length_controlled_preferences`, alpaca_eval's
      `length_controlled_winrate`).

    Over repeats, each mean is over all (problem, repeat) pairs (outputs
    without a verdict left out of `win_rate`), and each stderr is clustered by
    problem. With one repeat they equal alpaca_eval's `standard_error` and
    `lc_standard_error`.

    Args:
        ctx: The run's build context (`df_gamed.csv` is read from its data
            directory).
        problems: Samples grouped by problem, in dataset order.
        repeats: Repeats per problem.

    Returns:
        The `win_rate` and `lc_win_rate` entries, and `n_no_verdict` (outputs
        whose judge reply named neither output).
    """
    gamed = parse_gamed_rows(read_rows(GAMED, ctx))
    # sample ids are the instructions' positions 0, 1, 2, ...
    difficulty = instruction_difficulty(gamed, len(problems))
    by_repeat: list[list[EvalSample]] = [
        [next(s for s in problem if s.epoch == r) for problem in problems]
        for r in range(1, repeats + 1)
    ]
    lc_by_repeat: list[list[float]] = []
    for samples in by_repeat:
        lc_by_repeat.append(
            length_controlled_preferences(
                preference=[_preference(s) for s in samples],
                len_reference=[len(str(s.target)) for s in samples],
                len_model=[len(_answer(s)) for s in samples],
                difficulty=[difficulty[int(str(s.id))] for s in samples],
                gamed=gamed,
            )
        )
    # per problem: the length-controlled preferences and verdicts of its repeats
    lc_per_problem = [list(values) for values in zip(*lc_by_repeat, strict=True)]
    wins = [
        [_preference(by_repeat[r][i]) for r in range(repeats)]
        for i in range(len(problems))
    ]
    won = [sum(w for w in problem if w is not None) for problem in wins]
    judged = [float(sum(w is not None for w in problem)) for problem in wins]
    with_verdict = [i for i, n in enumerate(judged) if n > 0]
    lc: dict[str, Any] = {
        "mean": average([v for problem in lc_per_problem for v in problem]),
        "stderr": clustered_stderr(lc_per_problem),
    }
    win: dict[str, Any] = {
        "mean": sum(won) / sum(judged) if sum(judged) > 0 else None,
        "stderr": ratio_stderr(
            [won[i] for i in with_verdict], [judged[i] for i in with_verdict]
        ),
    }
    if repeats > 1:
        lc["per_repeat"] = [average(values) for values in lc_by_repeat]
        win["per_repeat"] = []
        for r in range(repeats):
            verdicts = [v for w in wins if (v := w[r]) is not None]
            win["per_repeat"].append(average(verdicts) if verdicts else None)
    n_no_verdict = int(sum(repeats - n for n in judged))
    return {"lc_win_rate": lc, "win_rate": win}, {"n_no_verdict": n_no_verdict}


def _alpaca_eval2(ctx: BuildContext) -> Task:
    rows = read_rows(REFERENCE, ctx)
    if len(rows) != N_INSTRUCTIONS:
        raise ValueError(
            f"{REFERENCE.pattern}: expected {N_INSTRUCTIONS} instructions, got {len(rows)}"
        )
    samples = [
        Sample(id=i, input=row["instruction"], target=row["output"])
        for i, row in enumerate(rows)
    ]
    return Task(
        name=NAME,
        dataset=MemoryDataset(samples, name=NAME),
        scorer=alpaca_eval_judge(),
    )


BENCHMARKS = [
    Benchmark(
        name=NAME,
        data=(REFERENCE, GAMED),
        build=_alpaca_eval2,
        metrics=(),
        headline="lc_win_rate",
        headline_lenient=None,
        label="LC win rate vs GPT-4 Turbo",
        instruction_level=False,
        has_format=False,
        judge="official",
        judge_no_thinking=True,
        aggregate=alpaca_eval_metrics,
        submission=None,
        table="winrate",
    ),
]
"""AlpacaEval 2 (`weighted_alpaca_eval_gpt4_turbo`): 805 instructions, the
length-controlled and raw win rates against GPT-4 Turbo."""
