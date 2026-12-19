import csv
import io
import re
import unicodedata
from collections import Counter
from typing import Any

from custom_eval.benchmarks._common import (
    Benchmark,
    BuildContext,
    read_rows,
    score_metrics,
)
from custom_eval.download import DataSpec
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalSample
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.scorer._math import _ANSWER_MARKER, _boxed_candidates
from inspect_ai.solver import TaskState

VMLU_DIR = "ZaloAI-Jaist/vmlu_mqa_v1.5"
"""Folder under the data directory holding the official Vi-MQA v1.5 files. VMLU
is not on the Hugging Face Hub: `examples/custom_eval/prepare_vmlu.py` puts the
files of the archive downloaded from vmlu.ai here."""

PREPARE = (
    "VMLU is not on the Hugging Face Hub: download vmlu_mqa_v1.5.zip from vmlu.ai "
    "and run `python examples/custom_eval/prepare_vmlu.py <the zip> --data-dir "
    "<your data_dir>`"
)
"""How to put the VMLU files in place, shown when they are missing."""

VMLU_DEV = DataSpec(VMLU_DIR, "dev.jsonl", prepare=PREPARE)
VMLU_VALID = DataSpec(VMLU_DIR, "valid.jsonl", prepare=PREPARE)
VMLU_TEST = DataSpec(VMLU_DIR, "test.jsonl", prepare=PREPARE)

N_QUESTIONS = {VMLU_DEV: 303, VMLU_VALID: 744, VMLU_TEST: 9833}
"""Questions in each file of the official archive."""

VMLU_LETTERS = "ABCDE"
"""Choice letters: a question with n choices (3 to 5) uses the first n."""

_NOUN = r"(?:đáp\s+án|câu\s+trả\s+lời|trả\s+lời|phương\s+án|lựa\s+chọn)"
"""Vietnamese words for the answer or an option: `đáp án` (answer), `câu trả lời` /
`trả lời` (reply), `phương án` / `lựa chọn` (option)."""

_QUALIFIER = (
    r"(?:đúng|chính\s+xác|cuối\s+cùng|phù\s+hợp|thích\s+hợp|hợp\s+lý|hợp\s+lí|"
    r"tốt|nhất|phải|của\s+tôi|đúng\s+đắn)"
)
"""Words that may stand between the noun and `là` or `:`: `đáp án đúng là`, `đáp án
chính xác nhất là`, `đáp án cuối cùng là`, `đáp án đúng phải là`, ..."""

_LIST = r"(?<!các\s)(?<!từng\s)(?<!những\s)(?<!mỗi\s)(?<!hai\s)(?<!ba\s)(?<!bốn\s)"
"""A noun after these words opens a list of options (`Xem xét từng phương án:`,
`So sánh các lựa chọn:`), not an answer."""

_VI_MARKER = re.compile(
    "(?i:"
    rf"(?<!\w){_LIST}{_NOUN}(?:\s+{_QUALIFIER}){{0,4}}[^\S\n]*(?:là[^\S\n]*:?|:)"
    r"|(?<!\w)kết\s+luận(?:\s+cuối\s+cùng)?[^\S\n]*:"
    r"|(?<!\w)(?<!lựa\s)(?<!không\s)chọn(?:\s+(?:đáp\s+án|phương\s+án|câu|ý))?"
    r"[^\S\n]*:?"
    ")"
)
"""Vietnamese indicators followed by the letter: `Đáp án: B`, `Vậy đáp án đúng là
B`, `Đáp án chính xác là phương án B`, `Kết luận: Phương án B`, `Tôi chọn phương án
B`, `Chọn đáp án B` (`chọn` = choose; not `lựa chọn` = option, not `không chọn`)."""

_MARK = r"[\s*_`\"'“”‘’()\[\]]{0,8}"
"""Markup and spaces around a letter: `**B**`, `(B)`, `"B"`."""

_ASIDE = (
    r"(?:(?:\"[^\"\n]{0,200}\"|“[^”\n]{0,200}”|\([^()\n]{0,200}\)"
    rf"|[.:\-–]\s(?:(?!(?i:{_NOUN}))(?![A-E](?!\w))[^\n]){{1,120}}?)\s{{0,4}})?"
)
"""The option's text, restated between its letter and `là`: `phương án D "Cả A, B
và C"`, `phương án C. Việt Trì`, `phương án B - TP Hồ Chí Minh` (without another
option or letter in it)."""

_LETTER_FIRST = re.compile(
    rf"(?<!\w)(?i:{_NOUN}){_MARK}([A-E])(?!\w){_MARK}{_ASIDE}"
    rf"(?i:là){_MARK}(?i:{_NOUN})"
    r"(?:\s+(?!(?i:không|chưa|chẳng|sai|kém|ít)(?!\w))[^\s.,;:!?\n]+){0,3}"
    r"\s+(?i:đúng|chính\s+xác|phù\s+hợp|thích\s+hợp|hợp\s+lý|hợp\s+lí|tốt\s+nhất)"
)
"""Vietnamese indicators after the letter: `Phương án B là đáp án đúng`, `Phương án
B là đáp án chính xác nhất`, `Phương án C là câu trả lời đúng`, `Phương án D là
đáp án đầy đủ và chính xác nhất` (no negation such as `không` before the
qualifier)."""

_LEAD = re.compile(
    r"(?:[\s*_`\"'“”‘’(\[$:=>→⇒\-]|\\text\w*\{|\\math\w*\{){0,12}"
    rf"(?:(?i:{_NOUN}|câu|ý|option|choice)(?!\w))?"
    r"(?:[\s*_`\"'“”‘’(\[$]|\\text\w*\{|\\math\w*\{){0,12}"
)
"""What may come between an indicator and the letter: markup, `:`, an arrow, or a
noun (`đáp án đúng là: **phương án B**`, `the answer is (B)`)."""

_MORE_LETTERS = re.compile(
    r"[*_`\"'”’)\]$]{0,6}\s*"
    r"(?:/|[,;]\s*[A-E](?!\w)|\s(?i:và|hoặc|hay|or|and)\s+[A-E](?!\w))"
)
"""After a letter: more letters (`A/B/C/D`, `A, C`, `A và C`, `A hoặc B`), which
name no single answer."""

_ONE_LINE = re.compile(
    r"[\s*_`\"'“”‘’(\[$]{0,12}([A-E])"
    r"(?:[*_`\"'“”’)\]$]{0,6}\s*(?:$|[.):](?!\d)))"
)
"""A line or box content that names one letter: `B`, `**B**`, `(B)`, `B.`, `B. <the
option's text>`, `B) ...`, `B: ...`."""

_LONE_LETTER = re.compile(
    r"[\s*_`\"'“”‘’(\[$]{0,12}([A-E])[*_`\"'”’)\]$]{0,6}\.?[*_`\"'”’)\]$]{0,6}\s*"
)
"""A line that is a letter alone: `B`, `**B**`, `(B)`, `B.`, `**B.**` (not `A. *`,
the start of an option cut off by `max_tokens`)."""

_LATEX_WRAPPER = re.compile(r"\\(?:text\w*|math\w*)\{|\}")
"""LaTeX text wrappers in a box: `\\boxed{\\text{B}}`."""

_AFTER_MARKER_CHARS = 256
"""Characters read after an indicator: `_LEAD`, the letter and `_MORE_LETTERS`
span far fewer, and a bounded read keeps an output full of indicators linear."""


def _letter_after(text: str, letters: str) -> str | None:
    """The letter that the text after an indicator opens with, if it names one answer.

    Args:
        text: The rest of the indicator's line.
        letters: The question's choice letters.

    Returns:
        The letter, or None.
    """
    lead = _LEAD.match(text)
    rest = text[lead.end() :] if lead is not None else text
    if not rest or rest[0] not in letters:
        return None
    if len(rest) > 1 and (rest[1].isalnum() or rest[1] == "_"):
        return None
    if _MORE_LETTERS.match(rest, 1):
        return None
    return rest[0]


def parse_vmlu_answer(text: str, n_choices: int) -> tuple[str | None, str | None]:
    r"""VMLU's lenient answer: the choice letter of a final output, if one can be found.

    The current lenient parser (Inspect's math answer extraction: the last
    `\boxed{}`, then the text after the last answer marker, then the whole
    output and its last line), read for a choice letter, plus Vietnamese answer
    indicators. The first rule that finds one of the question's letters wins:

    1. `boxed`: the last `\boxed{}` names a letter (`\boxed{B}`, `\boxed{B.
       <the option's text>}`, `\boxed{\text{B}}`).
    2. `indicator`: the last answer indicator names a letter. Indicators are
       the current parser's `answer is` / `Answer:` / `final answer:` /
       `result:` and the Vietnamese indicators (`Đáp án: B`, `Vậy đáp án đúng
       là B`, `Kết luận: Phương án B`, `Chọn B`, `Phương án B là đáp án đúng
       nhất`; see `_VI_MARKER` and `_LETTER_FIRST`). After a Vietnamese
       indicator the letter must be on the same line. A letter followed by more
       letters (`A, C`, `A/B/C/D`, `A và C`) names no answer.
    3. `whole_output`: the whole output is one line naming a letter
       (`B`, `**B**`, `B.`, `B. <the option's text>`).
    4. `last_line`, then `first_line`: that line is a letter alone
       (`B`, `**B**`, `(B)`, `B.`).

    Only capital letters count (`Đáp án: b` names none), and only the
    question's own letters (`E` names none in a 4-choice question). The text is
    NFC-normalized first.

    Args:
        text: The final output (reasoning excluded).
        n_choices: The question's number of choices (3 to 5).

    Returns:
        The letter and the rule that found it, or (None, None) when the output
        has no parsable answer.
    """
    letters = VMLU_LETTERS[:n_choices]
    text = unicodedata.normalize("NFC", text)

    boxes = _boxed_candidates(text)
    if boxes:
        match = _ONE_LINE.match(_LATEX_WRAPPER.sub("", boxes[-1]))
        if match is not None and match.group(1) in letters:
            return match.group(1), "boxed"

    found: tuple[int, str] | None = None
    for marker in [*_ANSWER_MARKER.finditer(text), *_VI_MARKER.finditer(text)]:
        window = text[marker.end() : marker.end() + _AFTER_MARKER_CHARS]
        letter = _letter_after(window.split("\n", 1)[0], letters)
        if letter is not None and (found is None or marker.start() >= found[0]):
            found = (marker.start(), letter)
    for match in _LETTER_FIRST.finditer(text):
        if match.group(1) in letters and (found is None or match.start() >= found[0]):
            found = (match.start(), match.group(1))
    if found is not None:
        return found[1], "indicator"

    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) == 1:
        match = _ONE_LINE.match(lines[0])
        if match is not None and match.group(1) in letters:
            return match.group(1), "whole_output"
    if lines:
        for rule, line in (("last_line", lines[-1]), ("first_line", lines[0])):
            match = _LONE_LETTER.fullmatch(line)
            if match is not None and match.group(1) in letters:
                return match.group(1), rule
    return None, None


def vmlu_prompt(question: str, choices: list[str]) -> str:
    """A question's user message: the question, a blank line, then the choices, verbatim.

    The choices already start with their letters (`A. ...`), one per line.
    Nothing else is added: the format instruction is the system prompt's.

    Args:
        question: The question.
        choices: Its choices.

    Returns:
        The user message.
    """
    return question + "\n\n" + "\n".join(choices)


@scorer(metrics=score_metrics(("lenient",)))
def vmlu_lenient() -> Scorer:
    """VMLU accuracy (`vmlu_dev`, `vmlu_valid`): the lenient answer must be the gold letter.

    The answer is `parse_vmlu_answer` of the final output (reasoning excluded).
    `format_followed`: whether it found a letter (an output without one is
    wrong).
    """

    async def score(state: TaskState, target: Target) -> Score:
        letter, rule = parse_vmlu_answer(
            state.output.completion, state.metadata["n_choices"]
        )
        return Score(
            value={"lenient": float(letter is not None and letter == target.text)},
            answer=letter,
            metadata={"format_followed": letter is not None, "parsed_by": rule},
        )

    return score


@scorer(metrics=score_metrics(("parsed",)))
def vmlu_parse() -> Scorer:
    """VMLU's official test (`vmlu`): the lenient answer only, scored later on vmlu.ai.

    The answer is `parse_vmlu_answer` of the final output (reasoning excluded),
    None when the output has no parsable answer. `parsed` (1 when there is an
    answer) only feeds Inspect's own log: the suite reports no local score for
    `vmlu`.
    """

    async def score(state: TaskState, target: Target) -> Score:
        letter, rule = parse_vmlu_answer(
            state.output.completion, state.metadata["n_choices"]
        )
        return Score(
            value={"parsed": float(letter is not None)},
            answer=letter,
            metadata={"parsed_by": rule},
        )

    return score


def majority_vote(answers: list[str | None]) -> str | None:
    """The most frequent parsable answer of a problem's repeats.

    Repeats without a parsable answer (None) are left out of the vote. A tie
    goes to the tied letter given first (the lowest repeat).

    Args:
        answers: The problem's lenient answers, in repeat order.

    Returns:
        The winning letter, or None if no repeat has a parsable answer.
    """
    votes = Counter(answer for answer in answers if answer is not None)
    if not votes:
        return None
    top = max(votes.values())
    return next(a for a in answers if a is not None and votes[a] == top)


def _answer(sample: EvalSample) -> str | None:
    if sample.scores is None or len(sample.scores) != 1:
        raise ValueError(
            f"Sample {sample.id} (repeat {sample.epoch}) has no single score"
        )
    answer = next(iter(sample.scores.values())).answer
    return answer if isinstance(answer, str) else None


def vmlu_submission(problems: list[list[EvalSample]]) -> tuple[str, dict[str, Any]]:
    """The submission file for vmlu.ai: each question's majority-voted answer (maj@k).

    The format of the official instructions (GitHub `ZaloAI-Jaist/VMLU`, "How
    to submit"): a UTF-8 CSV with the header `id,answer`, then one `id,letter`
    line per question, in `test.jsonl` order. A question without any parsable
    answer gets an empty answer (`id,`), as the official code writes an
    unparsable one.

    Args:
        problems: The samples grouped by problem, in dataset order, each
            problem's samples in repeat order.

    Returns:
        The file's text, and `n_no_answer`: the questions left without an
        answer.
    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["id", "answer"])
    n_no_answer = 0
    for samples in problems:
        repeats = sorted(samples, key=lambda s: s.epoch)
        answer = majority_vote([_answer(s) for s in repeats])
        if answer is None:
            n_no_answer += 1
        writer.writerow([repeats[0].id, answer if answer is not None else ""])
    return out.getvalue(), {"n_no_answer": n_no_answer}


def _vmlu_task(name: str, spec: DataSpec, scored: bool, ctx: BuildContext) -> Task:
    rows = read_rows(spec, ctx)
    if len(rows) != N_QUESTIONS[spec]:
        raise ValueError(
            f"{spec.repo_id}/{spec.pattern}: expected {N_QUESTIONS[spec]} questions, "
            f"got {len(rows)}; prepare the files with "
            "examples/custom_eval/prepare_vmlu.py"
        )
    samples: list[Sample] = []
    for row in rows:
        choices = list(row["choices"])
        letters = VMLU_LETTERS[: len(choices)]
        if (
            len(choices) < 2
            or len(choices) > len(VMLU_LETTERS)
            or any(
                not choice.startswith(f"{letter}. ")
                for letter, choice in zip(letters, choices, strict=False)
            )
        ):
            raise ValueError(
                f"{spec.pattern}: question {row['id']}: expected 2 to 5 choices "
                f"starting 'A. ', 'B. ', ... in order, got {choices}"
            )
        if scored and row["answer"] not in letters:
            raise ValueError(
                f"{spec.pattern}: question {row['id']}: answer {row['answer']!r} "
                f"is not one of {list(letters)}"
            )
        samples.append(
            Sample(
                id=row["id"],
                input=vmlu_prompt(row["question"], choices),
                target=row["answer"] if scored else "",
                metadata={"n_choices": len(choices)},
            )
        )
    return Task(
        name=name,
        dataset=MemoryDataset(samples, name=name),
        scorer=vmlu_lenient() if scored else vmlu_parse(),
    )


def _vmlu_scored(name: str, spec: DataSpec) -> Benchmark:
    return Benchmark(
        name=name,
        data=(spec,),
        build=lambda ctx: _vmlu_task(name, spec, True, ctx),
        metrics=("lenient",),
        headline="lenient",
        headline_lenient="lenient",
        label="accuracy",
        instruction_level=False,
        has_format=True,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=None,
        table="accuracy",
    )


BENCHMARKS = [
    Benchmark(
        name="vmlu",
        data=(VMLU_TEST,),
        build=lambda ctx: _vmlu_task("vmlu", VMLU_TEST, False, ctx),
        metrics=(),
        headline=None,
        headline_lenient=None,
        label="maj@k, scored on vmlu.ai",
        instruction_level=False,
        has_format=False,
        judge=None,
        judge_no_thinking=False,
        aggregate=None,
        submission=vmlu_submission,
        table="accuracy",
    ),
    _vmlu_scored("vmlu_dev", VMLU_DEV),
    _vmlu_scored("vmlu_valid", VMLU_VALID),
]
"""VMLU (Vi-MQA v1.5, vmlu.ai), Vietnamese multiple choice: `vmlu` is the official
test (9,833 questions without answers; a majority-voted submission file, scored
on vmlu.ai), `vmlu_dev` (303) and `vmlu_valid` (744) are scored locally."""
