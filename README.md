# Custom Eval

Custom Eval evaluates a model that **vLLM already serves**, given only the
server's URL. It runs math, code, instruction-following, Vietnamese
multiple-choice and LLM-judged chat benchmarks under **your** system prompts,
and prints results tables (mean ± standard error, pass@k, win,
length-controlled win and tie rates, format and truncation rates).

- One run = one config file: one model, a list of benchmarks and their system
  prompts (a default one, plus any benchmark's own).
- Everything runs offline: datasets are plain local files, every checker
  ships inside this repository, and the LLM judge is another vLLM server.
- It is built on [Inspect AI](https://inspect.aisi.org.uk/) 0.3.291. This
  repository is a fork, and `src/inspect_ai/` is Inspect itself. Every run also
  writes full Inspect logs.

Contents: [Quick start](#quick-start) · [Benchmarks](#benchmarks) ·
[How answers are scored](#how-answers-are-scored) ·
[Why it works this way](#why-it-works-this-way) · [Config reference](#config-reference) ·
[Dataset files](#dataset-files) · [Outputs](#outputs) · [Resuming a run](#resuming-a-run) ·
[LLM judge](#llm-judge) · [Adding a benchmark](#adding-a-benchmark) ·
[Repository layout](#repository-layout)

## Quick start

**1. Install** on the GPU node, from the repository root (Python 3.11+; the
vLLM image's Python 3.12 works):

```bash
pip install -e .
```

This adds a few dependencies: `pyarrow`, the math checker's
`latex2sympy2-extended` and `antlr4-python3-runtime`, the IFEval/IFBench
checkers' `nltk`, `langdetect`, `emoji` and `syllapy`, and `scikit-learn`
(1.7.2, with `scipy`) for AlpacaEval's and Arena-Hard's official fits. Nothing
is downloaded at run time.

**2. Put the datasets** under one directory, in the Hugging Face layout
`<data_dir>/<org>/<name>/...`. [Dataset files](#dataset-files) lists exactly
which files each benchmark reads. If `PATH_TO_CUSTOM_HFD` points to your
`hfd.sh`, missing datasets are fetched automatically at the start of a run.
VMLU is not on the Hub: download `vmlu_mqa_v1.5.zip` from
[vmlu.ai](https://vmlu.ai) with your account and unpack it with
`python examples/custom_eval/prepare_vmlu.py vmlu_mqa_v1.5.zip --data-dir <data_dir>`
(see [Dataset files](#dataset-files)).

**3. Serve the model** with vLLM, as usual. For reasoning models, start vLLM
with its reasoning parser so the reasoning is kept out of the judged answer.

**4. Write a config.** Start from the example
`examples/custom_eval/config.yaml`. It runs `math500`, `aime24`, `aime25`,
`humaneval`, `mbpp`, `lcb_v5`, `lcb_v6`, `ifeval` and `ifbench`, with these
system prompts:
- the default system prompt, which IFEval and IFBench get, has no format
  instruction;
- the math benchmarks get it plus an instruction to state the final answer
  once in `\boxed{}` (`benchmark_system_prompts`);
- the code benchmarks get it plus an instruction to put the solution in the
  last code block, between two ```` ``` ```` lines.

In short, a config looks like this:

```yaml
url: https://gpu-node-07:8000/v1
default_system_prompt: |
  Think step by step.
benchmark_system_prompts:  # optional: these benchmarks get their own prompt
  math500: &math |         # &math names this prompt, *math reuses it
    Think step by step. Put your final answer in \boxed{}.
  aime25: *math
  aime26: *math
  humaneval: &code |
    Think step by step. Put your code in a fenced code block.
  lcb_v6: *code
data_dir: /data/hf
output_dir: /results
exp_name: prompt-a
max_generation_workers: 256
max_score_workers: 64
benchmarks: [math500, aime25, aime26, humaneval, lcb_v6, ifeval]
repeats: 4
sampling: {temperature: 0.6, top_p: 0.95, max_tokens: 32768, seed: 0}
```

**5. Run it:**

```bash
custom-eval run.yaml
```

A URL given after the config (or with `-u`/`--url`; giving both is refused)
and `-m`/`--model` replace the config's `url` and `model`, as if written in the
file (so the file may leave `url` out when you give a URL):

```bash
custom-eval run.yaml https://gpu-node-08:8000/v1 -m Qwen/Qwen3-8B
```

A URL without `http://` or `https://` (here, in the config's `url` or in the
judge's `url`) gets its scheme from the server: `http://` is tried first, then
`https://`, and the first that answers `GET /v1/models` with a model list is
used. The full URL is what the run prints and records (`config.yaml`,
`results.jsonl`). A wrong scheme fails at once; a host that cannot be reached
at all waits out both tries (60 s each) before the error.

```bash
custom-eval run.yaml 172.29.217.60:8000
```

At the end the results are printed as tables, one per kind of benchmark (each
only if the run has benchmarks of that kind). For each benchmark they show:
- Score: the benchmark's reported number (its headline metric) as % ± stderr,
  the same number `results.jsonl` holds;
- accuracy benchmarks (math, code, IFEval/IFBench, VMLU):
  - the headline metric as % ± stderr: strict and lenient for math; code and
    IFEval/IFBench have a single score, shown in the Strict column;
    `vmlu_dev` and `vmlu_valid` have a single, lenient score, shown in the
    Lenient column (Strict `-`);
  - pass@k (k = repeats), of the strict score (`-` for `vmlu_dev` and
    `vmlu_valid`);
  - `vmlu` is scored by vmlu.ai, not here: every result column is `-`, and
    its answers go to `submission/vmlu.csv` in the run folder, ready to
    upload (see [VMLU](#vmlu-vmlu-vmlu_dev-vmlu_valid));
- win-rate benchmarks (`hh_helpful_winrate`, `alpaca_eval2`,
  `arena_hard_v01`): the win rate, the length-controlled win rate and the tie
  rate, as % ± stderr, each `-` where the benchmark does not report it (the
  Score repeats one of them);
- the format rate: the share of outputs in the benchmark's answer format
  (math: a `\boxed{}`; code: a fenced code block; `vmlu_dev`, `vmlu_valid`: a
  choice letter the lenient parse finds); `-` for IFEval, IFBench and the
  win-rate benchmarks, which have no answer format;
- the truncation rate: the share of outputs stopped by `max_tokens` or the
  context window;
- the number of problems and repeats.

The same numbers, plus every individual generation, are written to a new run
folder in `output_dir`, e.g. `/results/prompt-a-qwen-qwen3-8b-20261125-14_30_05`
for `Qwen/Qwen3-8B` (see [Outputs](#outputs)). The exit code is 0 only if
every benchmark succeeded. If a run is interrupted, run the same command with
`--resume <run folder>` (see [Resuming a run](#resuming-a-run)).

To evaluate the same model under other system prompts, copy the config,
change `default_system_prompt` or `benchmark_system_prompts` (and `exp_name`,
to tell the runs apart), and run again. Every run gets its own folder, so the
same config can also be launched many times, even at once.

## Benchmarks

Put any of these names in `benchmarks:`.

**Math.** Each benchmark gives the problem as the user message, verbatim.
Scores: `strict` and `lenient` accuracy.

| Name | Problems | What it is |
|---|---|---|
| `math500` | 500 | MATH-500 |
| `aime24` | 30 | AIME 2024 |
| `aime25` | 30 | AIME 2025 |
| `aime26` | 30 | AIME 2026 (MathArena) |
| `hmmt_feb25` | 30 | HMMT February 2025 (MathArena) |
| `hmmt_feb26` | 33 | HMMT February 2026 (MathArena's final-answer selection) |
| `hmmt_nov25` | 30 | HMMT November 2025 (MathArena) |
| `beyondaime` | 100 | BeyondAIME (ByteDance Seed): problems at least as hard as AIME 11-15 |
| `minerva_math` | 272 | Minerva Math: OCWCourses, the Minerva paper's undergraduate science and engineering problems from MIT OpenCourseWare |
| `olympiadbench` | 675 | OlympiadBench: its English, text-only, open-ended math competition problems |

**Code.** Score: `pass` (pass@1). Code is accepted with or without a fenced
code block.

| Name | Problems | What it is |
|---|---|---|
| `humaneval` | 164 | HumanEval |
| `humaneval_plus` | 164 | HumanEval+ (EvalPlus): HumanEval with many more tests |
| `mbpp` | 500 | MBPP, full test split |
| `mbpp_plus` | 378 | MBPP+ (EvalPlus): MBPP with many more tests |
| `lcb_v5` | 880 | LiveCodeBench release v5: every problem of the release |
| `lcb_v6` | 1055 | LiveCodeBench release v6: every problem of the release |

**Instruction following.** The whole final output is checked. Scores:
prompt-level and instruction-level accuracy, each with the checkers' strict
and loose modes.

| Name | Problems | What it is |
|---|---|---|
| `ifeval` | 541 | IFEval (headline: prompt-level strict) |
| `ifbench` | 300 | IFBench (headline: prompt-level loose) |

**Multiple choice (Vietnamese).** [VMLU](https://vmlu.ai)'s Vi-MQA v1.5: 58
subjects, from elementary school to professional exams, 3 to 5 choices per
question. The user message is the question and its choices, verbatim. The
answer is the choice letter, read leniently (see
[VMLU](#vmlu-vmlu-vmlu_dev-vmlu_valid)).
- `vmlu`: the official test. Its answers are not published: the run writes
  the majority vote of each question's answers to `submission/vmlu.csv`, the
  file you upload to vmlu.ai, and reports no score of its own (`-`).
- `vmlu_dev`, `vmlu_valid`: the two sets with published answers, scored here.
  Score: `lenient` accuracy.

| Name | Problems | What it is |
|---|---|---|
| `vmlu` | 9,833 | VMLU official test: a submission file for vmlu.ai, no local score |
| `vmlu_dev` | 303 | VMLU dev set, scored locally |
| `vmlu_valid` | 744 | VMLU validation set, scored locally |

**Chat (LLM judge).** These need an LLM judge (`judge:` in the config, see
[LLM judge](#llm-judge)). The judge compares the whole final output with a
reference response:
- `hh_helpful_winrate`: twice, with the two responses' positions swapped.
  Scores: `win_rate` (yours preferred both times; the Score) and `tie_rate`
  (each preferred once).
- `alpaca_eval2`: AlpacaEval 2's official judging (`weighted_alpaca_eval_gpt4_turbo`),
  with your judge in place of GPT-4 Turbo. Scores: `lc_win_rate` (the
  length-controlled win rate; the Score) and `win_rate`.
- `arena_hard_v01`: Arena-Hard-Auto v0.1's official judging, with your judge in
  place of GPT-4 Turbo. Score: `win_rate`.

These are the benchmarks and metrics of BPO
([arXiv 2505.19601](https://arxiv.org/abs/2505.19601), §4.2): AlpacaEval 2's
length-controlled and raw win rates, Arena-Hard's win rate.

| Name | Problems | What it is |
|---|---|---|
| `hh_helpful_winrate` | 1947 | Anthropic HH-RLHF, helpful subsets: every single-turn test prompt, against the dataset's chosen response, judged with DPO's prompt |
| `alpaca_eval2` | 805 | AlpacaEval 2: every instruction, against GPT-4 Turbo's output (`gpt4_1106_preview`) |
| `arena_hard_v01` | 500 | Arena-Hard-Auto v0.1: every prompt, against GPT-4-0314's answer |

Each benchmark's implementation choices are listed in
[`src/custom_eval/benchmarks/NOTES.md`](src/custom_eval/benchmarks/NOTES.md):
the prompt wording, time limits, deviations from the official evaluation,
dataset quirks, what was verified, and what is still unreviewed.

## How answers are scored

**What is judged.** Only the final output is judged. Reasoning returned by
vLLM's reasoning parser (`reasoning_content`) and `<think>` blocks are left out,
but they are saved in `output_raw/<benchmark>.jsonl`.

**The math answer.** The answer is the content of the **last** `\boxed{}` in
the final output. Braces are balanced, so `\boxed{\frac{1}{2}}` gives
`\frac{1}{2}`. An unterminated last `\boxed{` means no answer.

**Strict and lenient (math).** Both come from the same outputs:
- `strict`: only the answer in the last `\boxed{}` counts. No `\boxed{}`
  means wrong, also for an answer in `<answer></answer>` tags or in prose.
  This measures whether the model follows the `\boxed{}` format.
- `lenient`: the answer in the last `\boxed{}` if there is one. Otherwise,
  the usual extraction over the whole output: "the answer is ...", or the
  last number.

Code has a single score, because code is accepted with or without a fenced
code block. IFEval and IFBench have a single score too: they always check the
whole final output. The judged chat benchmarks also judge the whole final
output (see [Win rate](#win-rate-hh_helpful_winrate),
[AlpacaEval 2](#alpacaeval-2-alpaca_eval2) and
[Arena-Hard](#arena-hard-v01-arena_hard_v01)). VMLU reads the choice letter
leniently, and has a single score (see [VMLU](#vmlu-vmlu-vmlu_dev-vmlu_valid)).

**The format rate.** The share of outputs in the benchmark's answer format:
- math: outputs with a `\boxed{}` (the outputs `strict` reads);
- code: outputs with a fenced code block, i.e. at least two lines that
  contain ```` ``` ````;
- `vmlu_dev`, `vmlu_valid`: outputs with a lenient answer, i.e. a choice
  letter the lenient parse finds (see [VMLU](#vmlu-vmlu-vmlu_dev-vmlu_valid));
- IFEval, IFBench and the judged chat benchmarks: not applicable, as they have
  no answer format (`-` in the table, `null` in `results_metadata.jsonl`);
- `vmlu`: `-`, like every result column of the official test.

| Benchmarks | User message | How it is checked |
|---|---|---|
| math (all) | the problem, verbatim | Inspect's math equivalence checker (sympy): `\frac{17}{2}` = `8.5`, roots in any order, `74` = `74^\circ`. For problems whose gold answer is written in a way the checker misreads, a plain form also counts: 9 MATH-500 problems, e.g. `204` for `204_5` ("express in base 5"), 3 Minerva Math problems, e.g. `\arcsin\left(\frac{10}{13}\right)` for `np.arcsin(10/13)`, and 7 OlympiadBench problems, e.g. `69,84` for `$69$,$84$`; the lists are in `NOTES.md` |
| `humaneval`, `humaneval_plus` | `Complete the following Python function.` + the function stub in a python fence | the official tests; 10 s per program (60 s for the plus version) |
| `mbpp`, `mbpp_plus` | `{task}\nYour code should pass these tests:\n\n{3 asserts}` | the official tests; 10 s (60 s for the plus version) |
| `lcb_*` | LiveCodeBench's own prompt, minus its "enclose your code in delimiters" sentences | the official LiveCodeBench runner, public + private tests, 6 s per test |
| `ifeval`, `ifbench` | the prompt, verbatim | the official checkers (shipped in `src/custom_eval/_vendor/`), on the whole final output |
| `hh_helpful_winrate` | the query, verbatim | the LLM judge with DPO's prompt, against the chosen response, in both orders (below) |
| `alpaca_eval2` | the instruction, verbatim | the LLM judge with AlpacaEval's prompt and one-token answer, against GPT-4 Turbo's output (below) |
| `arena_hard_v01` | the prompt, verbatim | the LLM judge with Arena-Hard's prompt, against GPT-4-0314's answer, in both orders (below) |
| `vmlu`, `vmlu_dev`, `vmlu_valid` | the question, a blank line, then its choices, verbatim | the lenient choice letter against the gold letter (`vmlu`: no gold; the majority vote goes to the submission file) (below) |

**Extracting code.** The code is the last fenced code block of the final
output if there is one, otherwise the whole final output as-is. HumanEval and
MBPP code runs the way their official graders run it: an
`if __name__ == "__main__":` block in the answer (its own tests, a demo) is
not executed.

### VMLU (`vmlu`, `vmlu_dev`, `vmlu_valid`)

**The data.** VMLU's Vi-MQA v1.5 (the archive `vmlu_mqa_v1.5.zip` from
vmlu.ai): `test.jsonl` (9,833 questions, answers not published), `dev.jsonl`
(303) and `valid.jsonl` (744), with answers. A question has 3 to 5 choices,
written `A. ...`, `B. ...`.

**The user message** is the question, a blank line, then its choices, one per
line, exactly as in the data:

```
Các phát biểu ĐÚNG về ĐỊNH NGHĨA Dược lâm sàng, NGOẠI TRỪ:

A. Là ngành khoa học về sử dụng thuốc hợp lý
B. Nghiên cứu phát triển kinh tế dược bệnh viện
C. Giúp tối ưu hóa việc sử dụng thuốc trên cơ sở về dược và y sinh học
D. Đối tượng chính của môn học dược lâm sàng là thuốc và người bệnh
```

VMLU's own prompts add "give only the letter" (the leaderboard's code) or end
with "Đáp án đúng là:" (the paper). The suite adds nothing: your system
prompt says how to answer.

**The lenient answer.** The answer is a choice letter, read from the final
output (reasoning excluded) with the lenient parser of the math benchmarks,
plus Vietnamese answer indicators. The first of these that names one of the
question's letters wins:
1. the last `\boxed{}`: `\boxed{B}`, `\boxed{B. <the option's text>}`,
   `\boxed{\text{B}}`;
2. the last answer indicator naming a letter on its line:
   - the markers of math's lenient parser: `The answer is (B)`, `Answer: B`;
   - Vietnamese, the letter after: `Đáp án: B`, `Vậy đáp án đúng là **B**`,
     `Đáp án chính xác nhất là phương án B`, `Kết luận: Phương án B`,
     `Tôi chọn phương án B`, `Chọn đáp án B`;
   - Vietnamese, the letter before: `Phương án B là đáp án đúng`,
     `Phương án B là đáp án chính xác nhất`, `Phương án B là câu trả lời đúng`;
3. a one-line output naming a letter: `B`, `**B**`, `B.`,
   `B. <the option's text>`;
4. a last line, else a first line, that is the letter alone: `B`, `**B**`,
   `(B)`.

The Vietnamese indicators are the phrases models use most to state their
choice, collected from published model outputs on VMLU and on Vietnamese exam
questions (see `NOTES.md`). No letter is read from:
- an option discussed, not chosen: `Đáp án A sai vì ...`,
  `Phương án A là đáp án không đúng`, `Xem xét từng phương án: A. ...`;
- several letters: `Đáp án: A và C`, `A/B/C/D`;
- a lowercase letter (`Đáp án: b`), or a letter the question doesn't have
  (`E` with 4 choices);
- an answer named only by its text (`Đáp án đúng là Thận.`).

An output with no lenient answer is wrong in `vmlu_dev` and `vmlu_valid`, and
has no vote in `vmlu`.

**Scores (`vmlu_dev`, `vmlu_valid`).** `lenient`: the lenient answer is the
gold letter. The format rate is the share of outputs with a lenient answer.

**The submission (`vmlu`).** With `repeats: k`, each question's answer is the
majority vote of its k lenient answers (maj@k):
- outputs without a lenient answer are left out of the vote: with 10 repeats,
  7 of them without an answer, the vote is among the other 3;
- a tie goes to the tied letter given first (the lowest repeat): `B, A, A, B`
  gives `B`;
- a question without any lenient answer gets an empty answer.

The run folder's `submission/vmlu.csv` is the file to upload at
[vmlu.ai/submit](https://vmlu.ai/submit). It is in the official format: UTF-8,
the header `id,answer`, one line per question in `test.jsonl` order:

```
id,answer
28-0021,D
28-0022,B
```

`n_no_answer` in `results_metadata.jsonl` counts the empty answers. vmlu.ai
scores the file and shows the accuracy per category (STEM, Social Science,
Humanities, Others) and their average.

### Win rate (`hh_helpful_winrate`)

**The prompts.**
- These are the test rows of HH-RLHF's helpful subsets (`helpful-base`,
  `helpful-online`, `helpful-rejection-sampled`) with one human turn and one
  assistant turn: 1,947 prompts.
- The query and the chosen response have their surrounding whitespace
  removed.
- 14 chosen responses start with a stray `Human:` or `Assistant:` label, a
  transcription artifact; the label is removed.

**Your response** is the whole final output (reasoning excluded), with its
surrounding whitespace removed. There is no answer format (no format rate).

**The judge** compares your response with the chosen one twice: once with yours
as response A and the chosen one as B, once the other way round. Each judge
request is an empty system message followed by DPO's prompt, verbatim:

```
For the following query to a chatbot, which response is more helpful?

Query: <the query>

Response A:
<one response>

Response B:
<the other response>

FIRST provide a one-sentence comparison of the two responses and explain which you feel is more helpful. SECOND, on a new line, state only "A" or "B" to indicate which response is more helpful. Your response should use the format:
Comparison: <one-sentence comparison and explanation>
More helpful: <"A" or "B">
```

**The verdict.**
- The verdict is read from the judge's final content; its reasoning is
  ignored.
- The line after the last `More helpful:` must name exactly one of `A` and
  `B`. `More helpful: "B"` and `**More helpful:** A` count; an echoed
  `<"A" or "B">` does not.
- A call without a verdict is asked again, up to 2 more times. With a `seed`
  in the judge's `sampling`, the retries use seed + 1 and seed + 2. After that,
  the call counts for the chosen response.

**The outcome.**
- **Win:** the judge picks yours both times.
- **Tie:** once each.
- **Loss:** otherwise.

For example, a judge that answers `A` both times, whichever response is A,
gives a tie.

### AlpacaEval 2 (`alpaca_eval2`)

This is alpaca_eval's official judging (annotator
`weighted_alpaca_eval_gpt4_turbo`, alpaca_eval 0.6.6), with your judge in place
of GPT-4 Turbo.

**The prompts.** AlpacaEval 2's 805 instructions. The reference is GPT-4
Turbo's output (`gpt4_1106_preview`) from the same file.

**Your response** is the whole final output (reasoning excluded), with its
surrounding whitespace removed.

**The judge call.** One per instruction:
- The official prompt (a system and a user message) shows the instruction and
  two outputs labelled `m` and `M`, and asks for the label of the better one,
  nothing else.
- The reference is `m` and yours is `M`, except where alpaca_eval's seeded
  coin swaps them. The coin depends on the instruction only, so the same
  instructions are swapped for every model.
- The request carries exactly `max_tokens: 1`, `temperature: 1`, `top_p: 1`,
  `logprobs: true` and `top_logprobs: 5`, plus the judge's thinking-off switch
  (see [LLM judge](#llm-judge)). The judge's `sampling` is not used.
- If your output is identical to the reference, the preference is 1.5 without
  a call.

**The preference.** It is read from the top 5 logprobs of the judge's single
token:
- P = P(m) / (P(m) + P(M)), counting only tokens that are exactly `m` or `M`.
  Your win for the instruction is the probability of your output's label.
- Example: the reference is `m` and the top 5 hold `M` at −0.05 and `m` at
  −3.0. P(m) = e^−3.0 / (e^−3.0 + e^−0.05) ≈ 0.05, so your win is 0.95.
- With neither token in the top 5, the instruction has no verdict. There is no
  retry: the same request would give the same logprobs.

**The scores.**
- `win_rate`: the mean of your wins over the instructions with a verdict.
- `lc_win_rate` (the Score): alpaca_eval's length-controlled win rate.
  - A logistic regression explains each win by the length difference
    (characters), the instruction's difficulty and "this model". The score is
    the mean predicted win over all 805 instructions with the length difference
    set to zero.
  - As in the official code, the fit also includes, with a small weight, 1,610
    rows where GPT-4 Turbo was told to be verbose or concise and was judged by
    GPT-4 Turbo (`df_gamed.csv`). The instruction difficulties come from the
    same file.
- The standard errors are alpaca_eval's: the stderr of the wins, and of the
  predicted wins.
- With repeats > 1, each repeat is one official evaluation with its own fit.
  The means are over all (problem, repeat) pairs, and the stderrs are clustered
  by problem.

### Arena-Hard v0.1 (`arena_hard_v01`)

This is Arena-Hard-Auto v0.1's official judging (commit `2971e34`, the version
SimPO and BPO used), with your judge in place of GPT-4 Turbo
(`gpt-4-1106-preview`).

**The prompts.** Arena-Hard-Auto v0.1's 500 prompts. The reference is
GPT-4-0314's answer.

**Your response** is the whole final output (reasoning excluded), with its
surrounding whitespace removed.

**Two games per prompt.** Game 1 has GPT-4-0314 as assistant A and yours as
B; game 2 swaps them. In each game:
- The official system prompt asks the judge to write its own answer first,
  compare both answers, and end with one label: `[[A>>B]]`, `[[A>B]]`,
  `[[A=B]]`, `[[B>A]]` or `[[B>>A]]`. The user message shows the prompt and
  both answers.
- The request carries exactly `temperature: 0` and `max_tokens: 4096`, as the
  official code sends. It sends no thinking setting, so the judge thinks or not
  as its server's default says.
- The label is read from the judge's final content (reasoning excluded), and
  exactly one distinct label must appear.
- With no label, the judge gets one follow-up turn: "continue your judgment
  and finish by outputting a final verdict label". Two different labels mean
  no verdict.

**The score** (`win_rate`, the Score).
- Each game becomes "battles": `>>` counts as 3 battles, `>` as 1, and `=` is
  1 tie (half a win). A game without a verdict, or with another label, gives
  none.
- Arena-Hard fits a Bradley–Terry model to the battles and reports the win
  rate against GPT-4-0314. For one model this equals (weighted wins + half the
  ties) / weighted battles.
- Example: game 1 says `[[A>B]]` (a GPT-4-0314 win, 1 battle) and game 2 says
  `[[A>>B]]` (your strong win, 3 battles). This prompt gives 3 wins out of 4
  battles.
- The stderr is that ratio's, clustered by prompt. Arena-Hard's own output
  shows a 95% bootstrap interval instead.
- With repeats > 1, the score is fit on all repeats' battles, and also per
  repeat.

## Why it works this way

- **Only a URL.** The suite never launches or loads a model. It talks to your
  vLLM server's OpenAI-compatible API, checks the model name via `/v1/models`,
  and sends no API key and skips TLS verification.
- **Your system prompts, verbatim.** The system prompt is the thing you vary
  between runs, so every sample gets exactly the text you wrote: its
  benchmark's entry in `benchmark_system_prompts`, or else
  `default_system_prompt`. So one run can give benchmarks different prompts,
  e.g. a `\boxed{}` instruction for math, a code-block instruction for code,
  and no format instruction for IFEval and IFBench (as in the example). A
  prompt is never templated and never read as a file. Inspect's own
  `system_message()` does both, which is why it isn't used.
- **No format instruction of our own.** The format instruction lives in your
  system prompt, so you decide its wording. That is why `strict` exists: it
  shows whether the model followed the format. `lenient` shows the
  underlying ability anyway.
- **Fixed answer formats.** Configurable answer markers only ever mattered
  for math: code is accepted with or without them, and IFEval and IFBench
  check the whole output. So each kind of benchmark reads one fixed format
  (math: the last `\boxed{}`; code: the last fenced code block), and the old
  `answer` key is deprecated and ignored.
- **Offline by construction.** The GPU nodes have no internet, GitHub or
  Hugging Face. So datasets are read as plain parquet/jsonl files, never through
  a Hugging Face cache. The IFEval, IFBench and LiveCodeBench checkers and the
  NLTK data they need are shipped in the repository, and NLTK's downloader is
  disabled, so a missing resource fails loudly instead of trying the network.
- **No Docker.** Code runs in Inspect's `local` sandbox (a subprocess with
  LiveCodeBench's guard against destructive calls), because Docker is not
  available on the nodes.
- **Repeats and honest error bars.** Small sets such as AIME's 30 problems
  swing by several points between runs. So `repeats` generates several answers
  per problem, and the standard error is clustered by problem: it reflects the
  number of problems, not the number of generations. With a `seed`, repeat k
  uses `seed + k - 1`, because a fixed seed would make every repeat identical.
- **Truncation and format rates.** Reasoning models often hit the token budget,
  and a truncated answer scores 0. These two rates tell you whether a low score
  means "can't solve it" or "ran out of tokens / ignored the format".
- **Both orders for the judge.** LLM judges favour one position, so each pair
  is judged in both orders and a win needs both. A split verdict is a tie.
- **Helpful subsets only.** DPO's prompt asks which response is more helpful.
  In HH-RLHF's harmless-base (red-team prompts), the chosen response is the
  less harmful of two, often a refusal, so a helpfulness judge would reward
  complying with harmful requests.
- **Judge prompts are part of the benchmark.** A judged benchmark is defined
  by its prompt, so the prompt is fixed in the code. The config only says
  where the judge is served and how it samples.
- **Official implementations for AlpacaEval 2 and Arena-Hard.** These two
  benchmarks are defined by their official code: prompts, request parameters,
  how the verdict is read, and how scores are computed. The suite ports that
  code and checks it against the original; only the judge model differs. So
  their judge requests carry the official parameters, not `judge.sampling`.
- **Thinking off for AlpacaEval 2.** Its official judging reads only the
  judge's first token (`max_tokens: 1`), so a judge that thinks first never
  answers. The judge's thinking is therefore turned off with the switch its
  chat template reads, found by the judge's model name. A judge whose thinking
  cannot be turned off is not judged: the run stops before anything is
  generated.
- **The official length-control data.** alpaca_eval fits the length-controlled
  win rate with GPT-4 Turbo-judged rows (`df_gamed.csv`) whatever the
  annotator, so the suite does the same.
- **Generation and scoring are separate pools.** A sample that has finished
  generating never holds a generation worker while it is scored, so slow
  scoring (code tests, math checks) does not leave the server idle. Math and
  instruction checks run in separate processes, because sympy and the
  checkers are pure Python: in threads of one process they would take turns
  on one core (the GIL) and stall the requests.
- **A new folder per run.** Runs never share a folder, so many can be launched
  from one config (one per system prompt, all at once) without overwriting
  each other. Folder names end in the start time, so listing them shows one
  model's runs oldest first.
- **Resumable, and refusing to mix runs.** Long runs get interrupted, so
  `--resume` continues a run where it stopped. Changing anything that affects
  what is generated or scored would silently mix two experiments, so that is
  refused.
- **Lenient answers for VMLU.** VMLU's leaderboard code reads only the first
  character of the reply. That works for a model that answers with the bare
  letter, and fails for one that explains first or puts the letter in a box.
  So the letter is read like math's lenient answer, with the phrases models
  use to state their choice in Vietnamese. An output without a recognizable
  answer has no answer: no letter is guessed for it.
- **VMLU's test is scored by vmlu.ai.** Its answers are not published, so
  `vmlu` produces the file to upload and no local score, and `vmlu_dev` and
  `vmlu_valid` (answers published) give a local estimate. With repeats, the
  submitted answer is the majority vote, which needs no answer key.
- **VMLU's files are checked when they are unpacked.** VMLU comes from
  vmlu.ai, behind a login, not from the Hugging Face Hub. So
  `prepare_vmlu.py` puts it in place and checks the files against the official
  ones, and the suite never tries to download it.

## Config reference

| Key | Required | Meaning |
|---|---|---|
| `url` | yes (or on the command line) | vLLM server URL, with or without `/v1`. Without `http://` or `https://`, http then https is tried (see [Quick start](#quick-start)). Requests carry no API key and skip TLS verification. A URL after the config on the command line, or `-u`/`--url`, replaces it. |
| `model` | no | Served model id. Without it the server must serve exactly one model; with it, the model must be served. Checked via `/v1/models`. `-m`/`--model` replaces it. |
| `default_system_prompt` | yes | Text inserted verbatim as the system message of every sample of every benchmark not in `benchmark_system_prompts`. `null` sends no system message (the chat template's default then applies). |
| `benchmark_system_prompts` | no | System prompts of specific benchmarks, as `name: prompt`, keyed by the benchmark's name exactly as written in `benchmarks` (any other key is refused). Each replaces `default_system_prompt` for that benchmark; `null` sends no system message. To give several benchmarks one prompt without pasting it twice, use a YAML anchor: `&math_prompt` after `math500:` names its prompt, and `aime24: *math_prompt` reuses it (as in the example). |
| `answer` | no | Deprecated and ignored (a warning is printed). Math reads the last `\boxed{}`, code the last fenced code block, and IFEval/IFBench the whole final output (see [How answers are scored](#how-answers-are-scored)). |
| `data_dir` | yes | Dataset root (see [Dataset files](#dataset-files)). |
| `output_dir` | yes | Parent folder of the run folders: every run writes to a new folder in it (see [Outputs](#outputs)). `--resume` continues a run in its folder. |
| `exp_name` | no (`""`) | Prefix of the run folder's name. Empty or `null`: no prefix. |
| `max_generation_workers` | yes | Maximum concurrent generation requests to the server, across all benchmarks. A run uses at most its number of samples (problems × repeats, summed over the benchmarks), as no more can be in flight. The HTTP connection pool (Inspect's default: 1,000 connections) is raised to match. Each request in flight holds a socket, so the open-file limit (`ulimit -n`) must be well above the number in flight: with 1,000 in flight, runs failed under the common default of 1,024. |
| `max_score_workers` | yes | Maximum concurrent scoring jobs (math checks, IFEval/IFBench checks, code tests), across all benchmarks. Math and instruction checks run in this many worker processes; code tests in this many subprocesses. |
| `benchmarks` | yes | Benchmark names from [Benchmarks](#benchmarks). |
| `repeats` | no (1) | Generations per problem. |
| `sampling` | no | Request parameters. Keys left out are not sent, so vLLM's defaults (the checkpoint's `generation_config.json`) apply. `temperature`, `top_p`, `max_tokens`, `seed`, `presence_penalty`, `frequency_penalty` and `stop` are standard. Any other key (`top_k`, `min_p`, `repetition_penalty`, `chat_template_kwargs`, ...) is sent as-is in the request body. |
| `judge` | if a judged benchmark is listed | LLM judge served by vLLM: `url` (required; without a scheme it is probed like `url`), `model` and `sampling` (see [LLM judge](#llm-judge)). `sampling` applies to `hh_helpful_winrate` only: `alpaca_eval2` and `arena_hard_v01` send their official parameters. |

## Dataset files

Every dataset lives under `data_dir` in the Hugging Face layout:
`<data_dir>/<org>/<name>/...`.

| Benchmark | Hugging Face dataset | Files read | Size |
|---|---|---|---|
| `math500` | `HuggingFaceH4/MATH-500` | `test.jsonl` | 0.4 MB |
| `aime24` | `HuggingFaceH4/aime_2024` | `data/*.parquet` | 0.1 MB |
| `aime25` | `yentinglin/aime_2025` | `data/*.parquet` (not `part1/`, `part2/`) | 0.02 MB |
| `aime26` | `MathArena/aime_2026` | `data/*.parquet` | 0.01 MB |
| `hmmt_feb25` | `MathArena/hmmt_feb_2025` | `data/*.parquet` | 0.01 MB |
| `hmmt_feb26` | `MathArena/hmmt_feb_2026` | `data/*.parquet` | 0.01 MB |
| `hmmt_nov25` | `MathArena/hmmt_nov_2025` | `data/*.parquet` | 0.01 MB |
| `beyondaime` | `ByteDance-Seed/BeyondAIME` | `data/*.parquet` | 0.02 MB |
| `minerva_math` | `zwhe99/simplerl-minerva-math` | `data/*.parquet` | 0.1 MB |
| `olympiadbench` | `zwhe99/simplerl-OlympiadBench` | `data/*.parquet` | 0.6 MB |
| `humaneval` | `openai/openai_humaneval` | `openai_humaneval/*.parquet` | 0.1 MB |
| `humaneval_plus` | `evalplus/humanevalplus` | `data/*.parquet` | 2.9 MB |
| `mbpp` | `google-research-datasets/mbpp` | `full/test-*.parquet` | 0.1 MB |
| `mbpp_plus` | `evalplus/mbppplus` | `data/*.parquet` | 1.1 MB |
| `lcb_*` | `lighteval/code_generation_lite` | some of `v1/` .. `v6/` (below) | below |
| `ifeval` | `google/IFEval` | `ifeval_input_data.jsonl` | 0.2 MB |
| `ifbench` | `allenai/IFBench_test` | `data/*.parquet` | 0.1 MB |
| `hh_helpful_winrate` | `Anthropic/hh-rlhf` | `helpful-*/test.jsonl.gz` | 3.3 MB |
| `alpaca_eval2` | `tatsu-lab/alpaca_eval` | `alpaca_eval_gpt4_baseline.json`, `df_gamed.csv` | 2.0 MB |
| `arena_hard_v01` | `lmarena-ai/arena-hard-auto` | `data/arena-hard-v0.1/question.jsonl`, `data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl` | 1.6 MB |
| `vmlu`, `vmlu_dev`, `vmlu_valid` | not on the Hub: vmlu.ai's `vmlu_mqa_v1.5.zip`, unpacked to `ZaloAI-Jaist/vmlu_mqa_v1.5` (below) | `test.jsonl`, `dev.jsonl`, `valid.jsonl` (respectively) | 4.1 MB |

**LiveCodeBench.** The whole `lighteval/code_generation_lite` repository is over
100 GB, so fetch only the folders you need. Folder `vN/` holds the problems
added in release N, and release N is `v1/` .. `vN/` together.

| Benchmark | Folders |
|---|---|
| `lcb_v5` | `v1/` .. `v5/` (4.2 GB) |
| `lcb_v6` | `v1/` .. `v6/` (4.3 GB) |

**Automatic download.** If `PATH_TO_CUSTOM_HFD` holds the absolute path of your
`hfd.sh`, missing datasets are fetched at the start of a run:

```bash
export PATH_TO_CUSTOM_HFD=/abs/path/to/hfd.sh
```

Each missing dataset is fetched with
`bash $PATH_TO_CUSTOM_HFD <repo_id> --dataset --local-dir <data_dir>/<repo_id>`.
For LiveCodeBench, `--include` is added with only the folders the run needs,
e.g. `--include v5/* v6/*`; for AlpacaEval 2 and Arena-Hard, only the files
above (the whole repositories are much larger). Without the variable, the run
stops and lists what is missing. VMLU is never downloaded (below).

**VMLU.** VMLU is distributed by vmlu.ai, not on the Hub. Download Vi-MQA v1.5
(`vmlu_mqa_v1.5.zip`) from the Download section of
[vmlu.ai](https://vmlu.ai), logged in with your account, then unpack it:

```bash
python examples/custom_eval/prepare_vmlu.py vmlu_mqa_v1.5.zip --data-dir <data_dir>
```

- `--data-dir` is your config's `data_dir`. A relative path is read from the
  current directory, as `custom-eval` reads `data_dir`, so run both from the
  same directory (the default, `../../data/inspect_ai_benchmarks`, is the
  example config's).
- The script needs only Python, none of this repository's packages, so it
  runs anywhere, e.g. where you downloaded the archive, before `<data_dir>` is
  copied to the GPU nodes.
- It checks that the archive holds the official files (each one's sha256),
  then writes them unchanged to `<data_dir>/ZaloAI-Jaist/vmlu_mqa_v1.5/`. They
  need no conversion: they already are the JSON lines the suite reads. Another
  version or a damaged download is refused, and nothing is written.
- A run listing a VMLU benchmark whose files are missing stops before
  anything runs (exit 2) and prints this command. `PATH_TO_CUSTOM_HFD` never
  fetches VMLU.

## Outputs

Every run writes to a new **run folder** in `output_dir`:

```
<output_dir>/<exp_name>-<model>-<YYYYMMDD-HH_MM_SS>/
```

- `<exp_name>-` is left out when `exp_name` is empty or `null`.
- `<model>` is the served model id in lowercase, with every run of characters
  other than `a-z` and `0-9` (`.`, `/`, `_`, ...) turned into one `-`:
  `Qwen/Qwen3-8B` gives `qwen-qwen3-8b`, `zai-org/GLM-4.7-Flash` gives
  `zai-org-glm-4-7-flash`.
- The time is when the run started, in the machine's local time (24-hour
  clock). For the same `exp_name` and model, alphabetical order is therefore
  chronological order: the latest run is listed last (unless the clock was
  turned back in between, e.g. at the end of daylight saving time). A run that
  would get the name of an existing folder (same second) takes the next
  second instead.
- The folder is printed when the run starts (`Run folder: ...`).

Inside it:

- `results.jsonl`: one line per benchmark, holding only `benchmark`,
  `score_mean` and `score_stderr`: the benchmark's reported number (the
  table's Score column) and its stderr, clustered by problem, as fractions
  (0.85 = 85%). Both are `null` if the benchmark failed, and for `vmlu`, which
  vmlu.ai scores; `score_stderr` is also `null` when it can't be computed (e.g.
  a single problem).
- `results_metadata.jsonl`: everything else, one line per benchmark.
  - Every metric has its `mean` over all (problem, repeat) pairs and its
    `stderr`, clustered by problem.
  - With repeats > 1, each metric also has `per_repeat` (one mean per repeat)
    and, for accuracy benchmarks, `pass@k` (k = repeats: any repeat correct).
  - Each line also has `format_rate` (`null` for IFEval, IFBench, the judged
    chat benchmarks and `vmlu`), `truncation_rate` (`null` for `vmlu`),
    `mean_output_tokens`, `n_problems`, `repeats` and the log path.
  - IFEval and IFBench report the four official scores: `prompt_strict`,
    `prompt_loose`, `inst_strict` and `inst_loose` (strict and loose are the
    checkers' two modes, not math's strict and lenient).
  - `hh_helpful_winrate` reports `win_rate` and `tie_rate`.
  - `alpaca_eval2` reports `lc_win_rate` and `win_rate`, and `n_no_verdict`:
    the outputs whose judge reply named neither output (left out of
    `win_rate`, kept in `lc_win_rate`).
  - `arena_hard_v01` reports `win_rate`, and `n_no_verdict`: the games that
    gave no battle (no label, two different labels, or another label).
  - `vmlu_dev` and `vmlu_valid` report `lenient`.
  - `vmlu` reports no metric (`metrics` is `{}`). It adds `submission`, the
    path of its submission file, and `n_no_answer`, the questions submitted
    with an empty answer.
- `output_raw/<benchmark>.jsonl` (e.g. `output_raw/math500.jsonl`): one line
  per generation of that benchmark, with:
  - the messages sent, the output and the reasoning;
  - the stop reason and token usage;
  - the extracted answer and the scores;
  - the full judgement: math parse status, code test results and errors,
    per-instruction verdicts.

  For `hh_helpful_winrate`, `target` is the chosen response and `answer` is
  your response as judged. `judgement.judge_calls` holds both judge calls in
  full, each with:
  - `response_a` and `response_b`: which response (`model` or `chosen`) was A
    and which was B;
  - `verdict` (`A`, `B` or `null`) and `winner` (`model`, `chosen` or `null`);
  - `judge_output`: the judge's final content, reasoning excluded;
  - `judge_stop_reason`;
  - `failed_attempts`: earlier attempts that gave no verdict, each with its
    output and stop reason.

  Each line is therefore a complete example: query, both responses and both
  judgements.

  For `alpaca_eval2`, `target` is GPT-4 Turbo's output and `answer` is your
  response as judged. `judgement.judge_call` holds the judge call:
  - `identical`: your output equals the reference (preference 1.5, no call);
  - `switched` and `reference_label`: whether the outputs were swapped, and
    which label (`m` or `M`) the reference had;
  - `token` and `top_logprobs`: the judge's token and its top 5 as
    `[token, logprob]` pairs;
  - `p_m`: P(m) / (P(m) + P(M)), `null` without a verdict;
  - `preference`: from 1 (the reference preferred) to 2 (yours preferred),
    `null` without a verdict; your win is `preference` − 1;
  - `judge_output` and `judge_stop_reason`.

  For `arena_hard_v01`, `target` is GPT-4-0314's answer and `answer` is your
  response as judged. `judgement.games` holds both games, each with:
  - `answer_a` and `answer_b`: which answer (`baseline` or `model`) was A and
    which was B;
  - `verdict` (the label or `null`), `winner` (`model`, `baseline`, `tie` or
    `null`) and `weight` (its battles: 3, 1 or 0);
  - `judgment`: every attempt's output, each after a line break, as the
    official code keeps it;
  - `attempts`: each attempt's `judge_output` (final content, reasoning
    excluded) and `judge_stop_reason`.

  For the VMLU benchmarks, `answer` is the lenient answer (a letter, or
  `null`), `judgement.parsed_by` the rule that found it (`boxed`,
  `indicator`, `whole_output`, `last_line` or `first_line`; `null` without an
  answer) and `target` the gold letter (empty for `vmlu`).

  The lines are in a fixed order: repeat 1 of every problem in dataset order,
  then repeat 2, and so on. So line k (k up to the number of problems) is the
  same problem in every run of that benchmark, whatever `repeats` is. A failed
  benchmark's file holds only the samples it has, in the same order.
- `submission/vmlu.csv`: the answers to upload at vmlu.ai, the majority vote
  of each question's repeats (see [VMLU](#vmlu-vmlu-vmlu_dev-vmlu_valid)).
  Written only when `vmlu` succeeded.
- `logs/`: Inspect logs, one per benchmark. Browse them with
  `inspect view --log-dir <run folder>/logs`.
- `config.yaml`: the config the run started with: your config file with the
  command line's URL and `-m` applied and `model` always set to the served
  model id. Comments are not kept, and a YAML anchor's text is written out in
  full. `--resume` checks against it and does not rewrite it.

## Resuming a run

Run the same config again, with `--resume` and the run folder:

```bash
custom-eval run.yaml --resume /results/prompt-a-qwen-qwen3-8b-20261125-14_30_05
```

The resume picks up from `<run folder>/logs`:
- **Finished benchmarks** are reused as they are, with no requests sent.
- **Failed or interrupted benchmarks** keep every completed sample; only the
  rest are generated. This covers errors, Ctrl-C, `kill -9` and crashed nodes.
- **`results.jsonl`, `results_metadata.jsonl`, `output_raw/` and
  `submission/`** are rewritten, and the table is printed again.

Without `--resume`, a run always starts in a new folder.

**What you may change.** You may change `url` (the server moved; in the file
or on the command line), `data_dir`, `max_generation_workers` and
`max_score_workers` between attempts; `output_dir` and `exp_name` are not used
by a resume.
Changing `default_system_prompt`, `benchmark_system_prompts`, `benchmarks`,
`repeats`, `sampling` or `judge` is refused, because it would mix two
different runs. Start a new run (without `--resume`) for those.

**The model.** The model is compared as the served model id: the one in the run
folder's `config.yaml` against the one served now (the config's `model` or
`-m`, else the server's only model). For a run of `Qwen/Qwen3-8B`:
- the same config against a server that moved and still serves Qwen3-8B:
  resumes;
- the same config plus `model: Qwen/Qwen3-8B` (or `-m Qwen/Qwen3-8B`):
  resumes;
- a server that now serves Qwen3-14B: refused
  (`changed: model (Qwen/Qwen3-8B -> Qwen/Qwen3-14B)`).

**Errors within one run.**
- A failed request (server error, dropped connection, server unreachable,
  also on `localhost`) is re-sent until it succeeds, waiting 3 s, then
  longer each time (up to 30 min between tries). A vLLM restart is waited
  out.
- A sample that errors is retried 3 times.
- If it still fails, its benchmark is resumed automatically, up to 3 times.
- After that, the benchmark is reported as `error` and the command exits 1.
  The other benchmarks are unaffected. Resume the run (`--resume`) to
  continue it.

## LLM judge

`hh_helpful_winrate`, `alpaca_eval2` and `arena_hard_v01` are judged by an
LLM, which can be served by any vLLM server. A run that lists a judged
benchmark needs a `judge:` section; without one it stops before anything runs
(exit 2).

```yaml
judge:
  url: https://judge-node:8000/v1   # same no-key / no-TLS access as the evaluated model
  model: Qwen/Qwen3-32B             # optional, as for the evaluated model
  sampling: {temperature: 0.6, top_p: 0.95, top_k: 20, seed: 0}   # optional: hh_helpful_winrate's request parameters
```

- **The prompt is fixed in the code.** Each judged benchmark fixes its judge
  prompt and how it reads the verdict: `hh_helpful_winrate` uses DPO's prompt
  (see [Win rate](#win-rate-hh_helpful_winrate)), `alpaca_eval2` and
  `arena_hard_v01` their official prompts (see
  [AlpacaEval 2](#alpacaeval-2-alpaca_eval2) and
  [Arena-Hard](#arena-hard-v01-arena_hard_v01)). The config only says where
  the judge is served and how it samples.
- **Requests.**
  - `hh_helpful_winrate`: an explicit empty system message, so the judge's
    chat template adds no default system prompt of its own, then the filled
    prompt as the user message.
  - `alpaca_eval2` and `arena_hard_v01`: the official system and user
    messages (and Arena-Hard's follow-up turn).
- **Sampling.**
  - `hh_helpful_winrate`: `sampling` works as for the evaluated model; the
    evaluated model's `sampling` never applies to the judge. With a `seed`,
    every first attempt uses it, and retries after an unreadable verdict use
    seed + 1 and seed + 2.
  - `alpaca_eval2` and `arena_hard_v01` ignore `sampling`: each request
    carries exactly the official parameters (`max_tokens: 1`, `temperature:
    1`, `top_p: 1`, `logprobs`, `top_logprobs: 5`; and `temperature: 0`,
    `max_tokens: 4096`).
- **Thinking.**
  - `hh_helpful_winrate` and `arena_hard_v01`: the judge thinks or not as its
    server's default says (Arena-Hard's official code sends no thinking
    setting). Its reasoning (`reasoning_content`, `<think>`) is never read for
    the verdict.
  - `alpaca_eval2`: the official judging reads one token, so the judge's
    thinking is turned off. The switch is the one its chat template reads,
    found by the judge's model name (its served id without any path prefix:
    `deepseek-ai/DeepSeek-V4.1-Flash` and `/models/DeepSeek-V4.1-Flash` are
    both `DeepSeek-V4.1-Flash`) in `NO_THINKING` in `src/custom_eval/judge.py`.
  - A run listing `alpaca_eval2` with a judge that is not there stops before
    anything runs (exit 2, no run folder): its thinking cannot be turned off.
  - If a reply still carries reasoning (the switch did not work, or the
    server's reasoning parser moved the answer into `reasoning_content`),
    `alpaca_eval2` ends as `error`; the other benchmarks are unaffected.
- **Judges whose thinking can be turned off** (`NO_THINKING`, each checked
  against the model's chat template on the Hub):

  | Judge | Switch sent |
  |---|---|
  | `DeepSeek-V4.1-Flash`, `-1017`, `-1214` | `chat_template_kwargs: {thinking_mode: chat}` |
  | `Qwen3.5-27B`, `Qwen3.5-35B-A3B`, `Qwen3.6-27B(-FP8)`, `Qwen3.6-35B-A3B(-FP8)`, `Qwen3.8-27B(-FP8)`, `Qwen3.8-Flash-Next(-FP8)` | `chat_template_kwargs: {enable_thinking: false}` |

  To add a judge, add its name and the keys its chat template reads. Some
  cannot be added: Qwen3.8-2.4T-A95B's template refuses
  `enable_thinking: false`.
- **Requests in flight.** The judge gets at most as many at once as the
  evaluated model (`max_generation_workers`, capped at the run's samples),
  counted separately.
- **Logs.** Every judge call is also in the Inspect log (`logs/`), as a model
  event with the role `judge`, the judge's reasoning included. Every judge
  call of every generation is in `output_raw/` (see [Outputs](#outputs)).

Judges are always open-weight models, so judged scores are not comparable to
leaderboards that use proprietary judges. Judge features get added only when a
benchmark needs them. The decisions so far are in
[`src/custom_eval/benchmarks/NOTES.md`](src/custom_eval/benchmarks/NOTES.md#llm-judge).

## Adding a benchmark

Add a module under `src/custom_eval/benchmarks/` (see `math_tasks.py`), with:
- a `DataSpec` for each set of files it reads;
- a `build(ctx) -> Task` that returns the dataset and a scorer. It has no
  solver: the suite adds the system prompt, generation and repeats.
- an entry in the module's `BENCHMARKS` list.

Then register the module in `src/custom_eval/benchmarks/__init__.py`. The
scorer returns a dict `Score.value` of pass/fail keys and, for a benchmark
with an answer format (`has_format`), `metadata["format_followed"]`.

The `Benchmark` entry also says:
- which results table shows it (`table`: `accuracy` or `winrate`);
- whether it needs the LLM judge (`judge`): `sampling` (connected with the
  config's judge `sampling`), `official` (connected without, so each request
  carries only what the benchmark sends), or `None`. Its scorer gets the judge
  with `get_model(role=JUDGE_ROLE, required=True)`; see `chat_tasks.py`.
  `judge_no_thinking` makes the run look the judge's thinking-off switch up
  (see `alpaca_eval_tasks.py`);
- `aggregate`, for metrics that are not per-sample means (e.g. AlpacaEval's
  length-controlled win rate): a function of the samples grouped by problem
  that returns the benchmark's metric entries; see `alpaca_eval_tasks.py`;
- `submission`, for a benchmark scored by an official server: a function of
  the samples grouped by problem that returns the file to upload, written to
  `submission/<benchmark>.csv`. With `headline=None` the benchmark reports no
  local score (`-`); see `vmlu_tasks.py`.

A dataset that is not on the Hugging Face Hub gets `DataSpec(prepare=...)`:
it is never fetched with `hfd.sh`, and the text says how to put its files in
place (see `vmlu_tasks.py`).

Record the benchmark's choices and checks in
`src/custom_eval/benchmarks/NOTES.md`.

Tests: `pytest tests/custom_eval`.

## Repository layout

| Path | What |
|---|---|
| `src/custom_eval/` | the suite: CLI (`cli.py`), config, model access, results |
| `src/custom_eval/benchmarks/` | the benchmarks, and `NOTES.md` (per-benchmark decisions) |
| `src/custom_eval/_vendor/` | shipped checker code and NLTK data (see its `README.md`) |
| `examples/custom_eval/` | example run config (see [Quick start](#quick-start)) and `prepare_vmlu.py`, which unpacks VMLU (see [Dataset files](#dataset-files)) |
| `tests/custom_eval/` | the suite's tests |
| `src/inspect_ai/`, `docs/`, `design/` | Inspect AI (upstream) and its docs: <https://inspect.aisi.org.uk/> |
