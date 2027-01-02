# Custom Eval

Custom Eval evaluates a model that **vLLM already serves**, given only its
URL: math, code, instruction-following, Vietnamese multiple-choice and
LLM-judged chat benchmarks, under **your** system prompts. Everything runs
offline: datasets are local files, the checkers ship in this repository, and
the LLM judge is another vLLM server. It is a fork of
[Inspect AI](https://inspect.aisi.org.uk/) 0.3.291 (`src/inspect_ai/`), and
every run also writes full Inspect logs.

## Quick start

1. **Install** on the GPU node (Python 3.11+): `pip install -e .`. Nothing is
   downloaded at run time.
2. **Put the datasets** under one `data_dir` in the Hugging Face layout
   `<data_dir>/<org>/<name>/...` (see [Dataset files](#dataset-files)).
3. **Serve the model** with vLLM. For reasoning models, start it with its
   reasoning parser so reasoning stays out of the judged answer.
4. **Write a config**, starting from `examples/custom_eval/config.yaml`:

   ```yaml
   url: https://gpu-node-07:8000/v1
   benchmark_system_prompts:
     default: |               # every benchmark not listed below
       Think step by step.
     math500: &math |         # &math names this prompt, *math reuses it
       Think step by step. Put your final answer in \boxed{}.
     aime25: *math
     humaneval: |
       Think step by step. Put your code in a fenced code block.
   data_dir: /data/hf
   output_dir: /results
   exp_name: prompt-a
   max_generation_workers: 256
   max_score_workers: 64
   benchmarks: [math500, aime25, humaneval, ifeval]
   repeats:
     default: 4               # every benchmark not listed below
     aime25: 16
   sampling: {temperature: 0.6, top_p: 0.95, max_tokens: 32768, seed: 0}
   ```

5. **Run it:**

   ```bash
   custom-eval run.yaml
   ```

   A URL after the config (or `-u`/`--url`, not both) and `-m`/`--model`
   replace the config's `url` and `model`. A URL without a scheme is tried
   with `http://`, then `https://`.

   ```bash
   custom-eval run.yaml 172.29.217.60:8000 -m Qwen/Qwen3-8B
   ```

The results are printed as tables (accuracy benchmarks, then win-rate
benchmarks, then FollowBench): the Score (the headline metric, % ± stderr),
strict and lenient (math), pass@k (k = repeats), win, length-controlled win and
tie rates, HSR and SSR by level and CSL (FollowBench), the format rate, the
truncation rate, problems and repeats. Everything is also
written to a new run folder in `output_dir` (see [Outputs](#outputs)). The
exit code is 0 only if every benchmark succeeded. To continue an interrupted
run, add `--resume <run folder>` (see [Resuming a run](#resuming-a-run)).

## Benchmarks

| Name | Problems | What it is | Score |
|---|---|---|---|
| `math500` | 500 | MATH-500 | strict, lenient |
| `aime24`, `aime25` | 30 each | AIME 2024, 2025 | strict, lenient |
| `aime26` | 30 | AIME 2026 (MathArena) | strict, lenient |
| `hmmt_feb25`, `hmmt_nov25` | 30 each | HMMT Feb / Nov 2025 (MathArena) | strict, lenient |
| `hmmt_feb26` | 33 | HMMT Feb 2026 (MathArena's final-answer problems) | strict, lenient |
| `beyondaime` | 100 | BeyondAIME (ByteDance Seed) | strict, lenient |
| `minerva_math` | 272 | Minerva Math (OCWCourses) | strict, lenient |
| `olympiadbench` | 675 | OlympiadBench, English text-only open-ended math | strict, lenient |
| `humaneval`, `humaneval_plus` | 164 each | HumanEval, HumanEval+ (EvalPlus) | pass@1 |
| `mbpp` | 500 | MBPP, full test split | pass@1 |
| `mbpp_plus` | 378 | MBPP+ (EvalPlus) | pass@1 |
| `lcb_v5`, `lcb_v6` | 880, 1055 | LiveCodeBench, whole release v5 / v6 | pass@1 |
| `codeforces` | 422 | Open-R1 Codeforces, `verifiable` test split (Python prompts; contests of Aug 2024 to Feb 2025, standard input/output) | pass@1 |
| `code_contests`, `code_contests_valid` | 165, 117 | CodeContests (DeepMind, AlphaCode's dataset), test / valid split | pass@1 |
| `bigcodebench_instruct` | 1,140 | BigCodeBench-Instruct (full set, v0.1.4), official prompt and runner | pass@1 |
| `ifeval` | 541 | IFEval | prompt-level strict |
| `ifbench` | 300 | IFBench | prompt-level loose |
| `infobench` | 500 | InFoBench (Easy and Hard Sets), 2,250 decomposed questions, official judging | DRFR |
| `followbench` | 820 | FollowBench (English): 164 instructions, each with 1 to 5 added constraints; official rules and judging | (HSR + SSR) / 2 |
| `vmlu` | 9,833 | VMLU official test: a submission file for vmlu.ai, no local score | - |
| `vmlu_dev`, `vmlu_valid` | 303, 744 | VMLU dev and validation sets | lenient |
| `hh_helpful_winrate` | 1947 | HH-RLHF helpful single-turn test prompts vs the chosen response, DPO's judge prompt | win rate |
| `alpaca_eval2` | 805 | AlpacaEval 2 vs GPT-4 Turbo, official judging | LC win rate |
| `arena_hard_v01` | 500 | Arena-Hard-Auto v0.1 vs GPT-4-0314, official judging | win rate |

`infobench`, `followbench` and the last three need an LLM judge (see
[LLM judge](#llm-judge)); `bigcodebench_instruct` needs its own Python
environment (see [BigCodeBench environment](#bigcodebench-environment)).
Implementation choices, deviations from the official evaluations and what was
verified are in [`src/custom_eval/benchmarks/NOTES.md`](src/custom_eval/benchmarks/NOTES.md).

## How answers are scored

Only the final output is judged: reasoning (`reasoning_content`, `<think>`) is
left out, but saved in `output_raw/`. The suite adds no format instruction of
its own; your system prompt carries it. The one exception is
`bigcodebench_instruct`, whose official prompt asks for a markdown code block.

| Benchmarks | User message | Answer and check |
|---|---|---|
| math | the problem | `strict`: the last `\boxed{}` (braces balanced), checked with Inspect's sympy checker; no box = wrong. `lenient`: the box if there is one, else "the answer is ..." or the last number. A few golds the checker misreads also accept a plain form (listed in `NOTES.md`). |
| `humaneval*` | `Complete the following Python function.` + the stub in a python fence | the last fenced code block, else the whole output; the official tests, 10 s per program (60 s for plus) |
| `mbpp*` | `{task}\nYour code should pass these tests:\n\n{3 asserts}` | as above |
| `lcb_*` | LiveCodeBench's prompt minus its delimiter instructions | as above; the official runner, public + private tests, 6 s per test |
| `codeforces` | Open-R1's Python prompt minus its code-block instruction | as above; Open-R1's grader (its piston `run` script): official + generated tests, one at a time, stopping at the first failure; the problem's time limit per test and memory limit (`ulimit -v`); exact output after whitespace and yes/no normalization, or the problem's checker |
| `code_contests*` | the description, a blank line, `Write a Python 3 program that reads from standard input and writes to standard output.` | as above; every public, private and generated test, each in a fresh interpreter under the problem's limits as DeepMind's harness sets them (CPU time: the time limit in whole seconds, at least 1; memory: the limit + 32 MiB; wall clock: 30 x the time limit); a test passes if the program exits 0 and DeepMind's output check accepts it (whitespace-separated tokens, case-insensitive, numbers within 1e-5) |
| `bigcodebench_instruct` | `Please provide a self-contained Python script that solves the following problem in a markdown code block:`, a line break, the task's `instruct_prompt`, a line break (the official prompt) | as above, placed after the task's code prompt with a `pass` body (official calibration, so the prompt's imports are there); the official runner (the task's unittest `TestCases`, 241 s per task, 30 GiB memory) in the BigCodeBench environment |
| `ifeval`, `ifbench` | the prompt | the official checkers on the whole output (strict and loose, prompt and instruction level) |
| `infobench` | the instruction, then a line break and the input if the row has one | the whole output, stripped; the judge answers each decomposed question YES or NO (see [LLM judge](#llm-judge)) |
| `followbench` | the instruction | the whole output, stripped; FollowBench's shipped rule checks (350 instructions), else the judge answers YES or NO for each added constraint (470; see [LLM judge](#llm-judge)) |
| VMLU | the question, a blank line, its choices | the choice letter, read leniently (below) |
| judged | the query / instruction / prompt | the whole output, stripped (see [LLM judge](#llm-judge)) |

Code answers run in Inspect's `local` sandbox; an `if __name__ == "__main__":`
block in the answer does not run, as in the official graders (`codeforces`
runs the answer as a program, with `python main.py`, and `code_contests*`
as a script, so there it does).
`codeforces` writes each problem's tests to a temporary folder at the start of
a run (about 1.5 minutes, 4.7 GB).

**Format rate:** math, outputs with a `\boxed{}`; code, outputs with two lines
containing ```` ``` ````; `vmlu_dev`/`vmlu_valid`, outputs with a parsed
letter; `-` for the others. **Truncation rate:** outputs stopped by
`max_tokens` or the context window.

**VMLU's letter** is the first of: the last `\boxed{}` naming a letter; the
last answer indicator naming one on its line (`The answer is B`, `Đáp án: B`,
`Vậy đáp án đúng là B`, `Kết luận: Phương án B`, `Chọn đáp án B`, `Phương án B
là đáp án đúng`); a one-line output naming one; a last or first line that is
the letter alone. Several letters, lowercase letters and letters the question
lacks name nothing. An output without a letter is wrong (`vmlu_dev`,
`vmlu_valid`) or has no vote (`vmlu`). `vmlu` writes `submission/vmlu.csv`:
the majority vote of each question's repeats (a tie goes to the earliest
repeat; no answer gives `id,`), in vmlu.ai's `id,answer` format, ready to
upload at [vmlu.ai/submit](https://vmlu.ai/submit).

## Why it works this way

- **Only a URL.** The suite never launches a model: it calls the server's
  OpenAI-compatible API, with no API key and no TLS verification.
- **Your prompts, verbatim.** The system prompt is what you vary between runs,
  so it is never templated or read as a file (Inspect's `system_message()`
  does both).
- **Strict and lenient.** `strict` shows whether the model followed your
  `\boxed{}` instruction; `lenient` shows the ability anyway.
- **Offline.** Datasets are plain files, never a Hugging Face cache; checkers
  and NLTK data ship in the repository; code runs without Docker.
- **Repeats and honest error bars.** Small sets swing by points between runs,
  so stderrs are clustered by problem. Repeat k uses `seed + k - 1`, since a
  fixed seed repeats identical samples.
- **Judged in both orders.** LLM judges favour a position, so a win needs both
  orders (`hh_helpful_winrate`); AlpacaEval 2, Arena-Hard, InFoBench and
  FollowBench follow their official code, with only the judge model changed.
- **Separate generation and scoring pools.** Slow scoring never holds a
  generation slot, so the server never idles; CPU checks run in worker
  processes.
- **A folder per run, safe resume.** Many runs of one config can run at once;
  a resume refuses any change that would mix two experiments.

## Config reference

| Key | Required | Meaning |
|---|---|---|
| `url` | yes (or on the command line) | vLLM server URL, with or without `/v1`. |
| `model` | no | Served model id; without it, the server must serve exactly one model. |
| `benchmark_system_prompts` | yes | System messages: `default` (required) for every benchmark not listed, `benchmark: prompt` for benchmarks in `benchmarks`; `null` for none. YAML anchors reuse one prompt. |
| `answer` | no | Deprecated and ignored (warning). |
| `data_dir` | yes | Dataset root. |
| `output_dir` | yes | Parent folder of the run folders. |
| `exp_name` | no (`""`) | Prefix of the run folder's name. |
| `max_generation_workers` | yes | Maximum concurrent requests (capped at the run's samples; the HTTP pool is raised to match). Keep `ulimit -n` well above it. |
| `max_score_workers` | yes | Maximum concurrent scoring jobs (math and IF checks in worker processes, code tests). |
| `max_judge_workers` | for judged benchmarks | Maximum concurrent requests to the LLM judge, separate from `max_generation_workers` (see [LLM judge](#llm-judge)). |
| `benchmarks` | yes | Names from [Benchmarks](#benchmarks). |
| `repeats` | no (1) | Generations per problem: `default` for every benchmark not listed (1 without it), `benchmark: n` for benchmarks in `benchmarks`. |
| `sampling` | no | Request parameters; absent keys are not sent. `temperature`, `top_p`, `max_tokens`, `seed`, `presence_penalty`, `frequency_penalty`, `stop` are standard; others (`top_k`, `chat_template_kwargs`, ...) go in the request body as is. |
| `judge` | for judged benchmarks | `url`, `model`, `sampling` of the judge (see [LLM judge](#llm-judge)). |
| `bigcodebench_python` | for `bigcodebench_instruct` | Python of the BigCodeBench environment (see [BigCodeBench environment](#bigcodebench-environment)). |

## Dataset files

| Benchmark | Hugging Face dataset | Files read |
|---|---|---|
| `math500` | `HuggingFaceH4/MATH-500` | `test.jsonl` |
| `aime24` | `HuggingFaceH4/aime_2024` | `data/*.parquet` |
| `aime25` | `yentinglin/aime_2025` | `data/*.parquet` |
| `aime26`, `hmmt_*` | `MathArena/aime_2026`, `hmmt_feb_2025`, `hmmt_feb_2026`, `hmmt_nov_2025` | `data/*.parquet` |
| `beyondaime` | `ByteDance-Seed/BeyondAIME` | `data/*.parquet` |
| `minerva_math` | `zwhe99/simplerl-minerva-math` | `data/*.parquet` |
| `olympiadbench` | `zwhe99/simplerl-OlympiadBench` | `data/*.parquet` |
| `humaneval` | `openai/openai_humaneval` | `openai_humaneval/*.parquet` |
| `humaneval_plus` | `evalplus/humanevalplus` | `data/*.parquet` |
| `mbpp` | `google-research-datasets/mbpp` | `full/test-*.parquet` |
| `mbpp_plus` | `evalplus/mbppplus` | `data/*.parquet` |
| `bigcodebench_instruct` | `bigcode/bigcodebench` | `data/v0.1.4-*.parquet` |
| `lcb_v5`, `lcb_v6` | `lighteval/code_generation_lite` | `v1/` .. `v5/` (4.2 GB), `v1/` .. `v6/` (4.3 GB); the whole repository is over 100 GB |
| `codeforces` | `open-r1/codeforces` | `verifiable-prompts/test-*.parquet` (55 MB) and `generated_tests/test_cases_<contest>.parquet` for the split's 63 contests (9.2 GB); the whole repository is over 110 GB |
| `code_contests`, `code_contests_valid` | `deepmind/code_contests` | `data/test-*.parquet` (63 MB), `data/valid-*.parquet` (52 MB); the train split (7 GB) is not needed |
| `ifeval` | `google/IFEval` | `ifeval_input_data.jsonl` |
| `ifbench` | `allenai/IFBench_test` | `data/*.parquet` |
| `infobench` | `kqsong/InFoBench` | `InfoBench.json` (one JSON object per line) |
| `followbench` | `YuxinJiang/FollowBench` | `data_en/*_constraints.json` (the six English files) |
| `hh_helpful_winrate` | `Anthropic/hh-rlhf` | `helpful-*/test.jsonl.gz` |
| `alpaca_eval2` | `tatsu-lab/alpaca_eval` | `alpaca_eval_gpt4_baseline.json`, `df_gamed.csv` |
| `arena_hard_v01` | `lmarena-ai/arena-hard-auto` | `data/arena-hard-v0.1/question.jsonl`, `data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl` |
| VMLU | not on the Hub (below) | `ZaloAI-Jaist/vmlu_mqa_v1.5/{test,dev,valid}.jsonl` |

**Automatic download.** With `PATH_TO_CUSTOM_HFD` set to your `hfd.sh`, missing
datasets are fetched at the start of a run (`bash $PATH_TO_CUSTOM_HFD <repo>
--dataset --local-dir <data_dir>/<repo>`, with `--include` for only the files
above). Without it, the run stops and lists what is missing.

**VMLU.** Download `vmlu_mqa_v1.5.zip` from [vmlu.ai](https://vmlu.ai) with
your account, then:

```bash
python examples/custom_eval/prepare_vmlu.py vmlu_mqa_v1.5.zip --data-dir <data_dir>
```

The script needs only Python, checks each file's sha256, and writes the files
unchanged. A run whose VMLU files are missing stops (exit 2) and prints this
command.

## BigCodeBench environment

BigCodeBench's tests import 62 libraries (pandas, matplotlib, seaborn, scikit-learn,
TensorFlow, Django, ...) at the versions its official evaluation pins, which install
only on Python 3.10. They run in a separate environment, built once; only pip uses
the network. Its files are in `examples/custom_eval/bigcodebench/`.

1. Download these six files in any connected browser and transfer them unchanged
   into `examples/custom_eval/bigcodebench/bigcodebench-assets/`. The shorter Python
   filename `python-3.10.16-linux-x86_64.tar.gz` also works.
   1. [CPython 3.10.16 for Linux x86-64](https://github.com/astral-sh/python-build-standalone/releases/download/20250317/cpython-3.10.16%2B20250317-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz)
   2. [stopwords.zip](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/stopwords.zip)
   3. [words.zip](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/words.zip)
   4. [punkt.zip](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt.zip)
   5. [averaged_perceptron_tagger.zip](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/taggers/averaged_perceptron_tagger.zip)
   6. [vader_lexicon.zip](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/sentiment/vader_lexicon.zip)
2. From the repo root, inside a Linux x86-64 glibc container, with pip 22.3+ and a
   fresh destination (a C/C++ compiler may be needed for scikit-image):

   ```bash
   bash examples/custom_eval/bigcodebench/build_bigcodebench_env.sh "$HOME/bigcodebench-env"
   ```

   The script checks the six files' sha256, unpacks the Python into the
   destination, makes a venv there, installs
   `examples/custom_eval/bigcodebench/bigcodebench-requirements-eval.txt` (a copy of
   bigcodebench 0.2.5's `requirements-eval.txt`) with pip, puts the NLTK data in the
   venv and checks that it loads.
3. Paste the printed line into the run YAML, e.g.:

   ```yaml
   bigcodebench_python: /home/user/bigcodebench-env/venv/bin/python
   ```

Do not move the destination afterwards. A run checks that this Python imports the
main libraries before anything is generated, else it stops (exit 2).

## Outputs

Each run writes to a new folder `<output_dir>/<exp_name>-<model>-<YYYYMMDD-HH_MM_SS>`
(model id lowercased, other characters turned into `-`; local start time),
printed at the start:

- `results.jsonl`: per benchmark, `score_mean` and `score_stderr` (fractions;
  `null` if it failed, and for `vmlu`).
- `results_metadata.jsonl`: per benchmark, every metric's `mean` and clustered
  `stderr` (with repeats: `per_repeat` and, for accuracy, `pass@k`),
  `format_rate`, `truncation_rate`, `mean_output_tokens`, counts and the log
  path. Judged benchmarks add `n_no_verdict`, except `followbench`, which adds
  `n_retried`, HSR and SSR per level (`hsr_l1` ..) and per category
  (`hsr_content` ..), and `csl`; `vmlu` adds `submission` and `n_no_answer`.
- `output_raw/<benchmark>.jsonl`: one line per generation (repeat 1 of every
  problem in dataset order, then repeat 2, ...): messages, output, reasoning,
  stop reason, usage, answer, scores and the full judgement (judge calls
  included).
- `submission/vmlu.csv`: when `vmlu` succeeded.
- `logs/`: Inspect logs (`inspect view --log-dir <run folder>/logs`).
- `config.yaml`: the config the run used, with command-line overrides and the
  served model id.

## Resuming a run

```bash
custom-eval run.yaml --resume /results/prompt-a-qwen-qwen3-8b-20261125-14_30_05
```

Finished benchmarks are reused; failed or interrupted ones keep their
completed samples and generate the rest; the results files are rewritten. You
may change `url`, `data_dir`, `bigcodebench_python` and the worker counts. Changing the model (as
served), the system prompts, `benchmarks`, `repeats`, `sampling` or `judge` is
refused: start a new run.

Within a run, failed requests are re-sent with backoff (a vLLM restart is
waited out), an erroring sample is retried 3 times, and a failed benchmark is
resumed up to 3 times before it is reported as `error` (exit 1).

## LLM judge

```yaml
judge:
  url: https://judge-node:8000/v1
  model: Qwen/Qwen3-32B            # optional
  sampling: {temperature: 0.6, seed: 0}   # optional, hh_helpful_winrate only
max_judge_workers: 256             # top-level, next to max_generation_workers
```

Each judged benchmark fixes its prompt and verdict reading in the code. The
judge gets at most `max_judge_workers` requests in flight, over all judged
benchmarks together; this cap is separate from `max_generation_workers`, which
caps the evaluated model's requests, also when both are served at the same URL.
Judges are open-weight, so judged scores are not comparable to leaderboards
with proprietary judges.

- `hh_helpful_winrate`: DPO's prompt after an empty system message, once with
  your response as A and once as B; only `More helpful: A/B` in the final
  content counts (up to 2 retries, seed + 1, + 2; then it counts for the
  chosen response). Win = picked both times, tie = once.
- `alpaca_eval2`: alpaca_eval 0.6.6's official judging: one call per
  instruction with `max_tokens: 1` and top-5 logprobs; the win is P(your
  label); the Score is the official length-controlled win rate. The judge's
  thinking must be off: the switch is looked up by its model name in
  `NO_THINKING` (`src/custom_eval/judge.py`), and a judge not listed stops the
  run before anything is generated (also for `followbench`). To add one, add
  its name and the keys its chat template reads.
- `arena_hard_v01`: Arena-Hard-Auto v0.1's official judging: two games per
  prompt (both orders), `temperature: 0`, `max_tokens: 4096`, a `[[A>B]]`-style
  label with one follow-up turn if missing; `>>` counts 3 battles; the Score
  is the official win rate.
- `infobench`: InFoBench's official judging (`evaluation.py`): per output, one
  conversation that asks the decomposed questions in order, the first message
  holding the official instructions, the row's input (if any) and your
  output; `temperature: 0`, no system message. A reply starting with yes/no,
  or holding only one of `YES`/`NO`, answers it; any other reply counts as NO
  and ends the conversation, so its remaining questions are not counted. The
  Score is DRFR: YES answers over all answers, pooled over every instruction
  (and repeat).

- `followbench`: FollowBench's official judging (`llm_eval.py`,
  `gpt4_based_evaluation.py`) of the 470 instructions without a rule check:
  one user message with the instruction's evolution (the initial instruction,
  then the instruction at each level up to yours), your output and the request
  to end with a Python list of YES/NO, one per added constraint; `temperature:
  0`, `max_tokens: 1024`, the judge's thinking off (as for `alpaca_eval2`), no
  system message. The reply's last line is read: at level 1, `YES` (else
  `NO`) anywhere in it; above, a list of one `YES` or `NO` (`PARTIAL`,
  `MAYBE`, `UNKNOWN`, `N/A` count as NO) per constraint. A reply without one
  stays in the conversation and the prompt's step 3 follows (`In the final
  line, only output a Python LIST ...`), at most twice; if no reply has one,
  or the judge's context is too small, the sample errors (Inspect retries it,
  then the benchmark fails: resume it). `n_retried` counts the outputs whose
  verdict needed a follow-up. HSR: outputs satisfying all their constraints;
  SSR: constraints satisfied (a rule check gives one verdict for both); each
  per category and level, then the 6 categories (Example included) averaged
  at each level, then the 5 levels (the paper's Table 2). The Score is (HSR +
  SSR) / 2. CSL: the levels satisfied in a row from level 1, averaged over
  each category's instructions, then over the categories.

`alpaca_eval2`, `arena_hard_v01`, `infobench` and `followbench` send only their
official parameters, not `judge.sampling`.

## Adding a benchmark

Add a module under `src/custom_eval/benchmarks/` (see `math_tasks.py`) with a
`DataSpec` per set of files, a `build(ctx) -> Task` returning the dataset and a
scorer (no solver: the suite adds the system prompt, generation and repeats),
and a `Benchmark` entry in its `BENCHMARKS` list; register the module in
`src/custom_eval/benchmarks/__init__.py`. The scorer returns a dict
`Score.value` of 0/1 keys and, with `has_format`,
`metadata["format_followed"]`. `Benchmark` also sets the results `table`, the
`judge` (see `chat_tasks.py`), an `aggregate` for metrics that are not
per-sample means, and a `submission` for officially scored sets (see
`alpaca_eval_tasks.py`, `vmlu_tasks.py`). A dataset not on the Hub gets
`DataSpec(prepare=...)`. Record the benchmark in `NOTES.md`. Tests:
`pytest tests/custom_eval`.

## Repository layout

| Path | What |
|---|---|
| `src/custom_eval/` | the suite: CLI, config, model access, results |
| `src/custom_eval/benchmarks/` | the benchmarks and `NOTES.md` |
| `src/custom_eval/_vendor/` | shipped checker code and NLTK data |
| `examples/custom_eval/` | example config, `prepare_vmlu.py`; `bigcodebench/`: the BigCodeBench environment builder, its requirements and assets |
| `tests/custom_eval/` | the suite's tests |
| `src/inspect_ai/`, `docs/`, `design/` | Inspect AI (upstream) |
