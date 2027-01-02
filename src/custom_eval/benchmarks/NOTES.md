# Benchmark notes

Why each benchmark is implemented the way it is: choices the user did not
specify, deviations from the official evaluation, dataset quirks, and what was
verified. `README.md` says *what* is scored.

Rules for agents:

- Read a benchmark's entry before changing it; update it in place in the same
  commit when you add or change a benchmark (source, unrequested choices,
  deviations, verification with its date).
- **unreviewed** marks a choice the user has not reviewed. When they review
  it, record the decision and drop the marker.
- Record only what is currently true and decided: no fixed-bug stories (the
  rule and one line on why), no superseded runs, no stale open items, no
  minor details. Keep it short.

## Suite-wide

User decisions:
- Answer formats (2026-12-01): the `answer` key is deprecated. Math reads the
  last `\boxed{}` (braces balanced; an unterminated last `\boxed{` is no
  answer), code the last fenced block, IFEval/IFBench the whole final output.
  Reasoning is never judged.
- Format rate (2026-12-01): math counts a `\boxed{}`, code two fences, IF
  benchmarks have none (`-`, `null`). Code keeps its single `pass` score (a
  code lenient score is left open).
- Code extraction stays "last fenced block, else the whole output"
  (2026-11-25), although a usage example in a later block then gets graded
  (150 of 328 HumanEval, 667 of 4,056 MBPP+ real outputs); EvalPlus's
  `sanitize` would keep the defining block.
- Code execution: `local` sandbox, `sys.executable`, LiveCodeBench's
  `reliability_guard` first (`src/custom_eval/_pyexec.py`; not `codeforces`;
  a copy in `code_contests`; see their entries). A program passes
  only if it prints a random token at the end, so an early `exit()` never
  passes. HumanEval/MBPP and their plus versions run as `exec(code, {})`
  without `__name__` (2026-11-25), as human-eval and EvalPlus do, so a model's
  `if __name__ == "__main__":` block does not run.
- Run folders (2026-11-25): `<output_dir>/<exp_name>-<model>-<YYYYMMDD-HH_MM_SS>`
  (local time; the user has no daylight saving), `output_raw/<benchmark>.jsonl`,
  resume with `--resume <run folder>`.
- System prompts (2026-11-28, 2026-12-31): `benchmark_system_prompts`, keyed
  by `default` (required; it replaced `default_system_prompt`) and names in
  `benchmarks` (other keys refused); one example config, `config.yaml`.
- Repeats (2026-12-31): `repeats` maps `default` and names in `benchmarks` to
  generations per problem; a benchmark not listed gets `default`, else 1 (as
  without `repeats`). The user cares about avg@k (the Score: the mean over
  every problem and repeat), not pass@k, whose column header is therefore
  just `pass@k (strict)` (k = the row's Repeats).
- CLI (2026-11-28): the URL as an argument or `-u`/`--url` (both: usage error,
  exit 2), `-m`/`--model`. A run folder's `config.yaml` holds the config the
  run used, with the overrides and the served model id; resume checks against
  it: a moved server serving the same model resumes, another model is refused.
- Concurrency (2026-11-24/25/28, 2027-01-02): generation is capped by
  min(`max_generation_workers`, problems x repeats over all benchmarks), which
  also sizes the HTTP pool (never below Inspect's 1,000); judge requests by
  `max_judge_workers` (top-level, required by judged benchmarks, used as given;
  its own connection pool, so separate also at the evaluated model's URL);
  scoring by `max_score_workers` (worker processes; code tests hold a slot;
  `max_subprocesses` matches). Every sample may be active, so a sample being
  scored never holds a generation worker.

Chosen (**unreviewed**):
- A config may still hold `answer` (any value): ignored with a warning, not
  compared on resume.
- Code's two fences are two *lines* containing ```` ``` ````, the ones the
  extraction uses.
- Run folder names: the model id lowercased, runs of other than `a-z0-9`
  turned into `-`; a name taken in the same second waits for the next. Raw
  lines are repeat-major in dataset order.
- A `benchmark_system_prompts` value may be `null`; it and `repeats` must be
  unchanged, as written, to resume. `repeats` takes only a map (a plain
  number is refused), with the prompts' key rule. Each task carries its own
  solver and epochs (`task_with`; `eval_set` gets no `epochs`).
- Overrides apply before validation (a file may omit `url` when one is
  given); `config.yaml` is written in `RunConfig` order without comments and
  is not rewritten by a resume.
- The generation cap counts every sample, also on resume; `config.yaml` keeps
  the configured value.
- Repeat k sends `seed + k - 1`.
- `configure_score_workers` starts multiprocessing's resource tracker before
  Inspect's display starts: under the Textual display (`fileno()` -1) a later
  start breaks every worker (`bad value(s) in fds_to_keep`).

Verified 2026-11-25..28 through the CLI on mock servers: every request is
exactly [system, user] with the system prompt verbatim, the seeds and
sampling keys as given, no Authorization header; every metric equals a
recomputation from `output_raw/`; `kill -9` then `--resume` sends only the
missing requests; a changed resume key is refused (exit 2) before any request.
Re-verified 2026-12-31 with per-benchmark repeats (default 2, aime24 5, aime26
3): each benchmark sent problems x its repeats; avg@k, per-repeat and pass@k
equal a recomputation; killed with 13 of aime24's 15 samples logged, the
resume sent exactly the 16 unlogged ones.

## Math

Inspect's own checker (`inspect_ai.scorer._math`, sympy), not math-verify or a
vendor grader (**unreviewed**). Checks run in score workers, 10 s each
(lazy imports paid outside the timeout); a timeout scores the answer wrong. An
answer is checked in the worker call that parses its targets, because a target
parsed in another process no longer equals the same answer parsed there.
`check_answer` turns the checker's uncaught parse and limit errors into wrong
answers, so they cannot error the benchmark.

Strict/lenient (user decision 2026-12-01): `strict` reads the last `\boxed{}`;
`lenient` uses it, else Inspect's default extraction over the whole output.

Checker behavior that costs correct answers: lists of plain numbers are
compared in order (LaTeX lists are not); list elements structurally
(`(3/2, -13)` fails, `(\frac{3}{2}, -13)` passes); bare `E` is Euler's number;
`10\%` is 0.1; base-n subscripts (below); numbers within a relative 1e-10.
`^\circ` is ignored everywhere.

Verified 2026-11-25:
- Every gold scores as designed (boxed, prose, `<think>`, reasoning); common
  rewrites are accepted.
- MathArena's published outputs (aime25/26, hmmt_feb25/26, hmmt_nov25):
  strict equals MathArena's verdict on 25,378 of 25,518 (99.45%). Most of the
  rest: no `\boxed{}` (56), roots boxed separately, malformed matrices,
  equation chains in the box, aime26 #10's 165, Cardano forms over 10 s,
  `79\%` for 79.
- OpenR1-Distill-7B (lighteval details): AIME 3,264/3,264; MATH-500 agrees
  with math-verify on 1,988/2,000 with the math500 extras (left: `[-2, 7]`,
  `10\%`, `(3/2, -13)`).

### math500
`HuggingFaceH4/MATH-500` `test.jsonl` (= PRM800K's test split); id =
`unique_id`.

Extra targets (user request 2026-11-25; deviation): `MATH500_EXTRA_TARGETS`
gives 9 golds whose notation makes the checker reject correct answers more
targets: the bare digits for the 5 unbraced base-n golds (`52_8` reads as 528),
`4210_5` for `4210_{5}`, the other order for `1,-2` / `-2,1`, and `E` for
`\text{(E)}`. Left out because any extra would accept a plausible wrong answer:
algebra/101 `x \in [-2,7]` (`[-2,7]` reads as a pair, so the open interval
would pass) and prealgebra/1233 `10` (`10\%` reads as 0.1). **Unreviewed**: the
approved table also had those two changes (algebra/101, `4210`), dropped when
the checks found this. The build fails if a gold changes or an id is missing.
Verified 2026-11-25: golds and extras pass, wrong answers stay wrong; on
OpenR1's 2,000 outputs exactly 24 verdicts change, all to correct.

### aime24, aime25
`HuggingFaceH4/aime_2024`, `yentinglin/aime_2025` (`data/`). Answers equal
MathArena's. aime24 has 7 golds with a leading zero (`025`; `25` passes).
aime25 lacks the figures and has small typos.

### aime26, hmmt_feb25, hmmt_feb26, hmmt_nov25
MathArena datasets; id = `problem_idx`; CC BY-NC-SA 4.0. `hmmt_feb26` is
MathArena's 33 final-answer problems. aime26 #10's official answer is 156
(MathArena also accepts 165).

### beyondaime
`ByteDance-Seed/BeyondAIME`, 100 integer answers. No id column: id = row
position (**unreviewed**).

### minerva_math
`zwhe99/simplerl-minerva-math` (split `test`), 272 problems (the Minerva
paper's OCWCourses; course counts match its Table 10). id = `idx`; user
message = `problem`, target = `answer`.

Source (user decision 2026-12-19): Minerva and OlympiadBench as SCPO evaluates
them, which follows DeepMath, whose README evaluates these exact copies.
Chosen (**unreviewed**): the name; no metadata kept.

Deviation: Minerva grades numbers with `numpy.isclose` (relative 1e-5) after
removing units; the checker's 1e-10 rejects answers rounded otherwise than
the gold.

Extra targets (user request 2026-12-19, **unreviewed**):
`MINERVA_MATH_EXTRA_TARGETS`, MATH-500's rules: #269 `E_1,E_2` (a braced
subscript on `E` does not parse), #72 the gold without its stray `$ $`, #5
`\arcsin\left(\frac{10}{13}\right)` for `np.arcsin(10/13)`. Each was checked to
reject the wrong answers tried.

Verified 2026-12-19: e-notation golds accept `\times 10^{n}` and units; the
CLI re-check is under olympiadbench.

### olympiadbench
`zwhe99/simplerl-OlympiadBench` (split `test`), 675 problems; id = `id`; user
message = `question` (`context` is empty); target = the single
`final_answer` (the build fails otherwise, as DeepMath asserts). Source: as
minerva_math. Chosen (**unreviewed**): the name; no metadata kept.

Dataset quirks (vs the official 674): it also has #1965 (prose answer); 15
relay problems say `Let $T=T N Y W R$` instead of a value; #2817's gold
carries `^{\circ}`. 8 golds omit their unit (the question is sent as is).

Deviations from the official judge (any order for comma lists, absolute
tolerance, ÷100/×100): lists of plain numbers must keep the gold's order (55
golds); #2592 rejects `4.2\%`.

Extra targets (user request 2026-12-19, **unreviewed**):
`OLYMPIADBENCH_EXTRA_TARGETS`: 6 golds written as separate `$...$` parts get
the plain list; #2045 `$t(0,4]$` (does not parse) gets `(0,4]`. #1965 is left
out: its parseable form would accept the answer without its condition.

Verified 2026-12-19 through the CLI on a mock server (both benchmarks, empty
data dir with a logging hfd stub, 2 repeats): both repos fetched as
expected; 272/272 Minerva and 674/675 OlympiadBench answers score 1 (#1965
the exception), 1,894 requests, exit 0.

## Code

Compared 2026-11-25 against EvalPlus 0.3.1 on real outputs: 328 HumanEval
chat outputs (Nemotron-4B fine-tunes, published EvalPlus results), 1,304
HumanEval completions, 4,056 MBPP+ chat outputs (PPE). Every difference comes
from the last-block extraction, `__main__` blocks, or the dataset-copy issues
below; on the same code the suite and EvalPlus agree.

### humaneval
`openai/openai_humaneval`, 164. Prompt `Complete the following Python
function.` + the prompt in a python fence (**unreviewed**; no official chat
prompt). A full function definition runs after the prompt; anything else is
appended as the body. Official `check()`, 10 s per program (**unreviewed**).
Verified: canonical solutions pass in both forms; wrong functions, constants
and early exits fail; EvalPlus agrees on the same code on 326/328 and
1,292/1,304 (the rest: module-level doctests, `__main__` blocks).

### mbpp
`google-research-datasets/mbpp` `full/test` (500), not `sanitized`
(**unreviewed**). Prompt `{text}\nYour code should pass these tests:\n\n{3
asserts}`, zero-shot, without the "expert Python programmer" sentence
(**unreviewed**). Program = code, `test_setup_code`, the asserts; 10 s.
Verified: reference solutions pass; on the suite's extracted code the
standard MBPP execution agrees on 2,352/2,352.

### humaneval_plus
`evalplus/humanevalplus` (HF copy), 164. All **unreviewed**:
- Prompt as humaneval (EvalPlus's chat instruction is a format instruction).
- One 60 s limit per program (EvalPlus: per-input limits, a task capped at
  60 s).
- HumanEval/32: the shipped test line raises for every solution, so it is
  replaced by EvalPlus's oracle (`HUMANEVAL_PLUS_TEST_FIXES`). The reference
  (Newton's method) still fails 7 inputs, also upstream.
- The HF tests lack EvalPlus's type and length checks: `[]` or `()` passes
  HumanEval/2, /4 and /45.

Verified: references pass 163/164 (not /32); EvalPlus agrees on the same code.

### mbpp_plus
`evalplus/mbppplus`, 378. All **unreviewed**:
- Prompt as mbpp, from EvalPlus's `prompt` and `test_list`; program = code,
  `test_imports`, EvalPlus's `test`; 60 s.
- EvalPlus's special oracles for Mbpp/581 and 558 are not applied (exact
  comparison).
- The HF tests are weaker than EvalPlus: Mbpp/737, 787, 794 never assert;
  `[]` or `()` passes 24 more tasks.

Verified: references pass 378/378; on 4,056 outputs the 30 verdicts that pass
here and fail in EvalPlus are these weaker tests, Mbpp/287's float rule and
one per-input time limit.

### LiveCodeBench (lcb_v5, lcb_v6)
`lighteval/code_generation_lite`, folders `v1`..`v5` / `v1`..`v6` with no date
cut: the whole releases v5 (880) and v6 (1055), as LiveCodeBench's loader
defines them (user decision 2026-11-26; the windowed variants were removed).
Prompt = LiveCodeBench's generic prompt minus its format instructions; graded
by the vendored official runner, 6 s per test, public + private tests.
Upstream's `extract_code` returns nothing without a fence; the suite takes the
text as is.

Verified 2026-11-26: both sets equal the official release rows; o4-mini (low)
leaderboard generations re-graded: same verdict as official on 875/880 and
1,049/1,055, every difference an official "Time Limit Exceeded" passing here.
Solutions near the 6 s limit flip with machine load.

### codeforces
`open-r1/codeforces` `verifiable-prompts` test split, `language == "python"`
rows: 422 problems (Aug 2024 to Feb 2025, 63 contests), all `stdio`, none
interactive; id = `id` (`2063/A`). Tests: `official_tests` (2,110), then the
problem's rows of `generated_tests/test_cases_<contest>.parquet` (9,255; 401
problems; the other 21 have complete official tests); 45 problems have a
checker. Code: `code_tasks.py`, `_vendor/codeforces/`.

User decisions (2027-01-02):
- The Python `verifiable` test split; official + generated tests, fetched by
  `hfd.sh` like the other datasets (63 files listed in `CODEFORCES_CONTESTS`).
- User message: Open-R1's Python `prompt` verbatim minus its `Put your final
  solution within a single code block: ```python ...``` ` paragraph (the one
  that works with the example config's code prompt; the build fails if it is
  not found once).
- Grading and limits as Open-R1's code: `score_submission` with `pass_fail`
  (tests in order, stop at the first failure; all must pass), each test
  through piston's `run` script (vendored): the problem's `time_limit` per
  test (wall clock, `timeout`), `memory_limit` as `ulimit -v`, stack
  unlimited, `\r` and empty lines removed, whitespace and whole-word yes/no
  normalized before `diff -b`, else `checker.py` (10 s, prints 1 or 100);
  piston's hard limit time_limit + 10 s.
- No `reliability_guard` (the suite-wide rule's exception): measured, the
  guard's numpy import fails under 2028/F's 32 MB limit (even `print(7)`
  fails), without it a solution's `import numpy` crashes, and it adds 50 to
  85 ms per test against 1 s limits.

Chosen (**unreviewed**): the name; the suite's extraction, not Open-R1's
(last ```` ```python ```` block, else nothing); CPython = `sys.executable`
(Open-R1: piston's `python3`); each problem's tests written at build time to a
temporary parquet, one test per row group (a contest's generated tests are one
row group; build about 84 s, 4.7 GB); the build fails if a problem's
generated-test count differs from `generated_tests`.

Deviations: the user's system prompt and sampling; no piston isolation (the
local sandbox runs the solution directly); wall-clock limits flip
near-limit solutions with machine load (as LCB).

Verified 2027-01-02 on the real files: 422 samples, 11,365 tests, no format
instruction left; on 2063/A a correct solution passes 30/30 (also with
`exit()`, a `__main__` block, `import numpy`), wrong output, an infinite
loop (TLE at 1.0 s), a crash and empty code fail; gold-output lookups pass
all tests of 6 checker and 6 diff problems, `print(-1)` fails 3 checker
problems. CLI on a mock server (2 repeats): 844 requests, each exactly [system,
user] with no format instruction, seeds 0 and 1; only the one correct answer
(2063/A, both repeats) passed; exit 0. Not run: real model outputs.

### code_contests, code_contests_valid
`deepmind/code_contests` (DeepMind's release on the Hub): test 165, valid
117, all Codeforces; id = `name`. Code: `code_tasks.py`, runner
`src/custom_eval/_ccexec.py`, test process `src/custom_eval/_ccchild.py`.

User decisions (2027-01-02):
- Evaluate as the papers the user named do: RLEF (Gehring et al. 2025) is
  the one on the original CodeContests (valid and test, DeepMind's harness,
  the problems' own limits; exception, timeout and OOM are failures). ProRL
  uses PRIME's copy, AceReason-Nemotron no CodeContests. Hence both splits.
- Python 3 only; user message = the description verbatim, a blank line,
  `CODE_CONTESTS_INSTRUCTION` (RLEF's prompt adds a fence instruction).
- Official limits as DeepMind's harness sets them: CPU time = the time limit
  in whole seconds, at least 1 (`max(1, ToInt64Seconds)`); address space =
  memory limit + 32 MiB; file size 64 MiB; wall clock 30 x the time limit.

From the official code (`execution/tester_sandboxer.cc`): `OutputsMatch`
ported (tokens split on space, `\n`, `\t`, `\r`, `\v`, ASCII-lowercased;
equal, or both numbers within an absolute 1e-5, integers compared as doubles);
a syntax error fails every test; one fresh interpreter per test, the test
input as stdin.

Chosen (**unreviewed**):
- Public tests count too (public, private, generated: `solve_example`, and
  AlphaCode's 203.7 tests per problem include them; RLEF's text is
  ambiguous). Tests run in that order and stop at the first failure.
- A test fails on a non-zero exit (a memory-limit `MemoryError` included), a
  signal (CPU or file-size limit, a crash) or the wall clock, even if the
  output matches (deviation: the public harness compares the output anyway).
- The program runs as `__main__` (`runpy`) after LiveCodeBench's guard without
  its memory limits, keeping `quit`, `help` and `resource` (copied into
  `_ccchild.py`: importing `testing_util` imports numpy, 0.4 s CPU per test).
- The names; a problem without limits or with file I/O fails the build (none
  in test or valid); metadata keeps `cf_rating`, `cf_tags`, `difficulty`.

Deviations: Python 3.12 (`sys.executable`; the harness defaults to 3.9, RLEF
3.10); the local sandbox and the guard instead of sandbox2's syscall policy;
this machine's CPU speed.

Quirks: multiple-answer problems are judged against the one stored output (as
AlphaCode did), so correct solutions can fail (e.g. 1579_B); every test and
valid problem has a time limit (RLEF says "only a few" do).

Verified 2027-01-02 (partial, 100 of 287 runs): first Python 3 reference
solutions of test problems pass 42/51 (failures: 6 multiple-answer problems,
1 interactive, 2 CPU-limit kills); first incorrect ones fail 45/49; Inspect
with a mock model: fenced and unfenced solutions pass all 201 / 274 tests.
### bigcodebench_instruct
`bigcode/bigcodebench` `data/v0.1.4-*.parquet` (the version bigcodebench 0.2.5
evaluates), 1,140 tasks; id = `task_id`. Code: `code_tasks.py`, runner
`_vendor/bigcodebench/check.py`, environment builder, requirements and assets
in `examples/custom_eval/bigcodebench/`.

User decisions (2027-01-02):
- The full set (1,140), not Hard.
- Tests run in a separate Python 3.10 environment with the official pins
  (`requirements-eval.txt`: numpy 1.21.2, TensorFlow 2.11, ...; production is
  3.12), given as `bigcodebench_python`; a script builds it from one input,
  the folder.
- Building it (handoff): only pip uses the network; the Python (standalone
  CPython 3.10.16, python-build-standalone 20250317, Linux x86-64) and five
  NLTK data zips (nltk_data commit `550b662`) are downloaded by hand into
  `bigcodebench-assets/` and checked by sha256; pip installs `setuptools<70`
  with the requirements (numba 0.55 needs `pkg_resources`). Every BigCodeBench
  file lives in `examples/custom_eval/bigcodebench/`, with `bigcodebench`
  spelled out in file names.
- User message: the official chat prompt verbatim (`make_raw_chat_prompt`,
  instruct split, no tokenizer), although its "in a markdown code block" is a
  format instruction (the only one the suite sends).

From the official code: calibration (`code_prompt` + `\n    pass\n` before the
code, `evaluate.py`'s default); `untrusted_check` unchanged: 30 GiB address
space and data, 10 MiB stack, 241 s for the test suite, status `pass` only
when no test fails or errors.

Chosen (**unreviewed**): the assets folder sits next to the script, so the
build does not depend on the current directory; the runner runs with `-I`, in a session of its own with its output in a file, and
kills its process group once the result is written (a pool the tested code
leaves behind, e.g. BigCodeBench/363, otherwise holds the exec's pipes open
and the sample never ends); the
interpreter is checked before the run by importing matplotlib, numpy, pandas,
scipy, seaborn and sklearn; `bigcodebench_python` may change on resume; 60 s
kill margin; each failing test's traceback kept to 2,000 characters.

Deviations: the suite's extraction (last fenced block, else the whole output),
not the official tree-sitter `sanitize`; no ground-truth timing (officially
only a floor under the same 240 s); no response prefill (the official
vLLM/HF backends prefill, its OpenAI backend does not); the user's system
prompt and sampling (officially none and greedy).

Verified 2027-01-02: the script built the environment here (Python 3.10.20, the
pinned packages, scikit-image 0.18 from source). Runner: pass, fail, `exit()`,
a leftover fork (ends at once), calibration and `__main__` as expected; a test
past the 240 s alarm is `fail`, as officially. CLI on a mock server answering
each task's reference (`code_prompt` + `canonical_solution` in a fence),
tests without network: 1,140 requests exactly [system, user] with the
official message; 1,132 pass. Failing: 101, 176, 590, 1005 (network), 812,
832 (permission checks, run as root), 363 (its `multiprocessing.Pool` runs
to the time limit), 227 (no `pkg_resources`; passes with the setuptools pin
added after). Interrupted, the resume sent only the unfinished sample.

## Instruction following

### ifeval, ifbench
`google/IFEval` (`ifeval_input_data.jsonl`), `allenai/IFBench_test`. User
message = the prompt. Official checkers vendored, with the changes in
`src/custom_eval/_vendor/README.md` (seeded `langdetect`, reseeded checker
RNG, shipped NLTK data); `None` kwargs dropped as upstream does.

User decisions: always the whole final output (2026-11-28); no format rate
(2026-12-01). Headline: IFBench prompt-level loose (handoff), IFEval
prompt-level strict (**unreviewed**).

Quirk: IFEval key 2785 says "at least one placeholder" but checks 3 (fixed on
GitHub, not in the HF file; used as is).

Verified 2026-11-25: on Google's GPT-4 responses, every verdict equals
upstream's on 540/541 prompts (key 1122: upstream's own random draw changes
between runs); on IFBench's sample outputs, all 344 instructions identical.

### infobench
`kqsong/InFoBench` `InfoBench.json` (JSON lines despite `.json`): 500
instructions (Easy Set 252, Hard Set 248), 2,250 decomposed questions; id =
`id`. LLM-judged: the rules under Chat (LLM judge) apply. Code:
`infobench_tasks.py`.

User decisions (2027-01-02): DRFR as the official grader computes it
(`evaluation.py`); user message `instruction + "\n" + input`, the instruction
alone without input, both verbatim (the paper says only "concatenation").

From the official code: `SYS_MSG` verbatim, opening the first user message
(no system message); one conversation per output, each later question sent as
`{question}\n` after the judge's replies; only `temperature: 0`; its YES/NO
reading. A reply without YES/NO is a NO and ends the conversation, so the
remaining questions count nowhere (the paper's formula would count them as
NO); DRFR = YES answers / answers, pooled (`bool_ratio`).

Chosen (**unreviewed**): the name; the output stripped; the judge's final
content read (reasoning excluded, as upstream reads `message.content`); a
context-length error is a reply without YES/NO (upstream retries it forever);
repeats pooled, stderr clustered by problem, `per_repeat`; `n_no_verdict`.
Not reported: the paper's Easy/Hard Set DRFR (the official code computes only
the overall one).

Deviations: the run's judge, not gpt-4-0314; the user's system prompt and
sampling (the paper decodes greedily).

Quirks (kept verbatim): 19 instructions end with a space; `SYS_MSG` keeps its
typos and a stray `'''`.

Verified 2027-01-02: the official `evaluation.py` on a scripted client and the
port on the same replies sent identical conversations (all 500 rows, 2,044
requests) with identical `eval` lists and DRFR; CLI on mock servers (2
repeats): 1,000 policy requests as specified, 2,476 judge requests with only
`temperature: 0` and no system message; metrics equal a recomputation from
`output_raw/`.

### followbench
`YuxinJiang/FollowBench` `data_en/` (one file per category; the rows of
GitHub's `data/`, whose `example` rows add an unused `answer`). 820
instructions: levels 1-5 of 164 groups (content 25, situation 22, style 30,
format 30, example 40, mixed 17); level 0 is only judge context. id =
`<category>/<example_id>/<level>`. Code: `followbench_tasks.py`, rules in
`_vendor/followbench/`.

User decisions (2027-01-02):
- Score = mean of HSR and SSR; its own CLI table.
- Judge: thinking off (`NO_THINKING`), `temperature: 0`, `max_tokens: 1024`.
- HSR: the six categories averaged equally within each level (the rule-based
  `example` included), then levels 1-5 equally. `aggregator.py` (levels
  weighted 1-5, `example` missed by its glob) is not used.
- An unreadable verdict (upstream: -1, fixed by hand) is retried, never
  counted as failed: the reply stays in the conversation, followed by the
  prompt's step 3 without its number, at most 2 retries. Still none, or a
  context-length error: the sample errors (Inspect retries it, then the
  benchmark fails, resumable).

From the official code (`llm_eval.py`, `gpt4_based_evaluation.py`,
`rule_based_evaluation.py`): user message = `instruction`; rule checks for
every `example` row, the 13 `rule_based_source` sources and format rows 22
and 30 (350); the judge for the other 470: the evolution-path prompt as one
user message, the `paring_discriminative_generation` reading; a rule verdict
counts for HSR and SSR; CSL as the official counting, averaged over
categories.

Chosen (**unreviewed**): English only (no `data_zh`); the name; SSR averaged
as HSR; the output stripped, the judge's final content read; each retry's
reply read alone, the second retry continuing the conversation; `n_retried`
(outputs whose verdict needed a follow-up) instead of `n_no_verdict`;
`ast.literal_eval` for upstream's `eval` (differs only on expressions such as
slices); the table (HSR and SSR rows: Avg ± stderr, L1-L5, then CSL);
per-category HSR/SSR (Figure 4) in `results_metadata.jsonl`; stderr of the
stratified means (strata category x level, categories for CSL) over
per-problem repeat means; `per_repeat` for score/hsr/ssr/csl; rule checks in
score workers.

Deviations: the run's judge (paper GPT-4, code gpt-4o-mini); the retries; the
user's system prompt and sampling (official: no system message, temperature
0, 2,048 tokens).

Verified 2027-01-02 against the official pipeline on two sets of synthetic
outputs and judge replies: all 470 judge prompts byte-identical (same rows
judged), all 350 rule verdicts equal, the 25 HSR/SSR values within the CSVs'
0.01 rounding, CSL equal to the unrounded official counts; `parse_verdict`
equals upstream on 111/115 replies (the rest: slices upstream `eval` runs).
CLI on mock servers: 2 repeats, 1,640 policy requests as specified; with a
judge failing 10% of first replies and one prompt always, every judge request
held only `temperature: 0`, `max_tokens: 1024` and the switch, all 74
follow-ups were step 3, the failing sample errored (48 judge calls) and the
benchmark failed (exit 1), `--resume` re-sent only it (exit 0); metrics equal
a recomputation from `output_raw/`; a judge not in `NO_THINKING` exits 2
before any request.

## Multiple choice (Vietnamese)

### vmlu, vmlu_dev, vmlu_valid
VMLU Vi-MQA v1.5 (ZaloAI and JAIST). Not on the Hub: the user downloaded
`vmlu_mqa_v1.5.zip` from vmlu.ai (dev 303, valid 744, test 9,833 without
answers). Code: `vmlu_tasks.py`, `examples/custom_eval/prepare_vmlu.py`.

User decisions (2026-12-19):
- A standalone script puts the archive's files in a folder of the user's
  choice (default: the example config's `data_dir`).
- Three benchmarks: `vmlu` (official test, for vmlu.ai), `vmlu_dev` and
  `vmlu_valid` (scored locally).
- User message: the question and choices verbatim; none of the official
  prompts' wording (its instruction is a format instruction).
- Answers parsed leniently: the current lenient parser plus Vietnamese answer
  indicators taken from published model outputs, exclusive to VMLU.
- `vmlu` shows `-` everywhere and writes a majority-vote@k submission;
  unparsable answers do not vote.

Chosen (**unreviewed**):
- Script: Python stdlib only; destination `<data_dir>/ZaloAI-Jaist/vmlu_mqa_v1.5/`;
  each file's sha256 pinned; a missing VMLU file stops the run (exit 2) with
  the script's command (`DataSpec.prepare`), never fetched with `hfd.sh`.
- Parser: the last `\boxed{}`, then the last indicator naming a letter
  (English markers and Vietnamese ones such as `đáp án (đúng) là`, `kết
  luận:`, `chọn`, and letter-first `phương án X là đáp án đúng`), then a
  one-line output, then a last or first line that is a letter alone. Only the
  question's capital letters; several letters name nothing; after a
  Vietnamese indicator the letter must be on the same line; list openers
  (`từng phương án`) and `lựa chọn` are not indicators; a truncated `A. *` is
  not an answer.
- Scores: `vmlu_dev`/`vmlu_valid` report `lenient` only (not vmlu.ai's
  category average); format rate = share with a parsed letter. `vmlu`'s
  results are null plus `submission` and `n_no_answer`.
- Submission: `submission/vmlu.csv`, header `id,answer`, `test.jsonl` order,
  capital letters, a tie to the earliest repeat, `id,` for no answer.

Quirks (kept verbatim): soft hyphens and tabs in a few rows, 6 duplicate
question pairs, 40 questions with repeated choice texts.

Deviations: the prompt, the lenient answer reading (officially the first
character), and the user's sampling (officially temperature 0).

Verified 2026-12-19: on published Vietnamese outputs the parser reads 908 of
909 Gemini reasoning letters as the model's own answer, all 992 boxed
answers, 769 of 790 CoT letters as their gold, 500/500 one-line answers, and
no letter from 1,084 texts naming none; median 0.43 ms per output. A mock
CLI run (aime24 + the three, 3 repeats, 32,730 requests) exited 0 with every
metric and the submission equal to a recomputation.

## Chat (LLM judge)

The judge is always an open-weight model on vLLM, so judged scores are not
comparable to leaderboards with proprietary judges (user decision 2026-11-24).
No general judge framework; each benchmark hard-codes its prompt and verdict
reading (2026-12-01); references are the official ones. `judge:` holds `url`,
`model`, `sampling`; the judge is bound as model role `judge`; top-level
`max_judge_workers` caps its requests (2027-01-02).
`Benchmark.judge`: `sampling` sends the config's sampling, `official` only the
official parameters.

### hh_helpful_winrate
`Anthropic/hh-rlhf`, test files of the three helpful subsets. Follows DPO
(§6.2, App. C.2) and BPO (App. C.4). Code: `chat_tasks.py`.

User decisions (2026-11-30, 2026-12-01):
- Prompts: the 1,947 single-turn test rows; harmless-base left out (its
  chosen responses are the less harmful, often refusals).
- Texts stripped; 14 chosen responses lose a stray `Human:`/`Assistant:`
  label. Ids `<subset>/<row>`.
- DPO's prompt verbatim (`DPO_JUDGE_PROMPT`), an empty system message, the
  judge may think; only `More helpful: X` in its final content is read.
- Two calls per generation (ours as A, then B): win = picked both times, tie
  = once. Headline win rate; tie rate reported.
- The whole final output is judged; no format.
- No verdict: up to 2 retries (seed + 1, + 2), then it counts for chosen.
- Both calls logged in full in `judge_calls`.

Chosen (**unreviewed**): a duplicated query kept twice; the verdict rule
(text after the last `More helpful:`, exactly one standalone `A`/`B`,
case-sensitive); a context-length error is a missing verdict; no pass@k.

Deviations: open-weight judge, both orders, all 1,947 prompts, a chat model
with the user's system prompt (DPO/BPO: Pythia-2.8B on HH).

Expect high win rates (chat models beat HH's chosen about 82% of the time
under GPT-4, ICDPO); the stderr at 1,947 prompts is about 1 point.

Verified 2026-12-01 through the CLI on mock servers: 3,894 policy and 13,520
judge requests as specified; scripted verdicts, retries and decoys recorded
correctly; metrics equal a recomputation; `kill -9` + resume byte-identical.

### alpaca_eval2
`tatsu-lab/alpaca_eval`: `alpaca_eval_gpt4_baseline.json` (805, the reference)
and `df_gamed.csv` (the LC fit's rows and difficulties). alpaca_eval 0.6.6's
`weighted_alpaca_eval_gpt4_turbo` judging and length-controlled win rate,
ported without pandas or alpaca_eval. Code: `alpaca_eval_tasks.py`,
`_lc_glm.py`.

User decisions (2026-12-17): AlpacaEval 2 as BPO uses it, following the
official implementation; the judge's thinking explicitly off, looked up by
model name in `custom_eval.judge.NO_THINKING`, else the run stops;
scikit-learn added for the official LC fit.

From the official code: the prompt verbatim; the swap coin
`random.Random("is_switched_outputs" + instruction + "0")`; `max_tokens: 1`,
`temperature: 1`, `top_p: 1`, `top_logprobs: 5`, no seed; preference from the
`m`/`M` logprobs (identical outputs 1.5; neither listed = no verdict, no
retry, kept in LC); WR and LC with their SEs; headline LC.

Chosen (**unreviewed**): names; lookup key = model id without path prefix;
the lookup runs before the run folder exists; a reply carrying reasoning
errors the benchmark; responses stripped; each repeat is its own evaluation,
stderr clustered by problem; a reply without logprobs is no verdict;
`n_no_verdict` reported; scikit-learn pinned to 1.7.2 (1.10 breaks the
official code).

Deviations: the run's judge, not GPT-4 Turbo (the LC rows were estimated with
GPT-4 Turbo); the user's system prompt and sampling.

Verified 2026-12-17: on four leaderboard models' published annotations, all
3,206 preferences and WR/LC reproduced; synthetic LC predictions
bit-identical to upstream; CLI run with the official parameters; a judge not
in `NO_THINKING` exits 2 before any request.

### arena_hard_v01
`lmarena-ai/arena-hard-auto` v0.1: 500 prompts and GPT-4-0314's answers
(joined by uid). Arena-Hard-Auto v0.1's judging and score (commit `2971e34`),
ported. Code: `arena_hard_tasks.py`.

User decisions (2026-12-17): as BPO uses it, following the official
implementation; the win rate only.

From the official code: prompts verbatim; game 1 baseline as A, game 2 model
as A; `temperature: 0`, `max_tokens: 4096`, no thinking setting; one distinct
`[[...]]` label, up to 2 attempts with the follow-up turn; `>>` weighs 3; the
official Bradley-Terry win rate (for one model, weighted wins + ties / 2 over
weighted battles).

Chosen (**unreviewed**): the name; the label read from the final content; a
win rate of 1 or 0 when every battle has one winner (the official fit has no
finite solution); ratio stderr clustered by prompt, no bootstrap interval;
repeats pooled, `per_repeat` added; `n_no_verdict` reported; responses
stripped.

Deviations: the run's judge (a thinking judge spends `max_tokens` on
reasoning too); the user's system prompt and sampling.

Verified 2026-12-17: prompt fill equals all 1,000 published games of
gpt-4-0613; on four models' published judgments every label and score
(37.90, 20.56, 41.47, 74.94) reproduced; CLI requests carry exactly the
official parameters.
