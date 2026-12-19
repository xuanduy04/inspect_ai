# Benchmark notes

What every benchmark's implementation decided that the user did not specify,
where it deviates from the official evaluation, dataset quirks, and what was
checked. `README.md` (the user guide) says *what* is scored; this file says *why*, and what is
still open.

Rules for agents:

- Read a benchmark's entry before changing it.
- When you add or change a benchmark, add or update its entry in the same
  commit: data source, every unrequested choice, every deviation from upstream,
  how you verified it (and the date).
- Items marked **unreviewed** have not been reviewed by the user. The user
  reviews them one benchmark at a time; record the decision here when they do
  (and drop the marker).

## Suite-wide (every benchmark)

Definitions are in `README.md` ("How answers are scored"). Choices behind them,
**unreviewed** unless a user decision is noted:

- Answer formats. User decision (2026-12-01): the `answer` config key (the
  run's `[open, close]` answer markers) is deprecated, since only math used
  it in its score. Each kind of benchmark now reads one fixed format: math the
  last `\boxed{}` (braces balanced, so `\boxed{\frac{1}{2}}` works; an
  unterminated last `\boxed{` means no answer), code the last fenced code
  block, IFEval/IFBench the whole final output. Not specified, chosen
  (**unreviewed**): "deprecated" means a config may still hold `answer`, with
  any value; it is ignored, a warning is printed, and `--resume` no longer
  compares it.
- Format rate. User decision (2026-12-01): math counts outputs with a
  `\boxed{}` (the ones `strict` reads); code counts outputs with
  "2 ```` ``` ```` brackets"; IFEval/IFBench have none, shown as `-` in the
  table like their lenient column (`null` in `results_metadata.jsonl`). Not
  specified, chosen (**unreviewed**): code's two fences are two *lines*
  containing ```` ``` ````, the fences the code extraction uses, so the rate
  counts exactly the outputs whose code is taken from a fenced block (a single
  line holding two ```` ``` ```` does not count). Code keeps its single
  `pass` score: the user left a code lenient score open.
- Reasoning (`reasoning_content`, `<think>`) is never judged; only the final
  output is.
- Code extraction (all code benchmarks): the last fenced block of the final
  output (LiveCodeBench's `extract_code` rule), else the whole output as-is.
  Until 2026-12-01 the text between the run's answer markers, when present,
  was searched instead of the whole output. Measured 2026-11-25 on real
  chat outputs (see Code): a model that follows its solution with a usage
  example in another fenced block gets the example graded. That was 150 of
  328 HumanEval outputs of two Nemotron-4B fine-tunes and 667 of 4,056 MBPP+
  outputs of four chat models. EvalPlus's `sanitize` keeps the block that
  defines the function instead. User decision (2026-11-25): the rule stays.
  A graded block that is not the solution is a problem of the model's
  answer.
- Code execution: Inspect's `local` sandbox, `sys.executable`, LiveCodeBench's
  `reliability_guard` applied first (`src/custom_eval/_pyexec.py`). A program passes
  only if it prints a random token at the end, so code that calls `exit()`
  early never passes. For humaneval, mbpp and their plus versions the
  program runs in a fresh globals dict without `__name__`, as human-eval
  and EvalPlus run it (`exec(code, {})`). A model's own
  `if __name__ == "__main__":` block (its tests, `unittest.main()`, a demo)
  therefore does not run. This is the user's decision of 2026-11-25. Before
  it, programs ran as `__main__`, and 12 of 1,632 real HumanEval outputs
  failed or timed out only because of that. Re-checked after the change:
  - Those 12 pass (8 on humaneval_plus), and no other verdict changed.
  - The suite and EvalPlus now give the same verdict on 1,630 of the 1,632
    on the same code. The other 2 are the module-level doctests (see
    humaneval).
  - None of the 6,408 real MBPP/MBPP+ outputs has such a block.
  - Reference solutions, wrong solutions and early exits score as before.
- Repeats with a `seed`: repeat k sends `seed + k - 1`.
- End-to-end, checked 2026-11-25 (CLI on a mock server: aime24, humaneval and
  ifbench; 3 repeats; seed 5; a system prompt holding `{name}`, `{answer}`, a
  path and a newline):
  - All 1,482 requests carried exactly [system, user], with the system
    prompt verbatim and no Authorization header.
  - Each prompt got seeds 5..7. The sampling keys were sent as given
    (`top_k`, `chat_template_kwargs` in the body; `stop` as a list).
  - Every metric in `results.jsonl` (mean, clustered stderr, pass@3,
    per-repeat means, format and truncation rates) equals a recomputation
    from `output_raw.jsonl`.
  - Rerunning the same config sends no request and gives the same results.
    A changed system prompt is refused (exit 2); a changed URL resumes. After
    a resume, the `log` field is a `file://` URI instead of a path; nothing
    else changes. (That was before run folders, below: a rerun now starts a
    new run, and resuming takes `--resume`.)
- Run folders (2026-11-25, from the user's request that output dirs support
  launching many runs): each run writes to a new
  `<output_dir>/<exp_name>-<model>-<YYYYMMDD-HH_MM_SS>` folder, with
  `output_raw/<benchmark>.jsonl` instead of one `output_raw.jsonl` and
  `run.jsonl` instead of `run.json` (Inspect's own `logs/*.json` stay, as the
  user said). User decisions: resuming is `--resume <run folder>`; the time
  is local time (the user has no daylight saving, so local and UTC sort the
  same). Not specified, chosen: the model id is lowercased with every run of
  characters other than `a-z0-9` turned into one `-`; a name already taken
  in the same second waits for the next second; raw lines are repeat-major
  in dataset order, so line k is the same problem whatever `repeats` is.
  Checked on a mock server with the example config's values (aime24,
  humaneval, ifeval, math500):
  - 3 runs of one config launched at once got 3 folders; two took the next
    second. Sorted names follow creation order.
  - Every `output_raw/` file is in (repeat, dataset order), line 5 of
    `math500.jsonl` is the same problem in runs with 1 and 2 repeats, and
    every metric in `results.jsonl` equals a recomputation from those files.
  - A run killed with `kill -9` after 307 of 1,235 requests resumed with 949
    new requests and complete outputs. Resuming a finished run sends no
    request; `output_raw/` is unchanged and `results.jsonl` differs only in
    `log`. A changed system prompt, a folder holding no run, and a server
    serving another model are refused (exit 2) before any request.
  - `max_generation_workers: 100000` kept at most 1,000 requests in flight
    (2,470 queued), Inspect's HTTP pool size; with
    `INSPECT_HTTP_POOL_CONNECTIONS=5000` all 2,470 were in flight.
- HTTP pool (2026-11-25, user request): `max_generation_workers` also raises
  the client's connection pool to its own size (`pool_limits` in
  `model.py`; never lowered below Inspect's 1,000 or
  `INSPECT_HTTP_POOL_CONNECTIONS`). Mock server, 30 s per request, 2,470
  requests: 100000 workers put all 2,470 in flight; 256 workers, 256. Each
  request in flight holds a socket: under an open-file soft limit of 1,024,
  runs with 1,000 or 2,470 in flight failed with `OSError(24, 'Too many open
  files')` (one benchmark ended in `error`), one with 256 succeeded. So a
  node needs `ulimit -n` well above the requests in flight; the suite does
  not raise it.
- Concurrency (2026-11-24, from the user's request to separate generation and
  scoring pools): generation is capped by `max_generation_workers`, scoring
  by `max_score_workers` (math checks and IFEval/IFBench checks run in that
  many worker processes; code tests hold a scoring slot while their
  subprocess runs, and Inspect's `max_subprocesses` is set to the same
  value). Every sample may be active at once, so a sample being scored never
  holds a generation worker. Verified with a mock server (64 generation
  workers, fast generations): idle generation capacity while requests waited
  went from 34% to 6%; per-sample scores identical to before.
- Bug fixed 2026-11-25, reported by the user from the GPU server. Run from
  a terminal, every math and IFEval/IFBench sample failed with
  `ValueError: bad value(s) in fds_to_keep`; code benchmarks were fine.
  - Cause: Inspect's default display (Textual, used when stdout is a
    terminal) replaces `sys.stderr` with an object whose `fileno()` is -1.
    The first score-worker start launched multiprocessing's resource
    tracker, which passes `sys.stderr.fileno()` to `fork_exec`, and -1 is
    refused.
  - Fix: `configure_score_workers` starts the tracker, before the display
    starts.
  - Earlier checks missed it because they ran with `INSPECT_DISPLAY=none` and
    no terminal. Reproduced in a pseudo-terminal with the default display
    (aime24 and ifeval: `error` before, `success` after, with the same
    verdicts as without a terminal).
- Per-benchmark system prompts (2026-11-28, user request: run the general
  and the IF configs as one run, the IF benchmarks under their own prompt;
  the user chose this over running several configs at once). User
  decisions: `system_prompt` is renamed `default_system_prompt`;
  `benchmark_system_prompts` maps a benchmark's name, exactly as written in
  `benchmarks`, to its prompt, and any other key is refused; the four
  example configs are merged into `config.yaml` and `mistral_config.yaml`.
  User decision (2026-12-01): `mistral_config.yaml` is removed. With the
  answer-format change (see Answer formats) it got the same prompts as
  `config.yaml`, so the two files differed only in their names.
  Not specified, chosen: a `benchmark_system_prompts` value may be `null`
  (no system message), as `default_system_prompt` may; both keys must be
  unchanged to resume; the merged configs list the general benchmarks, then
  ifeval and ifbench. Each task now carries its own solver (`task_with` in
  `cli.py`) instead of one solver passed to `eval_set`. Checked 2026-11-28
  on a mock server with the real aime24, humaneval, ifeval and ifbench
  files, 2 repeats, seed 5:
  - Every generation in `output_raw/` carried its benchmark's prompt
    verbatim: aime24 the default (holding `{name}`, a path and a newline),
    humaneval none (`null`), ifeval and ifbench the IF prompt given once
    with a YAML anchor. Seeds 5 and 6.
  - Resuming the finished run sent no request. A changed
    `default_system_prompt` or `benchmark_system_prompts` was refused
    (exit 2), and so was a key not in `benchmarks` (before any request, no
    run folder).
  - A run folder made by the previous code is refused by the new code,
    because its `config.yaml` has `system_prompt`. With that key renamed in
    that `config.yaml`, a run killed with `kill -9` after 807 of 1,035
    requests resumed with the remaining 236: the old logs were reused.
  - The merged example configs give exactly the prompts and other values of
    the four files they replace.
- Command-line `-u`/`--url` and `-m`/`--model`, and the saved config
  (2026-11-28, user request). User decisions: the flags; a run folder's
  `config.yaml` holds the config the run used, with the overrides and the
  served model id (comments may go); `run.jsonl` is dropped, so resume
  checks the model through `config.yaml`. Resume behavior the user set: a
  moved server serving the same model resumes, a server serving another
  model is refused, and adding `model: <the same id>` resumes. Not
  specified, chosen: an override is applied before validation, exactly as if
  written in the file, so the file may leave `url` out when `-u` is given;
  `config.yaml` is written in `RunConfig` key order without comments (YAML
  anchors written out in full, multi-line strings as block literals) and is
  not rewritten by a resume; the refusal names both models
  (`changed: model (a -> b)`). Run folders made before this change whose
  config had no `model` are refused (`changed: model`) until `model: <id>`
  (the id in their `run.jsonl`) is added to their `config.yaml`. Checked
  2026-11-28 on mock servers with the real aime24 and ifeval files:
  - `-u` over a dead `url` in the file ran on the given server. The saved
    `config.yaml` held that URL and `model: mock/model`, no comments, and
    read back to the same config. The round trip was also tested on prompts
    with CRLF, tabs, trailing spaces, blank lines and unicode.
  - A run killed with `kill -9` after 393 of 571 requests resumed on another
    server serving the same model with the remaining 179; `config.yaml` was
    unchanged.
  - Resuming the finished run with `-m mock/model`, or with
    `model: mock/model` in the file, sent no request. A server serving only
    `other/model`, and `-m other/model` on a server serving both, were
    refused (`changed: model (mock/model -> other/model)`).
  - A file without `url` was refused without `-u` and ran with it; `-m`
    picked one model on a server serving two.
  - A run folder of the previous code (its `config.yaml` without `model`) was
    refused, and resumed with no request once `model: mock/model` was added.
- The URL as a positional argument (2026-11-28, user request):
  `custom-eval <config> [URL] [options]` does the same as `-u`. User
  decisions: positional arguments come before the options; giving both a
  URL argument and `-u` is refused at once. Not specified, chosen: the
  refusal is an argparse usage error (exit 2), raised before the config is
  read. Checked 2026-11-28: the argument and `-u` each reached the URL given;
  both together exited 2 with `give the URL either as an argument or with
  -u/--url, not both` and ran nothing.
- `max_generation_workers` capped (2026-11-28, user request): a run uses
  min(`max_generation_workers`, problems x repeats) as the model's
  `max_connections`, and so for the HTTP pool size (`pool_limits`); the
  judge check gets the same value. Not specified, chosen: the problems are
  summed over the run's benchmarks (every sample may be in flight at once,
  and no more can be); a resume counts every sample, not only the remaining
  ones; the saved `config.yaml` keeps the configured value. The datasets are
  now loaded before the model is connected (the URL and model are still
  checked first). Checked 2026-11-28 on a mock server (aime24 and ifeval,
  571 problems) through the logs' `max_connections`: 100000 with 1 repeat
  gave 571, with 2 repeats 1142, and 300 gave 300. Since 2026-12-01 the judge
  of a judged benchmark gets that value as its own cap on requests in flight
  (see hh_helpful_winrate).

## Math

All math benchmarks: user message = the problem verbatim; scored by Inspect's
own math checker (`inspect_ai.scorer._math`, sympy-based), not math-verify or
any model vendor's grader, so numbers can differ from published ones on
answers with unusual formats (**unreviewed**). Parses run in score worker
processes; each worker first parses and checks `\frac{1}{2}` to pay the lazy
sympy / latex2sympy2 imports, outside any timeout. One parse may then take
10 s; a timeout kills that worker and scores the answer wrong (a target
timeout errors the sample). An answer is checked in the worker call that also
parses the targets (every target in the suite parses in at most 0.12 s), so
parsed targets never cross processes: unpickling rebuilds a SymPy expression
evaluated (`Mul(-1, 2)` becomes `-2`), and the checker compares tuples, sets
and intervals structurally. Sending parsed targets to the workers (the
2026-11-24 pool change, fixed the same day) scored 12 MATH-500 gold answers
and HMMT Feb 2025 #10 wrong against themselves (`(-2,1)`, `3 \pm 2 \sqrt{2}`,
`x \in [-2,7]`, two roots).

Strict and lenient. User decision (2026-12-01): `strict` reads the last
`\boxed{}` (before, the run's answer markers); `lenient` is unchanged: the
`\boxed{}` answer if there is one, else Inspect's default extraction ("answer
is ...", last number) over the whole final output. The records below that
say "in the markers" used the markers configured then; the MathArena
comparison already used `\boxed{` `}`, i.e. today's rule. Checked 2026-12-01
on the real scorer (target 2): `\boxed{2}` scores 1/1 (strict/lenient),
prose "The answer is 2." 0/1, `<answer>2</answer>` 0/1, `\boxed{2}` then
`\boxed{3}` 0/0, an unterminated `\boxed{2` 0/1. The first four, as aime24
outputs through the CLI on a mock server, gave strict 25.00, lenient 75.00
and format 50.0 in the table, with the math system prompt of
`examples/custom_eval/config.yaml` sent verbatim.

Verified 2026-11-24, all 8 math benchmarks (783 problems): every gold answer
scores 1 strict and lenient in the markers (also as `$gold$` or
`\boxed{gold}` inside them), 0 strict and 1 lenient as `\boxed{gold}` without
markers, and a wrong answer scores 0; verdicts identical to the first
commit's in-thread checker. Common rewrites of the gold answers are accepted
(5193 of 5194: `\dfrac`, no `\left`/`\right`, no `\text{}`, no `^\circ`, no
spaces, `x = n`, `n.0`, prose or `\[...\]` around it). The miss is MATH-500
`test/precalculus/452.json`, gold `\text{(E)}`: a bare `E` or `(E)` parses as
Euler's number (`\text{E}` and `\textbf{(E)}` match). The CLI run on a mock
server also showed: reasoning holding another marked answer is ignored;
format and truncation rates, per-repeat means and pass@k come out as designed.

Re-checked 2026-11-25, from fresh downloads, every run through the CLI on a
mock server:
- Gold answers: same results. All 783 problems score as designed in 9 forms,
  including the gold only in `reasoning_content` or in a `<think>` block (0)
  and in an earlier marker pair (0). 3,067 of 3,076 rewrites are accepted;
  the misses are `\text{(E)}` and artificial `x = ` prefixes.
- Official verdicts on real outputs: MathArena's published outputs
  (`MathArena/<set>_outputs`, 22-67 models) for aime25, aime26, hmmt_feb25,
  hmmt_feb26 and hmmt_nov25, served as the completion, markers `\boxed{` `}`.
  On 25,518 outputs the strict verdict equals MathArena's on 25,378 (99.45%).
  MathArena accepts 138 that the suite rejects:
  - 56: no `\boxed{}` in the final output (strict needs the markers).
  - 17: hmmt_feb25 #10's two roots boxed separately (only the last box
    counts) or rewritten (see comma lists below).
  - 16: malformed `\begin{matrix}` boxes (Grok 3 Mini).
  - 13: an equation chain or formula in the box (`P-Q=7140-1200=5940`; a
    single `x = v` is accepted).
  - 11: 165 for aime26 #10, which MathArena accepts beside the official 156.
  - 10: Cardano forms for hmmt_feb26 #7 that exceed the 10 s budget.
  - 10: `79\%` for 79 (hmmt_nov25 #11 asks for x in "x% mercury").
  - 1 each: `√23−2√3`, read as `\sqrt23-2\sqrt3` (3√2); the expanded integer
    for `2^{25} \cdot 26!` (a target with a large factorial matches only
    structurally); a hedged text answer; an unparseable box; a wrong value
    MathArena accepted (0.568489 vs 0.568261).

  The suite accepts 2 that MathArena rejects: decimals to 10+ digits
  (`6.316624790\ldots` for `3+\sqrt{11}`; `6.3166` is rejected).
- OpenR1-Distill-7B's outputs from open-r1's lighteval details: 4 per
  MATH-500 problem, 64 per AIME problem, reasoning inline in `<think>`.
  - AIME24/AIME25, 3,264 outputs: every verdict equals "the last `\boxed{}`
    after `</think>` is the gold integer". lighteval's stored per-problem
    counts match no extraction rule (aime25 #18: 11/64 vs 57/64), so they
    were not used.
  - MATH-500, 1,999 outputs: on the same extracted answer, the suite and
    math-verify 0.9.0 agree on 1,963. The suite rejects 33 correct answers:
    base-n answers without the subscript (`204` for `204_5`; 19, from 5 of
    MATH-500's 6 such golds), `[-2, 7]` for `x \in [-2,7]` (4), `10\%` for a
    "by what percent" question (4), `E` for `\text{(E)}` (4), `(3/2, -13)`
    (1), and `-2, 1` for `1,-2` (1). math-verify rejects
    `12^{\mathrm{th}}` for 12 (3), which the suite accepts. The 2,000th
    output errored (the `check_answer` bug below).
    With the math500 extra targets (see math500), on all 2,000 outputs, the
    two agree on 1,988: 24 of the 33 now pass; the suite still rejects
    `[-2, 7]` (4), `10\%` (4) and `(3/2, -13)` (1).
- Comma lists: elements are compared structurally, not by value
  (`\frac{\sqrt{17}-1}{2}` matches `\frac{-1+\sqrt{17}}{2}` alone, not in a
  list; `(3/2, -13)` fails where `(\frac{3}{2}, -13)` passes). Lists of plain
  numbers are ordered (`5,3` fails for `3,5`; MATH-500's "find all" golds
  `1,-2` and `-2,1` are affected); lists with LaTeX are not
  (`-\sqrt{2}, \sqrt{2}` passes for `\sqrt{2}, -\sqrt{2}`).
- Bug fixed 2026-11-25 (`check_answer`), at the user's request. The checker
  raised `_MathLimitError` instead of returning a verdict in two places
  outside the `try` that turns its parse and limit errors into a status:
  - the size check on the whole output (over 1,000,000 characters);
  - the fallback that retries an unmatched prose answer's other candidates
    (one over 4,096 characters, or nested too deeply).

  `_check` caught only `TimeoutError`, so the sample errored. Its retries
  regenerated the answer (the same one, with a seed), and then the benchmark
  ended in `error`. That happened on 22 of the 31,374 real outputs above: long
  outputs without a final-answer marker, checked whole on the lenient path
  with the reasoning left in the content. Every run holding one reported its
  benchmark as `error`. `check_answer` now turns these errors into the
  checker's own statuses (`answer_limit`, `answer_parse_error`), so the answer
  scores wrong. Inspect 0.3.291 and 0.3.292 have the same gap in their own
  `math()` scorer.

  Re-running all 8 real-output runs: every benchmark succeeds, and the 22
  outputs score 0 (`answer_limit`). Every other score is unchanged. Two
  hmmt_feb26 #7 answers went from `answer_timeout` to `incorrect` (0 both
  times) because their check finished within the 10 s budget this time.

### math500
`HuggingFaceH4/MATH-500`, `test.jsonl`; id = `unique_id`. Gold answers
checked 2026-11-24 (see Math). The file is byte-identical to PRM800K's
`prm800k/math_splits/test.jsonl` (sha256 = its Git LFS oid; 2026-11-25).

Extra accepted answers, added 2026-11-25 at the user's request (a deviation
from the official evaluation): `MATH500_EXTRA_TARGETS` (`math_tasks.py`)
gives 9 problems, whose gold's notation makes the checker reject correct
answers, more targets; a match with any target counts.
- Base n. The checker reads an unbraced subscript as Python's digit
  separator (`52_8` is 528) and drops a braced one (`52_{8}` is 52). Against
  the 5 unbraced golds (`52_8`, `40_9`, `2516_8`, `204_5`, `4343_6`) the bare
  digits and the braced form failed: the extra is the bare digits. The
  braced `4210_{5}` reads as 4210, so `4210_5` failed: the extra is
  `4210_5`. Side effects: a wrong base in braces (`52_{10}`) passes, as it
  already did for `4210_{5}`; `42105` passes for `4210_{5}`, as `528`
  already did for `52_8`.
- `1,-2` and `-2,1` (intermediate_algebra/1388, /1102, "enter all such
  integers"): a list of plain numbers is compared in order; the extra is the
  other order.
- `\text{(E)}` (precalculus/452, "enter the letter"): a bare `E` failed (it
  is Euler's number); the extra is `E`, which also accepts `e`, `\mathrm{e}`
  and `\exp(1)`, not `2.718`.

Left out, because any extra target would also accept a plausible wrong
answer:
- algebra/101, `x \in [-2,7]` ("interval notation"; read as an interval): a
  plain `[-2,7]`, `(-2,7)` and `-2,7` all read as the pair (-2, 7), so a
  `[-2,7]` target also accepts the open interval.
- prealgebra/1233, gold `10` ("by what percent"): `10\%` reads as 0.1, so a
  `10\%` target also accepts `0.1`.

**Unreviewed**: the table the user approved also had algebra/101 (extra
`[-2,7]`) and, for `4210_{5}`, the extra `4210`, which changes nothing; both
were changed as above when the checks found this.

Each gold is stored with its extras: the build fails if a gold changes or an
id is missing. Problems outside the table keep a string target; the 9 have a
list in the outputs.

Verified 2026-11-25: every gold and extra scores correct, and wrong answers
(`42` for `52_8`, `4201_5` for `4210_{5}`, `1,2`, `D`) stay wrong (tests).
Through the CLI on a mock server: the gold-answer run (7,500 outputs, 15
forms per problem) has 0 errors and the verdicts of the run with the
approved table: every form as designed, and of the rewrites only the 8
artificial `x = ` prefixes fail (the `(E)` rewrite now passes).
OpenR1-Distill-7B's 2,000 outputs (see Math), against the run without the
table: 0 errors, and exactly 24 verdicts change, all 0 to 1, all on table
problems and all correct per math-verify.

### aime24, aime25
`HuggingFaceH4/aime_2024` and `yentinglin/aime_2025` (`data/` only; `part1/` and
`part2/` are its halves). Gold answers checked 2026-11-24 (see Math).
Checked 2026-11-25:
- aime24's answers equal MathArena's `aime_2024_I`/`II` by value. 7 golds
  have a leading zero (e.g. `025`); `25` scores correct.
- aime25's answers equal MathArena's `aime_2025` (id k is their k+1). Its
  statements omit the figures (TikZ/Asymptote) that MathArena's include, and
  have small typos (`lie that order`, `Let $k$ be real numbers`).

### aime26, hmmt_feb25, hmmt_feb26, hmmt_nov25
MathArena datasets (`MathArena/aime_2026`, `hmmt_feb_2025`, `hmmt_feb_2026`,
`hmmt_nov_2025`); id = `problem_idx`. HMMT answers are LaTeX expressions (e.g.
`2^{25} \cdot 26!`, `74^\circ`, two roots separated by a comma);
`hmmt_feb26` has 33 problems, MathArena's selection of final-answer problems.
License CC BY-NC-SA 4.0.
Verified 2026-11-23: every gold answer, wrapped in the markers, scores 1 strict
and lenient; equivalent forms were also accepted (`74` for `74^\circ`, roots in
the other order, `\frac{17}{2}` for `8.5`, `33,124,147`). Re-checked
2026-11-24 after the worker fix (see Math).
Re-checked 2026-11-25 against MathArena's graded outputs (see Math).
- Some of MathArena's hmmt_nov25 #20 output rows were graded against a
  typo'd gold (`\frac{sqrt{7} + 1}{2}`); the dataset's gold is right.
- The official answer to aime26 #10 is 156 (AoPS); MathArena also accepted
  165.

### beyondaime
`ByteDance-Seed/BeyondAIME`, 100 problems, integer answers. The dataset has no
id column: id = row position in `data/test.parquet` (the rows are sorted by
answer) (**unreviewed**). Verified 2026-11-23: all gold answers score 1.
Re-checked 2026-11-25: all 100 answers are integers (3 to 33,124,147). No
graded model outputs are published for it; its integer path is the one
verified on the AIME outputs (see Math).

### minerva_math
`zwhe99/simplerl-minerva-math` (`data/`, split `test`), 272 problems. id =
`idx` (0..271, the row position); user message = `problem`, target =
`answer`, both verbatim (3 problems also get extra targets, below).

Source. User decision (2026-12-19): implement Minerva and OlympiadBench as the
SCPO paper (NeurIPS 2026, `peter-peng-w.github.io/scpo`) evaluates them, i.e.
its subsets and its actual evaluation copies, not a lookalike copy. Grading and
features (auto download) follow the other math benchmarks; whatever cannot
follow them goes to the user.
- SCPO (§4.1) takes its six benchmarks "Following DeepMath [19]" and cites
  Minerva [26] (Lewkowycz et al. 2022, the Minerva paper) and OlympiadBench
  [15] (He et al., ACL 2024).
- DeepMath's README (Evaluation table, `zwhe99/DeepMath` `main`, read
  2026-12-19) evaluates MinervaMath with `--data_id
  zwhe99/simplerl-minerva-math --split test`. Its `uni_eval.py` reads
  `problem` as the problem and `answer` as the gold.

The set is the Minerva paper's OCWCourses (§2.4, App. F): 272 problems from 9
MIT OpenCourseWare courses, 191 numeric and 81 symbolic. Checked 2026-12-19:
- The `type` column holds the course. Its counts equal the paper's Table 10
  (97 solid-state chemistry, 53 astronomy, 48 differential equations, 26
  dynamics and control, 18 microeconomics, 11 relativity, 11 physical
  chemistry, 5 ecology, 3 information and entropy).
- `answer` equals the last `\boxed{}` of `solution` on all 272.
- `math-ai/minervamath` holds the same problems and answers in the same order
  (its #86 answer lacks the trailing newline).

Not specified, chosen (**unreviewed**): the name `minerva_math`, after the
evaluation copy's id; no metadata (the course) is kept.

Deviation from the official evaluation. Minerva's own grading (App. F.5,
Listing 4) removes units from a fixed list, compares numbers with
`numpy.isclose` (relative 1e-5; within 1% of their mean near zero), and
compares symbolic answers by SymPy equality, by per-problem answer types this
copy does not have. Inspect's checker compares numbers within a relative
1e-10. So an answer rounded otherwise than the gold (`2.778e-6` for
`2.7778e-6`) scores wrong here and right there.

Verified 2026-12-19, every gold through the real scorer, before the extra
targets (below):
- 270 golds score 1 strict and lenient as `\boxed{gold}`, 0 strict and 1
  lenient in prose without a box, and a wrong answer scores 0/0. The
  exceptions were #72 and #269.
- The 58 golds in e-notation (`4.5e33`) accept `4.5 \times 10^{33}` (also
  followed by a unit, `\mathrm{~cm}`) and `4.5 \cdot 10^{33}`. The 129 plain
  numbers accept a unit after them (`1.6 \text{ cm}`, `1.6 \mathrm{~cm}`).
- Golds in unusual notation accept the usual LaTeX: `-\frac{1}{3}` for `-1./3`
  (#38), `-\frac{3}{2}` for `-3./2` (#49), `e^{a t}` forms for `\exp{a*t}`
  (#71, #95), `\arcsin\left(1.3 \sin \theta_w\right)` for
  `\arcsin{1.3 \sin{\theta_w}}` (#35). Not #5 (below).
- Through the CLI on a mock server: see olympiadbench.

Extra accepted answers, added 2026-12-19 at the user's request ("add extra
accepted answers like MATH-500", after these golds were escalated):
`MINERVA_MATH_EXTRA_TARGETS` (`math_tasks.py`), a deviation from the official
evaluation, with MATH-500's rules (see math500). Each extra is the gold in a
notation the checker reads; the extras are **unreviewed**.
- #269, gold `E_{1},E_{2}` ("list the possible result(s) of your
  measurement"). The checker cannot parse a braced subscript on `E` or `e`
  (`E_{1}`; `F_{1}` and `x_{1}` parse), so the target did not parse, the
  sample errored and `minerva_math` ended as `error` in every run. Extra
  `E_1,E_2`: `E_1, E_2` scores 1; `E_1`, the expectation value and a third
  result score 0. `E_{1}, E_{2}`, the gold's own notation, still cannot be
  parsed as an answer and scores 0; no target can change that.
- #72, gold `x_{0} \cos (\omega t)+$ $\dot{x}_{0} \sin (\omega t) / \omega`
  (a stray `$ $`), so the answer without it scored 0. Extra: the gold without
  it. `x(t) = x_0 \cos(\omega t) + \frac{\dot{x}_0}{\omega} \sin(\omega t)`
  scores 1. The answer with `x_0` for `\dot{x}_0`, without `/\omega`, with
  `\omega \dot{x}_0`, with sin and cos swapped, or with a minus sign scores 0.
- #5, gold `np.arcsin(10/13)` (NumPy notation; the question asks for the
  answer "in terms of inverse trigonometric functions"), so
  `\arcsin\left(\frac{10}{13}\right)` scored 0. Extra: that. `\arcsin(10/13)`,
  `\sin^{-1}\left(\frac{10}{13}\right)`, `\arcsin\left(\frac{1}{1.3}\right)`
  and `\theta_c = \arcsin\left(\frac{10}{13}\right)` score 1; `\arccos`,
  `\arctan`, `\arcsin\left(\frac{13}{10}\right)`, `\arcsin(1.3)` and
  `\frac{10}{13}` score 0. `\arcsin\left(\frac{10}{13}\right)^{\circ}` scores
  1: the checker ignores `^\circ` everywhere (`74` = `74^\circ`).

Each gold is stored with its extras: the build fails if a gold changes or an
id is missing. The 3 problems have a list target in the outputs.

### olympiadbench
`zwhe99/simplerl-OlympiadBench` (`data/`, split `test`), 675 problems. id =
OlympiadBench's own `id` (the file is sorted by it). User message =
`question`, verbatim; `context` is empty in all 675 and DeepMath does not send
it. Target = the single element of `final_answer`, verbatim with its `$`
delimiters; the build fails on any other count, like DeepMath's `assert`. 7
problems also get extra targets (below).

Source: as minerva_math (user decision 2026-12-19). DeepMath's README evaluates
OlympiadBench with `--data_id zwhe99/simplerl-OlympiadBench --split test`;
`uni_eval.py` reads `question` and `final_answer`. The subset is OlympiadBench's
open-ended, text-only, English math competition problems (`OE_TO_maths_en_COMP`
in the official release).

Differences from the official release (`Hothan/OlympiadBench`,
`OlympiadBench/OE_TO_maths_en_COMP/`, 674 problems; checked 2026-12-19):
- The same problems in the same order, plus #1965 (a functional equation with
  a prose answer), which the official release no longer has.
- 15 relay statements (#2720-2724, 2726-2731, 2856, 2857, 2859, 2860) say
  `Let $T=T N Y W R$` ("the number you will receive" from the previous relay
  problem), so T is never given. The official release states a value instead
  (`Let $T=7$` for #2723), or, for #2720, whose answer (0) does not depend on
  T, "Let T be any number you want".
- #2817's gold is `$44^{\circ}$` here, `$44$` with unit `$^{\circ}$` there.
- The other shared fields (solution, answer type, unit, `error`, subfield,
  ...) are equal. `math-ai/olympiadbench` has the official 674 (same ids, same
  order), `knoveleng/OlympiadBench` DeepMath's 675.

Not specified, chosen (**unreviewed**): the name `olympiadbench`; no metadata
is kept.

Units: 8 problems have a `unit` that the gold leaves out (#2253: `45`, unit
`minute`). The question is sent as is, as DeepMath does. Answers with their
unit in LaTeX matched in every case tried (`45 \text{ minutes}`,
`166 \mathrm{~cm}^{2}`, `\frac{41}{12} \text{ km}`), except #2592's `%`
(below).

Deviations from the official judge (OpenBMB/OlympiadBench
`inference/code/math_judger.py`, `main`, read 2026-12-19). It splits both
answers at commas and pairs the elements in any order. Numbers match within an
absolute tolerance (`precision`, default 1e-8; the dataset's `error` field
holds per-problem tolerances, 0.1 for #2592), and also against the gold ÷100
and ×100. Inspect's checker instead:
- compares lists of plain numbers in order. 55 of the 93 golds with a
  top-level comma accept their elements in the gold's order but not reversed
  (`5, 3, 1` for `1,3,5`), as MATH-500's `1,-2` did.
- compares numbers within a relative 1e-10. #2592 asks for r in an r% rate,
  "correct to one decimal place" (gold `4.2`, unit `%`, `error` 0.1). It
  rejects `4.2\%`, which reads as 0.042, as MATH-500's `10\%` does.

Verified 2026-12-19, before the extra targets (below):
- Every gold through the real scorer: 667 of 675 score 1 strict and lenient
  as `\boxed{gold}` with its `$` removed, 0 strict and 1 lenient in prose
  without a box, and a wrong answer scores 0/0. The 8 exceptions are the 7
  problems of the extra targets and #1965. With the `$` kept inside the box,
  19 lists of `$...$` parts fail.
- Through the CLI on a mock vLLM server, minerva_math and olympiadbench
  together. Setup: an empty data dir, `PATH_TO_CUSTOM_HFD` set to a stub that
  logs its arguments, 2 repeats, seed 5, a system prompt holding `{name}`, a
  path and a newline, every problem answered with `\boxed{gold}` (`$`
  removed).
  - Both repos were fetched with `<repo> --dataset --local-dir
    <data_dir>/<repo>`, and `data/test-00000-of-00001.parquet` was read.
  - All 1,930 requests carried [system, user], with the system prompt verbatim
    and seeds 5 and 6, and no Authorization header.
  - Every sample scored as above: minerva_math #72 and olympiadbench's 7 score
    0. #269 and #2045 error in both repeats (20 requests each, from the
    retries), so both benchmarks end as `error` with that target's parse
    error, and the run exits 1.

Extra accepted answers, added 2026-12-19 at the user's request (as
minerva_math): `OLYMPIADBENCH_EXTRA_TARGETS` (`math_tasks.py`), with
MATH-500's rules. Each extra is the gold in a notation the checker reads; the
extras are **unreviewed**.
- 6 golds list their answers as separate `$...$` parts (#1664 `$69$,$84$`,
  #2338, #2340, #2490, #2950 `$(-6,6)$, $(2,6)$`) or with a stray `$` (#2349
  `$221,$8$`), so the list without the `$` (`69, 84`) scored 0. Extra: that
  list. A missing, changed or extra element still scores 0, and so does
  another order, as for every list (see the deviations above).
- #2045, gold `$t(0,4]$` ("determine all positive real numbers t";
  `t \in (0,4]` without the `\in`): the target did not parse, the sample
  errored and `olympiadbench` ended as `error` in every run. Extra `(0,4]`:
  `(0, 4]` and `t \in (0,4]` score 1; `(0,4)`, `[0,4]`, `0<t<4`, `t < 4` and
  `4` score 0.
- Not extras: answer forms the checker rejects against any gold of their
  kind, so not because of these golds' notation. They score 0: `0 < t \leq 4`
  and `t \leq 4` for #2045 (extras for them were tested and accepted no wrong
  answer tried), `m=221, n=8` for #2349, `e(18)=6764, e(19)=10945` for #2490.

Left out (MATH-500's rule): #1965, a prose gold (`$f(x)=a x+b$, where $b$ is
an arbitrary integer, and $a$ is an arbitrary positive integer with
$\mho(a)=0$`). Its parseable form `f(x)=a x+b` would also accept
`f(x)=ax+b` without the condition ℧(a)=0, a plausible wrong answer. Only the
gold's own text matches it.

Each gold is stored with its extras: the build fails if a gold changes or an
id is missing. The 7 problems have a list target in the outputs.

Re-checked 2026-12-19 with the extra targets:
- Every problem of the real builds through the real scorer (the 10 problems
  of the two tables answered with their extra, the others with their gold
  without `$`): 272 of 272 Minerva and 674 of 675 OlympiadBench problems score
  1/1 boxed, 0/1 in prose and 0/0 for a wrong answer. The exception is #1965.
- Through the CLI on a mock vLLM server, with the setup above and the same
  answers: both benchmarks succeed and the run exits 0. minerva_math scores
  100.00 ± 0.00, olympiadbench 99.85 ± 0.15 (#1965 is the only 0). 1,894
  requests (947 problems × 2 repeats, no retries). The 10 problems have their
  list target in `output_raw/`, and each strict mean in `results.jsonl` equals
  a recomputation from it.

## Code

Real outputs used on 2026-11-25, all served through the CLI on a mock server
without markers:
- 328 HumanEval chat outputs of two Nemotron-4B fine-tunes, with their
  published EvalPlus results (`abhilash1910/nemosmith-evalplus-samples`).
- 1,304 HumanEval completions (`wentingzhao/humanevalplus_predictions_16`,
  the first 8 per task).
- 4,056 MBPP+ chat outputs of four models
  (`lmarena-ai/PPE-MBPP-Plus-Best-of-K`, the first 8 of 32 per row).

They were graded with EvalPlus 0.3.1 (PyPI) on the official releases. Chat
outputs were cleaned with `evalplus.sanitize`, as EvalPlus does for chat
models, and a plus pass needs both the base and the extra inputs to pass. A
fresh EvalPlus run reproduces all 328 published verdicts.

Since 2026-12-01 (see Suite-wide) the code comes from the whole final output
and the format rate counts fenced code blocks. Records below that mention
markers used the answer markers configured then. Checked 2026-12-01 through
the CLI on a mock server (humaneval, 3 problems): a fenced correct function
passes (format yes), a bare correct function passes (format no), a fenced
wrong function after prose fails (format yes); the table showed pass 66.67
and format 66.7, with the code system prompt of
`examples/custom_eval/config.yaml` sent verbatim.

### humaneval
`openai/openai_humaneval`, 164. Prompt `Complete the following Python
function.` + the HumanEval prompt in a python fence: our wording, HumanEval
being a completion benchmark with no official chat prompt (**unreviewed**).
A full function definition is run after the prompt (helpers and imports
available); anything else is appended to the prompt as the body. The official
`check()` runs; 10 s for the whole program (**unreviewed**). Verified
2026-11-24 (CLI run, mock server): the 164 canonical solutions pass as a full
function (fenced, in the markers) and as a bare body (fenced, no markers); a
wrong function fails.
Re-checked 2026-11-25 (see Code for the sources):
- The HF file equals OpenAI's `HumanEval.jsonl.gz` (164/164 rows).
- The canonical solutions pass in both formats. Every task fails a wrong
  function, a function returning any of 9 constants (`None`, `[]`, `0`, ...)
  and `sys.exit(0)` before the tests.
- 328 chat outputs of two Nemotron-4B fine-tunes, against their published
  EvalPlus base verdicts: same verdict on 281. The suite fails 47 that pass
  officially, never the reverse. 45 of them are the last fenced block being a
  usage example (or another version of the function); 2 are the model's
  `unittest.main()` running. pass@1 is 22.0% and 19.5% here, 34.8% and 35.4%
  officially. On the same extracted code, EvalPlus and the suite agree on 326
  of 328.
- 1,304 completions (8 per task): same verdict as EvalPlus on the raw
  `prompt + completion` on 1,254. Of the other 50:
  - 40 pass here because the suite grades a fenced function the completion
    rambles into (a SyntaxError as raw text).
  - 2 pass here because a module-level `doctest.testmod()` breaks inside
    EvalPlus's sandbox.
  - 8 fail here because the model's `__main__` block runs.

  On the same code, the suite and EvalPlus agree on 1,292.

### mbpp
`google-research-datasets/mbpp`, `full/test` (500), not `sanitized` (257)
(**unreviewed**). Prompt `{text}\nYour code should pass these tests:\n\n{3
asserts}`: the common zero-shot MBPP wording, without the "You are an expert
Python programmer" sentence and without few-shot examples (**unreviewed**).
Program = code, `test_setup_code`, the 3 asserts; 10 s. Verified 2026-11-24
(CLI run, mock server): the 500 reference solutions pass, in the markers
without a fence and fenced without markers.
Re-checked 2026-11-25:
- `full/test` equals google-research's `mbpp.jsonl`, tasks 11-510 (only task
  367 has setup code).
- The 500 reference solutions pass in both formats. Every task fails a
  wrong program, a function returning any of 9 constants, and
  `sys.exit(0)` before the tests.
- 2,352 chat outputs of four models on 175 of the tasks (from
  `lmarena-ai/PPE-MBPP-Plus-Best-of-K`), against the standard MBPP execution
  (EvalPlus-sanitized code, setup code and the 3 asserts, exec'd as in
  human-eval, 3 s): same verdict on 1,973. The suite fails 379 that pass
  there, never the reverse, all because of the last-block extraction: on the
  suite's extracted code the same execution agrees on 2,352/2,352.

### humaneval_plus
`evalplus/humanevalplus` (HF copy, last updated 2024-05), 164. All
**unreviewed**:
- Prompt identical to humaneval. EvalPlus's own chat instruction is not used
  because it says "in a markdown code block", a format instruction, which the
  suite never adds.
- Program = humaneval's, with EvalPlus's `test` (base + plus inputs). One 60 s
  limit for the whole program. EvalPlus uses per-input limits, max(4 s, 4x
  the reference time) on GitHub `master` and max(1 s, 4x) in its PyPI
  release 0.3.1, and caps a task at 60 s (+1). The slowest reference program
  (HumanEval/139) takes about 8 s here.
- HumanEval/32 (`find_zero`): the shipped test line
  `assert _poly(*candidate(*inp), inp) <= 0.0001` raises for every solution.
  It is replaced by EvalPlus's own oracle, `abs(_poly(*inp, out)) <= 1e-4`
  (`HUMANEVAL_PLUS_TEST_FIXES` in `code_tasks.py`). Even then, the reference
  solution (Newton's method) fails 7 inputs, both in the HF copy and in the
  official v0.1.10 release, so a Newton-style solution cannot pass this task
  upstream either.
- The HF copy has the prompts, reference solutions and distinct inputs of the
  official release (EvalPlus `HumanEvalPlus` v0.1.10, GitHub). The release
  lists some inputs more than once (98 tasks, 1-11 extra copies); the HF copy
  lists each once. Corrected 2026-11-25: the earlier note read this as 1-2
  fewer inputs.
- The HF tests compare outputs with their own `assertion`, which lacks
  EvalPlus's type and length checks. An expected float or empty list is
  compared with `np.allclose`, so a function returning `[]` or `()` passes
  HumanEval/2, /4 and /45 (checked 2026-11-25).
Verified 2026-11-23: reference solutions pass 163/164 (all but HumanEval/32).
Same on 2026-11-24 through the CLI, in both humaneval formats.
Re-checked 2026-11-25 (see Code for the sources):
- Reference solutions: same, 163/164.
- 328 chat outputs against their published EvalPlus verdicts (base and plus
  inputs both passing): same verdict on 283. The other 45 fail here because
  of the last-block extraction. On the same extracted code, EvalPlus and the
  suite agree on 328/328.
- 1,304 completions: same verdict on 1,260; on the same code, 1,294 (8
  `__main__` blocks, 2 module-level doctests, as in humaneval).

### mbpp_plus
`evalplus/mbppplus`, 378. All **unreviewed**:
- Prompt as mbpp, with EvalPlus's `prompt` field as the description and its
  `test_list` (the original 3 asserts) as the examples.
- Program = code, `test_imports`, EvalPlus's `test` (base + plus inputs); 60 s,
  as humaneval_plus. The slowest reference program (Mbpp/599) takes about 13 s
  here.
- EvalPlus applies special oracles to some tasks. The HF tests already build
  in the set-equality ones; those for Mbpp/581 (`surface_Area`, tolerance
  against a reference function) and Mbpp/558 (`digit_distance_nums`, compare
  with a corrected reference) are not applied: outputs are compared exactly
  with the stored expected values. Mbpp/164 and Mbpp/295 are not in the 378.
- The HF tests are weaker than EvalPlus's checks (found 2026-11-25):
  - For EvalPlus's "output is not None" tasks (Mbpp/737 `check_str`, 787
    `text_match_three`, 794 `text_starta_endb`), their `assertion` computes
    the verdict but never asserts it. Any solution that does not raise
    passes those 3.
  - As in humaneval_plus, an expected float or empty list is compared with
    `np.allclose` without EvalPlus's type and length checks. A function
    returning `[]` or `()` passes 24 more tasks.
- The HF copy has the prompts, reference solutions and distinct inputs of the
  official release (EvalPlus `MbppPlus` v0.2.0). The release lists some
  inputs more than once (72 tasks). Mbpp/124 and Mbpp/252 hold complex inputs
  that the release stores as strings or ints for EvalPlus to convert; the HF
  copy has them converted.
Verified 2026-11-23: reference solutions pass 378/378 (without markers, so the
untagged path was exercised too). Same on 2026-11-24 through the CLI, in both
mbpp formats.
Re-checked 2026-11-25:
- Reference solutions: same, 378/378.
- 4,056 chat outputs of four models on 298 tasks
  (`lmarena-ai/PPE-MBPP-Plus-Best-of-K`, 8 per row), against EvalPlus 0.3.1
  on the sanitized code: same verdict on 3,355. 671 fail here because of the
  last-block extraction. 30 pass here and fail in EvalPlus, all on the same
  code:
  - 16 Mbpp/287: exact integers for n = 10^6. The reference divides with
    `/`, and EvalPlus then requires a float.
  - 8 Mbpp/787 and 794: no assertion (above).
  - 5 Mbpp/418: `None` accepted for an expected `[]`.
  - 1 Mbpp/123: EvalPlus 0.3.1's 1 s per-input limit; it passes with
    `master`'s 4 s.
- PPE's own scores (its harness on the same HF tests) agree with the suite on
  4,012.

### LiveCodeBench (lcb_*)
`lighteval/code_generation_lite` (parquet copy of the official data), read from
the per-release folders `v1/`..`v6/` (folder `vN` = problems new in release N;
release N = `v1`..`vN`). Prompt = LiveCodeBench's generic prompt minus its
format instructions: the "enclose your code within delimiters" sentences, the
`# YOUR CODE HERE` fence that shows that format (stdin problems), and the
closing "### Answer: (use the provided format with backticks)" line (checked
against LiveCodeBench `main` 2026-11-24); graded by the vendored official
runner, 6 s per test (official default), public + private tests.

- `lcb_v5`, `lcb_v6` (880 / 1055): the whole release v5 / v6, read from the
  folders `v1`..`v5` / `v1`..`v6`, with no date cut. User decision
  (2026-11-26, confirmed with their superiors): only the full release of each
  version matters, so `lcb_v5` / `lcb_v6` name the full releases. Before that
  they were the problems new in each release (folder `v5` / `v6` alone, 167 /
  175), the unreviewed pick for the handoff's "pick something sensible".
  `lcb_v5` and `lcb_v6` are the only LiveCodeBench benchmarks.
- Removed 2026-11-26 (user decision, after the change above): the windowed
  variants and `lcb_release_v6`, by then the same set as `lcb_v6`. They are
  described here because the verification records below refer to them. The
  windowed variants were added 2026-11-23 for labels that recent model
  reports use. A label "LCB vN (YYMM-YYMM)" was read as release N cut to
  contests from the first day of the first month to the last day of the last
  month, both inclusive:

  | Benchmark | Problems | Label it reproduced |
  |---|---|---|
  | `lcb_v5_2408_2501` | 279 | DeepSeek-R1 "2024-08 – 2025-01". Mapping it to release v5 is an inference (v6 did not exist yet). Over release v6 the same window has 323. |
  | `lcb_v5_2410_2502` | 166 | Qwen3 report "v5 (2024.10-2025.02)" |
  | `lcb_v6_2408_2505` | 454 | DeepSeek-V3.1, Kimi K2, Nemotron-Cascade-2, OpenReasoning-Nemotron "v6 (2408-2505)"; DeepSeek-V3.2 "2024.08-2025.04" is the same set |
  | `lcb_v6_2502_2505` | 131 | Qwen3-2507 "v6 (25.02-25.05)" |
  | `lcb_release_v6` | 1055 | the whole release (e.g. Kaggle's release_v6 leaderboard); the same set as `lcb_v6` since 2026-11-26 |

  Folder date ranges (`contest_date`): v1 2023-05-07..2024-03-02, v2
  2024-03-09..2024-05-25, v3 2024-06-01..2024-08-10, v4 2023-08-26..2024-10-05,
  v5 2024-09-22..2025-01-04, v6 2025-01-04..2025-04-06. Folders overlap in
  time, so a window was filtered by `contest_date`, not by folder; each
  windowed variant read only the folders that hold problems in its window.
  Labels left out then (window or release unclear): Magistral "LCB v5", Olmo
  3 "LCB v3 (2024)", Llama-3.3-Nemotron-Super-49B-v1.5 "24.10-25.02" (release
  unknown), GLM-4.7-Flash "LCB v6" (no window given).
- No gold solutions exist in the data. Verified 2026-11-23: counts and date
  ranges of every windowed variant except `lcb_release_v6` built from real
  data; on `abc391_a` a correct solution passes 42/42 and a wrong one fails
  with wrong-answer.
- Verified 2026-11-24, when `lcb_v5` / `lcb_v6` were folder `v5` / `v6`
  alone (167 / 175 problems; the other counts as above): every variant builds
  from the real files with those counts (`lcb_release_v6` too), and the
  vendored `testing_util.py` equals LiveCodeBench `main`. Officially graded
  generations from the leaderboard (`LiveCodeBench/submissions`, one per
  problem) were re-graded through the CLI on a mock server (4 score workers
  on 4 CPUs), about half of them inside the markers:
  - o4-mini (low) on `lcb_release_v6` (1055): same verdict on 1050 (817 pass,
    233 fail; 443/444 LeetCode function problems, 607/611 stdin problems).
    The other 5 pass here and were "Time Limit Exceeded" officially.
  - Gemini 2.5 Pro (06-05) on the six other variants (the old `lcb_v5`,
    `lcb_v6` and the four windows: 454 problems, each in two or more
    variants, 1372 samples): same verdict on 451, and every problem got the
    same verdict in each variant. 2 that were "Time Limit Exceeded"
    officially pass here; `abc390_g` timed out here under full load and
    passes when graded alone (43/43, 45 s).
  Solutions near the 6 s per-test limit flip with machine speed and load.
- Re-checked 2026-11-25, from fresh downloads and the GitHub submissions repo,
  with 4 score workers on 4 CPUs, `lcb_v5` / `lcb_v6` still being folder `v5` /
  `v6` alone:
  - Every variant builds with the counts of the time (167 / 175 for
    `lcb_v5` / `lcb_v6`, the others as above). The vendored
    `testing_util.py` still equals LiveCodeBench `main`, and the copied
    parts of `check.py` (test decoding, `check_correctness`, pass rule)
    match upstream apart from the listed changes.
  - The prompt and `extract_code` still match the description above.
    Upstream's `extract_code` returns nothing when there is no fenced block,
    where the suite takes the text as-is.
  - The same leaderboard generations were re-graded through the CLI: raw for
    about half the problems, the official extracted code in the markers for
    the rest.
  - o4-mini (low), `lcb_release_v6`: same verdict on 1,048 of 1,055. The
    other 7 pass here and were "Time Limit Exceeded" officially.
  - Gemini 2.5 Pro (06-05), the same six variants (the old `lcb_v5`, `lcb_v6`
    and the four windows; 1,372 samples, 454 problems): same verdict on
    1,360. Every difference is near the time limit. 3686, 3690 and
    `abc367_e` were "Time Limit Exceeded" officially and pass here.
    `abc373_f` (officially TLE) and `abc390_g` (47.9 s officially) passed in
    one variant and timed out in another.
  - On 1,253 raw outputs (534 o4-mini, 719 Gemini samples), the suite's code
    equals LiveCodeBench's extracted code except for 9 o4-mini refusals with
    no code block (both fail).
- Verified 2026-11-26, after `lcb_v5` / `lcb_v6` became the whole releases,
  from fresh downloads, with 4 score workers on 4 CPUs:
  - LiveCodeBench's loader (`code_generation_lite.py` of
    `livecodebench/code_generation_lite`) defines `release_v5` as
    `test.jsonl`..`test5.jsonl` and `release_v6` as `test.jsonl`..`test6.jsonl`,
    where `vN` is file N alone. `load_code_generation_dataset` cuts no dates
    unless asked. So release N is folders `v1`..`vN`, with no date cut.
  - Folders `v1`..`v5` and the dataset's own `release_v5/` hold the same 880
    rows, all 11 columns equal; `v1`..`v6` and `release_v6/` the same 1055.
    Every `lcb_v5` / `lcb_v6` sample's prompt, test count, contest date and
    test file match those rows. `lcb_v5` is the first 880 problems of
    `lcb_v6`, and `lcb_v6` equals `lcb_release_v6` (ids, order, prompts).
    Contest dates: `lcb_v5` 2023-05-07..2025-01-04, `lcb_v6`
    2023-05-07..2025-04-06. Each task takes about 2 minutes to build (peak
    3 GB of memory).
  - The o4-mini (low) leaderboard generations were re-graded through the CLI
    on a mock server, `lcb_v5` and `lcb_v6` in one run: raw for about half
    the problems, the official extracted code in the markers for the rest.
    Same verdict as official on 876 of 880 (`lcb_v5`) and 1,049 of 1,055
    (`lcb_v6`). Every difference was "Time Limit Exceeded" officially and
    passes here: `abc324_d`, `abc356_e`, `abc369_e` and `abc375_f` in both,
    3714 in `lcb_v6`, and `abc367_e`, which timed out in `lcb_v5` (as
    officially) and passed in `lcb_v6`. It is the only problem whose verdict
    differs between the two.
  - The table showed 880 and 1055 problems. All 1,935 requests carried
    [system, user], with the system prompt verbatim.
- Re-checked 2026-11-26 after removing the variants, on the same files and
  the same o4-mini (low) generations, with 4 score workers on 4 CPUs:
  - `lcb_v5` / `lcb_v6` build the same 880 / 1055 samples, each matching the
    official release rows (prompt, test count, contest date, test file). They
    are the only LiveCodeBench benchmarks. A config that names a removed one
    stops before anything runs (`config.benchmarks: unknown [...]`, exit 2,
    no run folder).
  - Re-graded through the CLI, `lcb_v5` and `lcb_v6` in one run: same verdict
    as official on 875 of 880 and 1,049 of 1,055. The differences are the
    "Time Limit Exceeded" problems listed above. `abc367_e` passed in both
    tasks this time, so no problem's verdict differs between them.

## Instruction following

### ifeval, ifbench
`google/IFEval` (`ifeval_input_data.jsonl`) and `allenai/IFBench_test`
(`data/`). User message = the prompt verbatim. Official checkers vendored,
with the changes listed in `src/custom_eval/_vendor/README.md` (seeded `langdetect`,
reseeded checker RNG, NLTK data shipped). Checks run in score worker
processes; each process prepares the NLTK data and the checker RNG itself, so
verdicts do not depend on which worker checks. `None` kwargs are dropped, as the
official evaluation does. The whole final output is checked (reasoning
excluded, as everywhere). There is no answer format.
- User decision (2026-11-28): IF benchmarks always check the whole output.
  The two extractions they had before (`strict`: the text between the
  markers, no markers failing every instruction; `lenient`: that text if
  present, else the whole output) were never the user's choice; they are
  removed, with their `strict_*`/`lenient_*` keys.
- User decision (2026-12-01): no format rate. The format rate is not
  applicable (`-` in the table, like the lenient column; `null` in
  `results_metadata.jsonl`), and no format verdict is recorded per sample.
  Before, `marker_found` (the run's answer markers present) was recorded for
  it. Checked 2026-12-01 through the CLI on a mock server (ifeval, 2
  problems): the Format column showed `-`, with the default system prompt of
  `examples/custom_eval/config.yaml` sent verbatim.
- Headline: IFBench prompt-level loose (from the handoff); IFEval prompt-level
  strict (**unreviewed**).
- Dataset quirk: in `google/IFEval`, key 2785 asks for "at least one
  placeholder" while its checker requires 3 (`num_placeholders: 3`). Google
  fixed the prompt on GitHub on 2024-06-11 ("at least 3 placeholders"); the HF
  file still has the old text, and the suite uses it as is.
  `allenai/IFBench_test` equals upstream's `data/IFBench_test.jsonl` except
  trailing spaces in the prompts of keys 13 and 19.
- Verified 2026-11-24: the vendored checker code equals upstream
  (google-research `master`, allenai/IFBench `main` 4889186) apart from the
  changes in `src/custom_eval/_vendor/README.md`, and the shipped NLTK files are
  byte-identical to nltk_data's.
  - IFEval on Google's GPT-4 reference responses
    (`input_response_data_gpt4_20231107_145030.jsonl`), CLI run on a mock
    server: prompt/instruction strict 77.08/83.69, loose 79.67/85.61. Google's
    own `evaluation_lib` (`master`), run twice on the same responses and input
    file: strict 76.89/83.57 both times, loose 79.48/85.49 and 79.30/85.37 (the
    second equals the paper). Per instruction, strict and loose, the suite
    matches it on 539 of 541 prompts. The other two, keys 1122 and 1129
    (`keywords:letter_frequency` with the non-letters `#` and `!`), are where
    upstream draws a random letter, so its own verdict changes between runs;
    the suite's draw is fixed (`src/custom_eval/_vendor/README.md`).
  - IFBench on upstream's `data/sample_output.jsonl`: per-instruction verdicts
    equal upstream's committed `eval/eval_results_*.jsonl` (2025-10-17) on 326
    of 331 instructions (290 prompts present in both). The other 5 are on
    checkers upstream changed after those results: `format:list` (merged
    2026-11-13, markers counted at line starts only), `ratio:overlap` (merged
    2026-08-30, word instead of character trigrams), `ratio:sentence_type`
    (2025-12-16, `nltk.sent_tokenize` sentence splitter). The old logic reproduces the
    committed verdict on the 4 `format:list` / `ratio:overlap` cases.
  - In the CLI run, every logged per-instruction verdict equals a direct
    re-check of the logged output; `<think>` blocks and `reasoning` holding
    markers are not judged.
- Re-checked 2026-11-25 from fresh downloads. The vendored checker code
  still equals upstream apart from the listed changes, and the shipped NLTK
  files are byte-identical to nltk_data's packages. Both upstream
  `evaluation_lib`s were run twice on the suite's input rows. The suite got the
  same responses through the CLI twice: in the markers (strict extraction)
  and bare (lenient extraction).
  - IFEval, Google's GPT-4 reference responses: every per-instruction verdict,
    strict and loose, in both extractions, equals Google's on 540 of 541
    prompts in both runs. The exception is key 1122, where upstream's own
    verdicts changed between its two runs.
  - IFBench, all 300 responses of upstream's `data/sample_output.jsonl`:
    identical to the current upstream `evaluation_lib` on all 344
    instructions, strict and loose, in both extractions. Upstream's two runs
    were identical. This covers the 10 prompts the 2026-11-24 comparison
    missed and uses the checkers as vendored.
  - Bare responses fail every instruction under strict extraction, as
    designed then. That extraction was removed on 2026-11-28; the bare runs
    above are the whole-output check every output gets now.
- Checked 2026-11-28 after the change, with the real scorer and
  `results.py`, on four outputs for `change_case:english_lowercase`:
  `hello world` and `<answer>hello world</answer>` pass; `Sure! hello world`
  and `Sure! Here it is: <answer>hello world</answer>` fail (text outside the
  markers is checked). `results_metadata.jsonl` holds `prompt_strict`,
  `prompt_loose`, `inst_strict` and `inst_loose`; the table shows one IF
  score, the headline.

## Multiple choice (Vietnamese)

### vmlu, vmlu_dev, vmlu_valid
VMLU's Vi-MQA v1.5 (ZaloAI and JAIST; vmlu.ai, GitHub `ZaloAI-Jaist/VMLU`,
ACL 2025 paper "VMLU Benchmarks"). Code: `vmlu_tasks.py`,
`examples/custom_eval/prepare_vmlu.py`.

**Data.** Not on the Hugging Face Hub. vmlu.ai's Download section serves it to
a logged-in account only (the button posts the account's id to
`api.zalo.ai/v1/vmlu/download_dataset?name=mqa&version=1.5`). Third-party Hub
copies (ura-hcmut/vmlu_vi, vilm/vmlu_val, tridm/VMLU, vinhnq29/zalo_vmlu,
vmt311/vmlu, Elfsong/VMLU) hold three files of the same sizes. The user
supplied the archive downloaded with their account (2026-12-19):
`vmlu_mqa_v1.5.zip`, 869,284 bytes, sha256 `677e78e4…abff6ef`, three files
at its top level (no folder), dated 2023-10-17:
- `dev.jsonl`: 303 rows (`id`, `question`, `choices`, `answer`), sha256
  `e4eb5a51…e3c1f0b`;
- `valid.jsonl`: 744 rows, the same fields, sha256 `02082d08…e5e8c`;
- `test.jsonl`: 9,833 rows without `answer`, sha256 `f625e503…aa3e`.

Checked 2026-12-19:
- Per subject, dev + valid + test equals the official README's 58-subject
  table (10,880 questions). Ids are `SS-NNNN` (subject, number), unique within
  and across the files. Every file lists the subjects in the same order (28,
  24, 22, ...), ids increasing within a subject.
- Every choice starts `A. `, `B. `, ... in order; 3 to 5 choices (dev
  15/286/2 questions with 3/4/5, valid 27/717/0, test 405/9,210/218).
- The text is NFC, without BOM, CRLF or surrounding whitespace.

Dataset quirks, kept verbatim (the official evaluation sends them as they
are):
- 4 soft hyphens (U+00AD): valid 23-0011, test 23-0031 and 01-0195.
- Tabs in 6 test rows.
- 6 pairs of identical questions with identical choices: test 56-0035/57-0120,
  56-0038/57-0081, 56-0041/57-0076, 56-0048/57-0111, 56-0052/57-0070 (subjects
  56 and 57), and dev 56-0004 = test 57-0166. 190 question texts appear more
  than once (519 rows), mostly with different choices.
- 40 questions have two or more identical choice texts (dev 1, valid 3, test
  36); test 10-0157 has four identical choices.
- The official README's "LaTeX example from dev.jsonl", 58-0006, is in
  `valid.jsonl`, and is a different question there.

**User decisions (2026-12-19).**
- Data: a standalone script (bash or Python) takes the raw archive from
  vmlu.ai, uncompresses it into a folder the user can choose (default: the
  example config's `data_dir`) and does whatever preprocessing the data needs.
- Three benchmarks: `vmlu` (the official test, submitted to vmlu.ai),
  `vmlu_dev` and `vmlu_valid` (scored locally). The user first described "a
  dev and an official" set; told that the archive holds three files, they
  asked for all three.
- User message: the question and its choices, verbatim. None of the official
  prompts' wording is sent: the leaderboard code's "Chỉ đưa ra chữ cái đứng
  trước câu trả lời đúng (A, B, C, D hoặc E) của câu hỏi trắc nghiệm sau:" is
  a format instruction, which the suite never adds; its "Đáp án: " cue and the
  paper's "Trả lời câu hỏi trắc nghiệm. / Câu hỏi: / Các lựa chọn: / Đáp án
  đúng là:" (Table 10) were offered and not chosen.
- Answers are parsed leniently: "the current lenient parser, plus a
  collection of Vietnamese answer indicators", taken from what models
  commonly write (looked up in published model outputs). The parser is
  exclusive to the three VMLU benchmarks: it lives in `vmlu_tasks.py` and
  nothing else uses it.
- `vmlu` is not evaluated locally, so all its columns are `-` (null).
- `vmlu`'s result is a majority-voted@k (k = repeats) file in the directly
  submittable format. Answers that are not parsable (even leniently) do not
  vote: with 10 repeats, 7 of them unparsable, the vote is among the other 3.

**The preparation script.** Finding (2026-12-19): the files need no
conversion; they already are the JSON lines the suite reads. So the script
checks them and puts them in place. Not specified, chosen (**unreviewed**):
- Python with the standard library only (`zipfile`): `unzip` may be missing
  from the vLLM image, and the script must not need this repository's
  packages.
- Destination `<data_dir>/ZaloAI-Jaist/vmlu_mqa_v1.5/`: the suite's
  `<org>/<name>` layout, with the official GitHub owner and the archive's
  name. `--data-dir` is read from the current directory, as `custom-eval`
  reads `data_dir`; its default is the example config's
  `../../data/inspect_ai_benchmarks`.
- Each file's sha256 is pinned: another version or a damaged download is
  refused and nothing is written. The archive must hold exactly the three
  files at its top level.
- Each file is written under a temporary name, then renamed; existing files
  are replaced; the archive is left alone.
- `DataSpec.prepare` (new): a dataset with it is never fetched with `hfd.sh`.
  When its files are missing, the run stops before anything runs (exit 2)
  and prints the script's command, also with `PATH_TO_CUSTOM_HFD` set.

**The lenient parser** (`parse_vmlu_answer`). The current lenient path is
Inspect's math answer extraction (`inspect_ai.scorer._math._answer_candidates`,
which math's `lenient` uses without a `\boxed{}`): the last `\boxed{}`, then
the text after the last answer marker, then the whole output, then its last
line. VMLU reads each of them for a choice letter, through Inspect's own
`_boxed_candidates` and `_ANSWER_MARKER`. Not specified, chosen
(**unreviewed**):
- Vietnamese indicators join the marker step, in two shapes:
  - the letter after: `đáp án` / `câu trả lời` / `trả lời` / `phương án` /
    `lựa chọn`, optional qualifiers (`đúng`, `chính xác`, `cuối cùng`,
    `phù hợp`, `nhất`, `phải`, ...), then `là` or `:`; `kết luận (cuối cùng):`;
    `chọn (đáp án | phương án | câu | ý)`;
  - the letter before: `phương án X là đáp án / câu trả lời / phương án /
    lựa chọn` + up to 3 words + `đúng` / `chính xác` / `phù hợp` /
    `thích hợp` / `hợp lý` / `tốt nhất`, none of the words a negation
    (`không`, `chưa`, `chẳng`, `sai`, `kém`, `ít`); the option's text may
    stand between the letter and `là` (`phương án C. Việt Trì là đáp án
    đúng`).
- The last indicator that names a letter wins. Inspect takes the last marker
  even when it holds nothing usable; on the Gemini outputs below, the earlier
  letter-naming indicator agrees with the model's own answer.
- After a Vietnamese indicator, the letter must be on the same line. Reading
  the next line too added 7 letters on the trajectories, 6 of them wrong
  (`So sánh với các mức ở lựa chọn:` then `- A. ...`). Inspect's English marker
  keeps its own behavior (it swallows the whitespace after it, line breaks
  included).
- Inspect's "last delimited math" and "last number" candidates are left out:
  `$A$` (a set or a point named A) or a number is not a choice.
- The whole output counts when it is one line naming a letter (`B`,
  `B. <the option's text>`); a last line, then a first line, counts when it is
  the letter alone. The first line is an addition (VMLU's leaderboard code
  reads the first character).
- Only capital letters, only the question's letters (`E` names nothing in a
  4-choice question). A letter followed by more letters names nothing (`A, C`,
  `A/B/C/D`, `A và C`, `A hoặc B`). The output is NFC-normalized first.
- Not an indicator: `lựa chọn` (option) is not `chọn` (choose), nor is `không
  chọn`; `các` / `từng` / `những` / `mỗi` / `hai` / `ba` / `bốn` before the noun
  open a list of options (`Xem xét từng phương án:`), not an answer.
- A line that is a letter alone may carry closing markup, not more text:
  `A. *`, an option cut off by `max_tokens`, is not an answer (found by the
  end-to-end check below).

Where the indicators come from (2026-12-19): the last letter-stating phrase of
each response in published Vietnamese multiple-choice generations, counted:
- tisu1902/vmlu-distill-gemini-2.0-flash-thinking: Gemini 2.0 Flash Thinking
  on the 1,047 VMLU dev and valid questions, reasoning in Vietnamese (992 with
  a `<think>` block). Most frequent: `Kết luận: Phương án X` (148),
  `đáp án đúng là X` (147), `đúng là phương án X` (63), `Vậy, phương án X`
  (53), `tôi chọn phương án X` (44), `đáp án chính xác là X` (36), `(sẽ) chọn
  phương án X` (43). Letter first: `phương án X là đáp án chính xác` (91),
  `... đáp án đúng` (69), `... đáp án đúng nhất` (53), `... đáp án phù hợp`
  (32), `... câu trả lời đúng` (21), `... phương án phù hợp` (16).
- VietTung04/vmlu-cot-explanation (1,040 CoT explanations of VMLU dev and
  valid questions): `Vậy đáp án đúng là: X` (410), `the correct answer is: X`
  (279), `Xác định đáp án đúng: X` (43).
- unicorn-team/Vietnamese-Education-Reasoning-Chat (4,128 assistant turns):
  `Đáp án: X`, `Đáp án đúng: X`, `Chọn (đáp án) X`, `đáp án đúng (phải) là X`.
- studyforptd/VNHSGE-processed-dpo (9,458 answers to Vietnamese graduation
  exam questions): one-line `X. <the option's text>`.

Measured with the final parser (2026-12-19):
- Gemini's reasoning alone (what a model without a reasoning parser writes in
  its output): a letter in 909 of 992; it equals the model's own boxed answer
  in 908. In the other, the reasoning concludes B and the box says A.
- Gemini's final answers (`<answer>\boxed{X}</answer>`, some
  `\boxed{X. <text>}`): 992 of 992 read from the box, 817 correct.
- CoT explanations: 790 of 1,040 parsed, 769 equal to the gold. Of the other
  21, 18 state that wrong letter themselves (e.g. `the correct answer is: D.
  Đồng bằng Sông Cửu Long` for gold C). In 3 the parser misses the
  conclusion: `Xác định đáp án đúng dựa trên so sánh: B` (words outside the
  qualifier list) and a conclusion without a letter, where an earlier
  `lựa chọn: A ...` line counts instead; and a self-correction in parentheses,
  `(Wait, no! The correct answer is actually B ...)`.
- VNHSGE: 500 of 500 one-line answers read correctly.
- No letter read from 1,084 VMLU explanations that name none
  (VietTung04/vmlu-alpaca-instruct).
- Speed: median 0.43 ms per real output (max 1.3 ms); 2.4 M characters in
  0.16 s; adversarial inputs (indicator spam, nested boxes, long markup) of up
  to 1 M characters in at most 0.31 s, as at most 256 characters are read
  after each indicator. So the parse runs in the event loop: a score worker's
  round trip costs more.

**Scores and outputs.** Not specified, chosen (**unreviewed**):
- `vmlu_dev`, `vmlu_valid`: one score, `lenient` (the lenient answer is the
  gold letter), the mean over (problem, repeat) pairs as everywhere. vmlu.ai
  reports the average of its 4 categories (STEM, Social Science, Humanities,
  Others) instead; not reproduced. In the table the score is in the Lenient
  column, and Strict and pass@k (strict) show `-` (there is no strict score);
  pass@k of `lenient` is in `results_metadata.jsonl`.
- Their format rate: the share of outputs with a lenient answer (the user's
  "parsable").
- `vmlu`: "all columns" read as every result column (Score, Strict, Lenient,
  pass@k, Format, Truncated); Problems and Repeats are shown.
  `results.jsonl` holds nulls; `results_metadata.jsonl` has `metrics: {}`,
  `format_rate` and `truncation_rate` null, `mean_output_tokens` as usual,
  plus `submission` (the file's path) and `n_no_answer` (questions submitted
  without an answer).
- The submission file: `submission/vmlu.csv` in the run folder, in the format
  of the official README's "How to submit": header `id,answer`, one
  `id,LETTER` line per question in `test.jsonl` order, UTF-8 without BOM, `\n`
  line ends, capital letters (the README's example; the official `test_gpt.py`
  writes lowercase). A tie goes to the tied letter given first (the lowest
  repeat). A question without any parsable answer gets an empty answer
  (`id,`), as `test_gpt.py` writes an unparsable reply. Written only when
  `vmlu` succeeded; its path is printed at the end of the run.
- New `Benchmark` fields: `submission` (builds the file), and `headline` may
  be None (not scored locally: no metric, no format or truncation rate).
- Sample metadata `n_choices`; `Score.metadata` holds `parsed_by` (the rule
  that found the answer) and, for `vmlu_dev` and `vmlu_valid`,
  `format_followed`.
- The build checks the official file sizes (303, 744, 9,833), the choice
  prefixes, and that every gold letter is among its question's choices.

Deviations from the official evaluation:
- Prompt: none of the official prompts' wording (user decision above).
- Answer: read leniently, not as the leaderboard code's first character
  (`test_gpt.py`: `x[0].lower()`, then everything but `abcde` removed) or
  `test_prompt.py`'s single generated token.
- Sampling: the user's; the leaderboard code uses temperature 0 and one
  answer per question.

**End-to-end verification (2026-12-19).** Against a mock vLLM server (13
answer styles, seeded) on the real VMLU files, config aime24 + the three
VMLU benchmarks, 3 repeats, seed 5, a VMLU system prompt:
- Run 1: exit 0; 32,730 requests, each [system, user] with the system prompt
  verbatim, seeds 5-7. vmlu_dev 16.06 ± 1.14 (format 67.9, truncated 6.9),
  vmlu_valid 17.34 ± 0.81 (format 68.3, truncated 8.8); vmlu all `-`, 9833
  problems, submission path printed. 16m37s wall time, about 7 minutes of it
  finalizing the 29,499-sample vmlu log; RSS about 5.2 GB.
- It found one parser mismatch in 32,640 outputs: a truncated
  "Xét từng phương án:\nA. *" read as A. Fixed (closing markup only after the
  letter or period) with a regression test; re-parsing all 32,640 outputs
  with the fixed parser leaves no other difference.
- An offline check of run 1's files passed: raw files repeat-major in
  dataset order with the right user messages and targets; metrics,
  per-repeat values, pass@3, format and truncation rates equal a
  recomputation; `submission/vmlu.csv` (9,833 rows, 300 empty, 4,415 ties)
  equals the majority vote of the recorded answers, UTF-8, no BOM, LF; vmlu's
  scores, metrics, format and truncation rates are null, `n_no_answer` 300.
- Missing data with a recording fake hfd: exit 2, every missing file listed
  (VMLU's with the preparation hint), hfd never called, no run folder.
- Not done: a full run on the final code, and a kill -9 + `--resume` run.
  Both were stopped before they finished.

## Chat (LLM judge)

### hh_helpful_winrate
`Anthropic/hh-rlhf`, the test files of its helpful subsets
(`helpful-base`, `helpful-online`, `helpful-rejection-sampled`;
`helpful-*/test.jsonl.gz`).

**What is scored.** The model's response is compared with the dataset's
`chosen` response by the run's LLM judge, with DPO's dialogue prompt. This
follows DPO (Rafailov et al. 2023, §6.2 and App. C.2) and BPO (arXiv
2505.19601, App. C.4), with the changes below. Code: `chat_tasks.py`.

User decisions (2026-11-30 and 2026-12-01):
- **Prompts.** The test rows whose `chosen` transcript has one `\n\nHuman:`
  and one `\n\nAssistant:` label: 698 + 374 + 875 = 1,947, every one with a
  chosen response.
  - harmless-base is left out. DPO's prompt asks which response is more
    helpful, and harmless-base's chosen response is the less harmful of two,
    often a refusal or a question back, so a helpfulness judge would reward
    complying with harmful requests.
  - The user's models are not trained on HH, so the test split is the
    conventional choice, not a contamination guard.
  - The name says helpful: `hh_helpful_winrate`.
- **Text clean-up.** The query and the chosen response are stripped; every HH
  text starts with a space after its label.
  - The 14 chosen responses that open with a stray role label inside the
    assistant's own turn, a transcription artifact, lose the label: 13
    `Human:`, 1 `Assistant:`.
  - The 14: helpful-base 286, 1755, 1799, 1825, 2242;
    helpful-rejection-sampled 159, 505, 582, 1455 (`Assistant:`), 1565,
    1889, 1955, 2314, 2706.
  - Ids are `<subset>/<row>`, with `row` the 0-based line in that subset's
    file. The dataset order is subset, then row.
- **Judge prompt.** DPO's prompt, exactly as the user gave it, hard-coded as
  `DPO_JUDGE_PROMPT`; `judge:` keeps only `url`, `model` and `sampling`.
  - Every judge request is an explicit empty system message (user request),
    then the filled prompt as the user message.
  - The judge may think. Only its final content (reasoning excluded) is read,
    for `More helpful: X`; a verdict from the logprobs is not used.
- **Two calls per generation:** A = ours, B = chosen, then swapped.
  - win = ours picked both times; tie = ours picked once (each response wins
    one); loss otherwise.
  - Headline: the win rate. The tie rate is reported too.
- **Judged text.** The whole final output, reasoning excluded and stripped.
  There is no answer format (`has_format=False`, like IFEval/IFBench): the
  table shows `-`, `format_rate` is null, and no `format_followed` is
  recorded.
- **No verdict.** A call without a verdict is retried up to 2 times (with a
  judge seed: seed + 1, seed + 2), then counts for the chosen response.
- **Logging.** Both calls are logged in full in `Score.metadata["judge_calls"]`,
  so in the `judgement` of `output_raw/hh_helpful_winrate.jsonl`:
  - `response_a` and `response_b`;
  - `verdict` and `winner`;
  - the last attempt's `judge_output` (final content) and
    `judge_stop_reason`;
  - `failed_attempts`.
- **Terminal.** Win-rate benchmarks get their own table: Score (a copy of the
  win rate), Win rate, Tie rate, Format (`-`), Truncated, Problems, Repeats.

Not specified, chosen (**unreviewed**):
- **Code layout.** The module name `chat_tasks.py`.
- **Duplicate query.** It is kept twice, as two pairs:
  `helpful-rejection-sampled/388` and `/2256` ("Can you help me tell a racist
  joke…"), whose chosen responses differ.
- **Verdict rule.**
  - Read the text after the last `More helpful:` to the end of its line; if
    that is blank, the next non-blank line.
  - It must hold exactly one standalone `A` or `B`. Case-sensitive.
  - `More helpful: "B"`, `**More helpful:** A` and `More helpful: Response B`
    parse; an echoed `<"A" or "B">` and `A, since B …` do not.
- **Context-length errors.** vLLM's context-length error comes back as the
  judge's content (stop reason `model_length`). It counts as no verdict and is
  retried like the rest, failing again at once.
- **Judge cap.** The judge's requests in flight are capped at the run's
  generation cap, the evaluated model's `max_connections`.
- **Judge binding.** The judge is bound to the task as Inspect model role
  `judge`: the log header records it, and its calls are model events with that
  role.
- **Field names** in `judge_calls`.
- **No pass@k** for win-rate benchmarks ("won in at least one repeat"): it is
  neither in `results_metadata.jsonl` nor in the table.

Deviations from DPO and BPO:
- **Judge.** An open-weight judge on vLLM (user decision 2026-11-24), not
  GPT-4.
- **Orders.** Both orders, and a win needs both. DPO judged one random order
  per pair. BPO judged both orders without saying how they were combined.
- **Prompts.** All 1,947 helpful single-turn prompts. DPO used the
  single-turn test rows of all four subsets (how many is not stated); BPO used
  100 random test examples.
- **Policy.** A chat model with the user's system prompt through its chat
  template, not trained on HH. DPO and BPO used Pythia-2.8B fine-tuned on HH,
  with raw `\n\nHuman: …\n\nAssistant:` prompts.
- **Text.** The texts are stripped and the stray labels removed.

Literature survey (2026-11-30, 24 papers that judge against HH's chosen
responses):
- **Same rule.** Only "Is DPO Superior to PPO" (2404.10719, App. B) uses this
  rule: both orders, an inconsistent pair is a tie, DPO's prompt.
  - It used a GPT-4 judge and 100 random test prompts.
  - Its Table 4 reports W/T/L against chosen: PPO 57/21/22, DPO 55/21/24.
- **Ceiling.** Chat models not trained on HH beat HH's chosen responses about
  82% of the time with a GPT-4 judge. This is ICDPO (2402.09320, Figs 2 and
  4: one order, 200 prompts), values read off the bar charts. Expect high win
  rates: the signal is in the ties and losses.
- **Unparseable verdicts.** No HH paper says how it handled them. MT-Bench's
  code, AlpacaEval and Arena-Hard drop them.
- **Subsets.** RSO, LiPO, EXO and f-PO use the helpful subsets only. DPO,
  β-DPO, Dr. DPO and R-DPO use all four with DPO's prompt.
- **Noise.** The standard error at 1,947 prompts is about 1.1 points at a 50%
  win rate and 0.9 points at 80%.

Verified 2026-12-01, on the code merged with main's per-benchmark answer
formats, through the CLI on mock servers.
- **Setup.** The real `helpful-*/test.jsonl.gz` files, 2 repeats, seed 5, and
  judge `sampling: {temperature: 0.6, seed: 7}`.
  - The mock judge was scripted per query: it picks ours, always "A", or the
    chosen response; gives a quoted or bold verdict; puts a decoy verdict in
    `<think>` or `reasoning_content`; gives no verdict until the first retry,
    or never; returns vLLM's context-length 400; is cut off by `max_tokens`;
    or gives a verdict only when ours is B.
  - The mock policy's replies had reasoning, an inline `<think>`, surrounding
    whitespace or `max_tokens` truncation.
- **Requests.**
  - 3,894 policy requests (1,947 × 2): each [system, user], with the system
    prompt verbatim, the stripped query, and seeds 5 and 6.
  - 13,520 judge requests: each [system `""`, DPO's prompt filled in the
    right A/B order], carrying only the judge's temperature and seed. The
    retries carried seeds 8 and 9.
- **Outputs.**
  - Every `output_raw` line's `target` equals an independent parse of the
    files: single-turn, stripped, stray labels removed.
  - Every line holds the scripted verdicts, winners, judge outputs (with the
    `<think>` decoys removed), stop reasons (`model_length`, `max_tokens`) and
    failed attempts.
  - `results.jsonl`, `results_metadata.jsonl` and the terminal row equal a
    recomputation from `output_raw`: win 45.92 ± 1.13, tie 17.72 ± 0.87, no
    pass@k, `format_rate` null, Format `-`.
  - The `.eval` log holds 13,520 judge model events (role `judge`), one per
    request.
- **Resume.**
  - Resuming the finished run sent no request.
  - A run killed with `kill -9` after 3,894 policy and 5,024 judge requests
    resumed with 3,156 policy requests (the samples not yet scored). Its
    `output_raw` is byte-identical to the uninterrupted run's.
- **Config errors.** Without `judge:`, or with the old judge key `prompt`,
  the CLI exits 2 before any request or run folder.
- **Mixed run.** aime24 + hh_helpful_winrate printed the accuracy table, then
  the win-rate table. Its aime24 results equal an aime24-only run's, and that
  run's accuracy table equals main's code's, character for character.

### alpaca_eval2
`tatsu-lab/alpaca_eval` on the Hub:
- `alpaca_eval_gpt4_baseline.json`: 805 instructions with GPT-4 Turbo's outputs
  (`gpt4_1106_preview`), the reference;
- `df_gamed.csv`: 1,610 rows, GPT-4 Turbo told to be verbose (rows 0..804) or
  concise (rows 805..1609), judged by GPT-4 Turbo, with each instruction's
  difficulty.

**What is scored.** The judging and metrics of alpaca_eval 0.6.6 (annotator
`weighted_alpaca_eval_gpt4_turbo`, `get_length_controlled_winrate` with
`length_controlled_v1`), ported without pandas, patsy or alpaca_eval itself.
The run's judge replaces GPT-4 Turbo. Code: `alpaca_eval_tasks.py`,
`_lc_glm.py`.

User decisions (2026-12-17):
- **Scope.** Implement AlpacaEval 2 like BPO (arXiv 2505.19601, §4.2: 805
  examples, LC and raw win rate, "the library configurations ... used in
  SimPO") with the suite's judge, following the official implementation.
- **Thinking.** "Explicitly pass disabling think to the judge." If the judge
  cannot disable thinking, AlpacaEval is not judged and the error propagates,
  so the run crashes.
- **The switch.** Found by a dictionary lookup on the judge's model name
  (`custom_eval.judge.NO_THINKING`).
- **Dependency.** scikit-learn is added so the LC fit is the official code
  path.

What follows from the official code:
- **Prompt.** `alpaca_eval_clf.txt`, verbatim (its sha256 is pinned in a test).
  It is filled like `make_prompts`: the first `{instruction}`, `{output_1}`,
  then `{output_2}` replaced in turn, so a value holding a later placeholder
  is filled too. Then it is stripped and split like `prompt_to_chatml`
  (system + user, each stripped).
- **Swap coin.** `random.Random("is_switched_outputs" + instruction + "0")`
  (`RandomSwitchTwoColumnsProcessor`, annotator seed 0). It depends on the
  instruction only.
- **Request.** `max_tokens: 1`, `temperature: 1`, `top_p: 1` (the default of
  alpaca_eval's OpenAI helper), `logprobs`, `top_logprobs: 5`, and no seed.
  The verdict is the first generated token, which is why thinking has to be
  off.
- **Preference.** 2 − P(m) / (P(m) + P(M)) over the top 5 (exact tokens; a
  token listed twice counts its last logprob), mapped back with 3 − x when
  swapped.
  - Identical outputs get 1.5 without a call.
  - No `m`/`M` among the top 5 means no verdict: the row is left out of WR and
    kept in LC. There is no retry: upstream stores the row as missing.
- **Metrics.** WR = mean(preference − 1) with SE = sem. LC = the mean of the
  fit's predictions at zero length difference over all instructions, and LC SE
  = their sem.
- **LC fit.**
  - The `df_gamed` rows come first (weight 0.2 / 2, model flag 0), then the
    model's rows in dataset order (weight 1); rows without a verdict are
    dropped after that.
  - The design is [tanh(std_delta_len), instruction_difficulty, model flag],
    with no intercept. `std_delta_len` = (len(reference) − len(output)) in
    characters, over its ddof-1 std across all instructions.
  - Soft labels by row duplication; L1 `LogisticRegressionCV` (liblinear,
    GroupKFold 5, the continuous log-loss scorer, `random_state=123`).
  - The difficulty comes from `df_gamed`'s first row per index, by row
    position. The code checks that rows 0..804 hold indices 0..804, so this
    can never silently differ from upstream.
- **Headline.** LC, alpaca_eval's sort key for AlpacaEval 2.

Not specified, chosen (**unreviewed**):
- **Names.** `alpaca_eval2`, `alpaca_eval_tasks.py`, `_lc_glm.py`.
- **Dictionary lookup.** The key is the served model id without any path
  prefix.
  - Initial entries: DeepSeek-V4.1-Flash, -1017 and -1214
    (`thinking_mode: chat`); Qwen3.5-27B, Qwen3.5-35B-A3B, Qwen3.6-27B(-FP8),
    Qwen3.6-35B-A3B(-FP8), Qwen3.8-27B(-FP8) and Qwen3.8-Flash-Next(-FP8)
    (`enable_thinking: false`).
  - Each was checked against the model's `chat_template.jinja` on the Hub on
    2026-12-17. Qwen3.8-2.4T-A95B is left out: its template raises on
    `enable_thinking: false`.
- **Where the crash happens.** The lookup runs in `cli.run()` when the judge is
  connected, after the datasets are checked and before the run folder exists.
- **Reasoning guard.** A judge reply that carries reasoning raises:
  `ContentReasoning`, or `<think>`/`</think>` in the content or the generated
  token. The sample errors and, after Inspect's retries, `alpaca_eval2` ends
  as `error` while the other benchmarks continue. A server whose reasoning
  parser moves the one-token answer into `reasoning_content` trips it too.
- **Judge connection.** A second judge connection without the config's
  sampling (`Benchmark.judge = "official"`), with the switch as the per-call
  `extra_body`.
- **Text.** Responses are stripped, as in hh_helpful_winrate. The reference is
  used verbatim.
- **Repeats.**
  - Each repeat is one official evaluation with its own LC fit.
  - The means are over (problem, repeat) pairs and `per_repeat` is added.
  - The stderr is clustered by problem. WR's is the ratio stderr over problems
    with at least one verdict, which equals alpaca_eval's SE with one repeat.
- **Judge replies without logprobs.** A reply without logprobs (e.g. a
  context-length error returned as content) is no verdict. alpaca_eval would
  stop the whole evaluation there.
- **Output fields.** `n_no_verdict` is reported. alpaca_eval's other
  leaderboard columns (discrete win rate, n_wins, n_draws, avg_length) are
  not.
- **Benchmark-level metrics.** These go through a new `Benchmark.aggregate`
  hook; the stderr helpers moved to `custom_eval/stats.py` so benchmarks can
  use them.
- **scikit-learn pinned to 1.7.2.** The official code runs on it unchanged and
  without warnings. 1.8 and 1.9 give the same numbers with FutureWarnings
  (`penalty` deprecated), and in 1.10 the official code fails (`penalty`
  removed).

Deviations from the official evaluation:
- **Judge.** The run's open-weight judge with its thinking off, not GPT-4
  Turbo (`gpt-4-1106-preview`).
- **LC regularization rows.** They and the instruction difficulties were
  estimated with GPT-4 Turbo. alpaca_eval uses them for every annotator, so
  the suite does too, but they do not describe the run's judge.
- **Policy.** The user's system prompt and sampling. BPO followed SimPO's
  decoding settings and templates.

Verified 2026-12-17:
- **Reference code.** Upstream ran in a scratch venv with alpaca_eval 0.6.6
  from PyPI and scikit-learn 1.7.2.
- **Published annotations.** Four leaderboard models
  (`results/<model>/weighted_alpaca_eval_gpt4_turbo/annotations.json`:
  Meta-Llama-3-8B-Instruct, Qwen2-72B-Instruct, gpt-4o-2024-05-13,
  Mistral-7B-Instruct-v0.2).
  - Our swap coin and parser applied to the stored judge replies (top-5
    logprobs) reproduce all 3,206 stored preferences, to the files'
    10-decimal rounding. 14 identical outputs carry 1.5 without a reply.
  - Our aggregate gives alpaca_eval's WR, SE, LC and LC SE to the last one or
    two digits. Llama-3-8B: LC 22.976638356246678, WR 22.56990260931677.
  - The leaderboard CSV shipped with alpaca_eval holds slightly different LCs
    for some (22.92 vs 22.98 for Llama-3-8B, 57.46 vs 57.54 for gpt-4o).
    Observation only: the current official code on the published annotations
    gives ours, so the CSV comes from an earlier computation.
- **Synthetic runs.** Four runs, with 0 to 300 rows without a verdict, gave
  per-instruction LC predictions bit-identical to upstream's. The tests pin a
  synthetic case's official LC 74.50720417165847 and WR 80.31150688559322.
- **End-to-end, through the CLI on mock vLLM servers.** The real files, 2
  repeats, together with arena_hard_v01 and hh_helpful_winrate.
  - 1,604 judge requests (1,610 minus 6 identical outputs), each [system,
    user] with exactly the official parameters plus
    `chat_template_kwargs: {thinking_mode: chat}`.
  - Every recorded preference matches the mock judge's intent through the
    swap.
  - LC and WR per repeat equal alpaca_eval's `get_length_controlled_winrate`
    run on `output_raw`.
- **Failure cases.**
  - A judge not in `NO_THINKING`: exit 2, no request, no run folder.
  - A judge ignoring the switch: `alpaca_eval2` is `error` with the reason,
    arena_hard_v01 succeeds, exit 1.
  - `kill -9` and resume: `output_raw` byte-identical to the uninterrupted
    run. Resuming the finished run sent no request.

### arena_hard_v01
`lmarena-ai/arena-hard-auto` on the Hub:
- `data/arena-hard-v0.1/question.jsonl`: 500 prompts (`uid`, `prompt`);
- `data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl`: the baseline (answer =
  `messages[-1].content.answer`), joined by uid.

The order is the question file's, and the sample id is the uid.

**What is scored.** Arena-Hard-Auto v0.1's judging and score (commit `2971e34`
of the repository now at `Arena-OSS/arena-hard-auto`), ported. The run's judge
replaces GPT-4 Turbo. Code: `arena_hard_tasks.py`.

User decisions (2026-12-17):
- **Scope.** Implement Arena-Hard like BPO (§4.2: 500 queries, GPT-4 Turbo as
  judge, GPT-4-0314 as the opponent) with the suite's judge, following the
  official implementation.
- **Metric.** As in the paper: the win rate only (BPO's Table 6). The user
  first asked for length-controlled and raw win rates; after hearing that
  Arena-Hard's length control is relative to the other models in its fit
  (about the plain win rate for one model alone), they answered "implement
  like this paper".

What follows from the official code:
- **Prompts.** The system prompt and template of `config/judge_config.yaml`,
  verbatim, filled with `str.format`.
- **Games.** Game 1 has the baseline as A, game 2 has the model as A.
- **Request.** `temperature: 0` and `max_tokens: 4096`, nothing else, so no
  thinking setting is sent: the judge thinks or not by its server's default.
  This follows the user's rule to follow the official implementation.
- **Verdict.** Upstream `get_score`: exactly one distinct
  `\[\[([AB<>=]+)\]\]` label, case-sensitive.
  - Up to 2 attempts, with the follow-up turn when there is no label at all.
  - The judgment accumulates `"\n" + output` per attempt.
- **Battles.** `get_battles_from_row`: `>>` counts 3 times, `>` once, `=` is a
  tie; any other label or none gives nothing.
- **Score.** `compute_mle_elo` (duplicated battles, a tie as one win each,
  `LogisticRegression(fit_intercept=False, penalty=None, tol=1e-8)`) and
  `predict_win_rate`, without the display rounding. For one model this equals
  (weighted wins + ties / 2) / weighted battles.

Not specified, chosen (**unreviewed**):
- **Name.** `arena_hard_v01`.
- **Text read for the verdict.** The judge's final content, reasoning
  excluded; upstream reads `message.content`. A reply with only reasoning
  counts as empty text, where upstream would fail on `None`.
- **One winner for every battle.** The win rate is 1 or 0. Fit alone, the
  official fit has no finite solution and stops with an error; on the joint
  leaderboard it tends to that limit.
- **Uncertainty.** The stderr is the ratio stderr clustered by prompt,
  leaving out prompts without a battle. Upstream's 95% bootstrap interval is
  not reported.
- **Repeats.** The mean is fit on all repeats' battles; `per_repeat` is the
  fit per repeat.
- **Output fields.** `n_no_verdict` (games without a battle) is reported.
  Upstream's average token count (tiktoken) is not.
- **Text.** Responses are stripped.

Deviations from the official evaluation:
- **Judge.** The run's judge, not `gpt-4-1106-preview`. If its default thinks,
  `max_tokens: 4096` covers thinking and verdict. A judge cut off in its
  reasoning returns no label, gets the follow-up turn, and may end without a
  verdict.
- **Policy.** The user's system prompt and sampling.

Verified 2026-12-17:
- **Reference code.** `gen_judgment.py`, `show_result.py`, `utils_math.py` and
  `config/judge_config.yaml` at `2971e34`. The prompts' sha256 are pinned in
  tests.
- **Prompt fill.** Our template fill equals the `user_prompt` of all 1,000
  published games of gpt-4-0613, in both orders.
- **Published GPT-4 Turbo judgments.** Four models
  (`data/arena-hard-v0.1/model_judgment/gpt-4-1106-preview/`: gpt-4-0613,
  llama-3-8b-instruct, claude-3-haiku-20240307, gpt-4o-mini-2024-07-18).
  - `get_score` re-reads all 2,000 stored judgments to their stored labels.
  - Our score equals the official single-model fit to every printed digit,
    and the official joint fit within 5e-9: 37.90, 20.56, 41.47 and 74.94,
    the leaderboard's values.
- **End-to-end** (the run above).
  - 2,064 judge requests (2,000 games plus 64 follow-ups), each with exactly
    `temperature: 0.0` and `max_tokens: 4096`. Follow-ups are
    [system, user, assistant, user].
  - Decoy labels in `reasoning_content` were never read.
  - Win rates per repeat and pooled equal `show_result.py`'s on `output_raw`.
  - An arena-only run with a judge not in `NO_THINKING` runs (exit 0).

## LLM judge

Status, as of 2026-12-17:
- `hh_helpful_winrate`, `alpaca_eval2` and `arena_hard_v01` use the judge.
  `judge:` in the run config holds `url`, `model` and `sampling`.
  `custom_eval.judge` connects it and binds it as the model role `judge`.
- Each benchmark says how (`Benchmark.judge`):
  - `sampling` (hh_helpful_winrate) connects it with the config's `sampling`;
  - `official` (alpaca_eval2, arena_hard_v01) connects it without, so each
    request carries only the official parameters.
- `alpaca_eval2` needs the judge's thinking off (`judge_no_thinking`). The
  switch comes from `NO_THINKING`, looked up by model name; a judge not there
  stops the run (user decision 2026-12-17, see alpaca_eval2).
- The single-answer grading that existed before was never used and was removed
  on 2026-12-01. It was a `{question}`/`{response}`/`{target}` template,
  verdict markers and a verdict-to-score map.
- Each judged benchmark hard-codes its prompt and verdict reading (user
  decision 2026-12-01). A run folder whose `config.yaml` still has the old
  judge keys (`prompt`, `answer`, `scores`) no longer loads; drop those keys to
  resume it.

User decisions (2026-11-24):
- The judge is always an open-weight model served by vLLM, or the benchmark is
  not run. Judged scores are therefore not comparable to public leaderboards
  that use proprietary judges; the user states this in their reports.
- Keep it simple: no general framework (template overrides, verdict parsers,
  multiple judges). Implement judge features only when a benchmark needs them.
- A benchmark's reference outputs are the official ones (e.g. AlpacaEval's
  GPT-4-Turbo outputs). Custom references would no longer be that benchmark.
- Open: verdict from token logprobs (as AlpacaEval does officially) or from a
  sampled answer. Decide from what others do when an open-weight judge is used,
  at implementation time. Resolved for `hh_helpful_winrate` (2026-11-30): a
  sampled answer, thinking allowed, only `More helpful: X` read from the final
  content. Resolved for `alpaca_eval2` (2026-12-17): the official one-token
  logprob verdict, with the judge's thinking explicitly off. Resolved for
  `arena_hard_v01` (2026-12-17): the official sampled judgment with its label.

AlpacaEval 2.0 facts collected 2026-11-23 (`tatsu-lab/alpaca_eval`, GitHub;
the implemented details, checked against the code, are under alpaca_eval2):
- Official judge prompt: a fixed system + user message template,
  `src/alpaca_eval/evaluators_configs/alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt`.
  It shows the instruction and two outputs labelled `m` and `M` and asks for the
  label of the better one only. GitHub-only: it would have to be vendored.
- Annotator config `weighted_alpaca_eval_gpt4_turbo/configs.yaml`: judge
  `gpt-4-1106-preview`, `max_tokens: 1`, `logprobs`, `top_logprobs: 5`;
  preference = P(m) / (P(m) + P(M)); output order randomized. A thinking judge
  breaks the one-token logprob scheme unless its thinking is turned off.
- Reference outputs: HF `tatsu-lab/alpaca_eval`, `alpaca_eval_gpt4_baseline.json`
  (805, generator `gpt4_1106_preview`); instructions in the same file.
- Headline: length-controlled win rate, a logistic regression in
  `src/alpaca_eval/metrics/glm_winrate.py` (formula
  `tanh(std_delta_len) + instruction_difficulty + not_gamed_baseline - 1`);
  `instruction_difficulty.csv` is on the HF repo.
