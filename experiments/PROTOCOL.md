# Experiment protocol

How SELab runs. The objective comes from the user's note `2_Personal/Projects/SELab/SELab.md` in their
Obsidian vault. If this file and the note disagree, the note wins: change this file to match it.

## Objective

Find the best set of tools for an agent to manage a memory directory, so that it can read and write
files and directories conveniently, for both **memory maintenance and retrieval**.

SELab continues the ideal of SETree: a knowledge base that holds different details of each fact in
different places, so that the whole can be similar to a hierarchy. SETree failed on the burden of C++
and hand-rolled algorithms. SELab follows the Bitter Lesson instead and gives the agent freedom, so
that capability can scale:

- The agent manages a memory folder like a codebase, not single files.
- It manages the memory files with tools.
- It can create subfolders to build a hierarchical structure.

## One cycle

1. **Look over** the records, results and conclusions of earlier tests.
2. **Analyze** why the previous versions did not perform well.
3. **Propose** a new tool set. Try first to enhance existing tools toward the objective. Otherwise add
   new tools or try a different set.
4. **Estimate** the impact theoretically, then with a few sample tests.
5. **Archive** the records, results and conclusions, with a brief analysis.

## How a test runs

1. **Build:** the tester agent builds the memory on its own first, using the tool set under test. It
   starts from an empty folder and receives the conversation one session at a time, in order. It decides
   what to keep and how to organize it, and sees no questions at this stage.
2. **Answer:** the agent then answers each question from the memory it built. The memory is read-only
   here, so answers cannot affect each other.

Reuse a built memory (`--memory <id>`) when the build tools are not the focus of the experiment. Build
a new one when they are.

Cycle 1's runs started from a prepared `turns.txt`. They test something else, so they are not comparable
with later runs.

## Test budget

Use tests wisely, to avoid wasting tokens.

- **Daily limit:** fewer than 1/10 of the full set. LoCoMo has 1986 questions, so at most 198 per day
  (UTC), counted across every agent run that day, including controls and repeats. `selab.agent` refuses
  a run that would go over.
- **Build tokens:** tracked separately from questions, and they do not count toward the daily limit.
  Check them with `python3 -m selab.ledger usage`. Each conversation needs its own build, so sample
  tests that build should use only one or two conversations (`--conv`).
- **Full set:** only when releasing a SELab version, using `--release`.

For scale, `--per-category 1` is at most 50 questions over all ten conversations, and `--per-category 4`
is 196, nearly the whole day's limit. Choose the sample size for each test.

## Deciding on a tool

There is no deterministic way to decide on a tool, so no score or threshold settles it. Scores assist
the judgement, alongside the theoretical reasoning and what the agent did in the transcripts (`runs/`).
Each decision's record says how uncertain it is.

Scores from small samples are noisy. In cycle 1, two runs of the same set on the same 196 questions
scored 0.258 and 0.218, and 20 questions give an interval of about ±0.10.

## Conventions

These are working habits, not part of the note. Change them freely.

- **Comparisons:** compare runs with the same model, settings and questions, using
  `python3 -m selab.ledger compare <ids> vs <ids>`. Run a fresh control, since the LLM endpoint drifts.
- **Recording:** record runs with `--record --note "<cycle>: <why>"`.
- **Tests:** `python3 -m pytest tests` passes before any LLM call.
- **Dropped tools:** keep them in `selab/tools.py`, so old runs stay reproducible.

## Where things are kept

| File | What it holds |
|---|---|
| `active.json` | the current best tool set and its settings |
| `CANDIDATES.md` | ideas to try, and known gaps against the objective |
| `ledger.jsonl`, `runs/` | every recorded run (see `selab/ledger.py`) |
| `usage.jsonl` | questions and build tokens spent, for the daily limit |
| `memories/<id>/` | each built memory, with its build tokens and transcripts (see `selab/build.py`) |
| `DECISIONS.md` | one brief entry per cycle |

## DECISIONS.md entry

```
## <date> cycle <n>: <one line>
- why: <what the earlier versions got wrong>
- proposed: <tool set>, expected impact: <theoretical reasoning>
- tested: <runs, their total questions, the memory used, build tokens>
- results: <numbers, what the transcripts showed, how uncertain>
- conclusion: <what changes, and the active set now>
```
