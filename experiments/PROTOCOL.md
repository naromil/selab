# Experiment protocol

How tool experiments run, how tools are kept or dropped, and what each cycle leaves behind. A
scheduled task follows this file, so change the rules here, not in the task's prompt.

## State

| File | What it holds |
|---|---|
| `active.json` | the current best tool set and the settings every comparison uses |
| `CANDIDATES.md` | the queue of tool ideas, the user's first; Claude may add ideas at the bottom |
| `ledger.jsonl`, `runs/` | every recorded run, written by `--record` (see `selab/ledger.py`) |
| `DECISIONS.md` | one entry per cycle: what was tested, the numbers, what was decided and why |

Tools are never deleted from `selab/tools.py` when dropped, so any run can be reproduced and a dropped
tool can be retried later. A tool's state (active, candidate, dropped) lives in these files only.

## Fixed settings

Every comparison uses the settings in `active.json` (model, budget, steps, per_category). Two
question samples:

- **dev**: `--seed 0`, used for all selection decisions.
- **holdout**: `--seed 1`, used only to confirm a change to the active set before it is made, so that
  repeated selection on dev cannot quietly overfit it.

Changing a fixed setting (a new model, a new budget) starts a new series: re-run the active set and
compare only within the series.

## One cycle

1. **Read** `active.json`, the last few `DECISIONS.md` entries and `CANDIDATES.md`.
2. **Pick** at most two candidates: the top of the queue. With an empty queue, propose one idea
   grounded in failures seen in recent runs (`runs/`: questions where the evidence was shown but the
   answer missed, or never found), add it to the queue, and test it.
3. **Implement** each candidate as a tool in `selab/tools.py`, with model-free tests in `tests/`.
   `python3 -m pytest tests` must pass before any LLM call.
4. **Run** on dev, to keep cost down in two stages (`--record --note "<cycle>: <why>"`):
   - **Screen**: one run per configuration on the full dev sample (never a smaller sample: 20 questions
     give an interval of about ±0.10, which hides every real effect). Runs: a fresh control (the LLM
     endpoint drifts, so old runs are not the control), the active set plus each candidate, the swap for
     a candidate meant to replace a tool, and leave-one-out (the active set minus one tool, one active
     tool per cycle, rotating through the set, starting with the least used by `tool_use_rate`).
   - **Confirm**: a configuration whose screening diff is `>= +0.04`, or whose `|diff| < 0.01` with at
     least 20% fewer tokens read, gets a second run and the same for the control; a leave-one-out with
     `diff > -0.01` also gets a second run before a tool is dropped. Decide on the pooled runs.
   - Cheap early drops: a candidate whose evidence-ever-shown falls by 0.10 or more against the control
     and whose diff is negative is dropped after the screening run.
   - Aim for about 4 runs per cycle.
5. **Decide** with paired comparisons against the fresh control,
   `python3 -m selab.ledger compare <control runs> vs <variant runs>`:
   - **Add** a candidate if `diff >= +0.02` and the 95% interval's lower bound is above 0, or if
     `|diff| < 0.01` and it cuts context tokens read by at least 20%. Then run the new set once on
     holdout, and the active set once as its control; the change stands only if holdout's diff is also
     positive. Holdout is for confirming an add only, never for routine control runs.
   - **Drop** an active tool if removing it costs nothing: leave-one-out `diff > -0.01` (simpler set
     wins ties), or if it was used on fewer than 5% of questions.
   - **Cap**: at most 6 active tools. To add a seventh, drop one first: the weakest leave-one-out.
   - Otherwise the candidate is **dropped**. Note in `DECISIONS.md` what would make it worth retrying.
6. **Revisit** every fourth cycle: instead of a new candidate, retry the best dropped tool against
   the current active set, since a tool can matter only in combination with others.
7. **Record**: update `active.json` if it changed, append the cycle to `DECISIONS.md` (template
   below), and commit everything in `experiments/` together with the tool code.

## Reading the numbers

196 questions give a paired 95% interval of roughly ±0.03, and two runs of the same set differed by
about 0.01 in the baseline. So differences under about 0.02 are noise, and the rules above say so.
To settle a close call, raise `--per-category` for that comparison only (it is a new sample, so run
the control on it too), rather than repeating runs on the same questions.

## DECISIONS.md entry

```
## <date> cycle <n>: <one line>
- tested: <tool sets> (runs: <ids>)
- control: <active set> score <x> (runs: <ids>)
- results: <set>: diff <d> [ci lo, hi], tokens <t>; ...
- holdout: <diff> [ci] or not run
- decision: <added / dropped / kept>, because <rule>
- active set now: <tools>
- notes: <failure patterns seen, ideas for later>
```
