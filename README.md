# selab — a lab for agent memory

A lab for finding the best set of tools for an agent to manage a memory directory, for both memory
maintenance and retrieval. The objective and the way of working are in `experiments/PROTOCOL.md`. It
needs no other repository: the data comes from `scripts/fetch_data.sh`.

**[See every run in the browser](https://naromil.github.io/selab/)**: what each agent wrote into its memory, and
what it answered from it.

## Modules

| File | What it holds |
|---|---|
| `flat.py` | flat top-k retrieval, the baseline, and the token estimate |
| `embed.py` | all-MiniLM-L6-v2 via ONNX |
| `llm.py` | OpenAI-compatible chat client |
| `locomo.py` | LoCoMo items (one per turn, `[date] speaker: text`) |
| `locomo_score.py`, `porter.py` | official LoCoMo QA metric and its Porter stemmer |
| `eval.py` | single-shot retrieval baseline |
| `build.py` | the build phase: the agent builds its own memory folder, session by session |
| `agent.py` | the test: build or reuse a memory, then answer over a chosen tool set (`--tools`) |
| `replies.py` | reading a tool call out of a model's reply |
| `tools.py` | the tools over the agent's memory: `search` (flat top-k over its lines), `ls`, `read`, `grep`, `write`, `bash` |
| `ledger.py` | the experiment history in `experiments/`, the daily limit, and paired comparisons between runs |
| `sandbox.py` | bash sandbox for agent tools |
| `paths.py` | locations of `data/` and `out/` |

## Run

Dependencies: `numpy`, `onnxruntime`, `tokenizers` (see `pyproject.toml`).

```bash
scripts/fetch_data.sh                     # model + LoCoMo into data/ (gitignored)
python3 -m pytest tests                   # model-free unit tests
python3 -m selab.eval [--conv conv-26]
python3 -m selab.agent --llm-config chat.config.json --tools search,write --conv conv-26 [--per-category 1] [--budget 1024] [--steps 3]
python3 -m selab.agent --llm-config chat.config.json --tools grep,read --memory <id> --record --note "why"
python3 -m selab.ledger list            # or: compare <ids> vs <ids>, best, usage
python3 scripts/viewer.py                # out/viewer.html: every run's calls and answers, and each build session by session
```

`--llm-config` reads the `chat` section (`base_url`, `model`, optional `api_key`, `timeout_s`) of a
JSON file; `chat.config.json` is gitignored. Otherwise pass `--llm-base-url`/`--llm-model` and the
key via `SETR_LLM_API_KEY`. Outputs go to `out/` (gitignored).

## Experiments

`experiments/PROTOCOL.md` is the objective, the cycle, how a test runs and the test budget (at most 198
questions per day, and the full set only for a release). `active.json` is the current best tool set, `CANDIDATES.md`
the ideas and known gaps, `DECISIONS.md` what each cycle concluded, and `ledger.jsonl` with `runs/`
every recorded run, `usage.jsonl` what was spent, and `memories/` every built memory. `scripts/setup_env.sh` prepares
a fresh cloud session (bubblewrap, Python dependencies, data).

## Sandbox

Agents get bash through `Sandbox` (needs `bubblewrap`). It shows them `/memory` (read-only, or
writable with `memory_writable=True`, as the build phase uses it), a persistent writable `/work` and the host's `/usr`. The project (so `data/` with its gold answers,
and `out/`), the home dir, the environment and the network are out of reach. `selab/sandbox.py`
lists the rest of what it guarantees, and its limits.

```python
with tempfile.TemporaryDirectory() as memory, Sandbox(memory) as sandbox:
    export_memory(conv, memory)                         # the turns only, no questions or answers
    result = sandbox.run("grep -in paris /memory/turns.txt | head")
    result.output, result.exit_code, result.timed_out, result.truncated
```

Output is capped, so count `result.output` against an experiment's token budget.

Run it as a non-root user: Linux does not apply the process limit (`ulimit -u`) to root, so as root a
fork bomb is stopped only by the timeout (`test_process_limit_stops_fork_bombs` fails as root).

## Benchmark: LoCoMo

Items are one per turn, prefixed with the session date and speaker, so who/when questions are
answerable. Category labels are 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial
(checked against the question wording).

- **Single-shot (`eval.py`)**: each gold evidence turn is either **direct** (in the context verbatim)
  or **silent** (a miss).
- **Agent (`agent.py`)**: the agent builds its memory, then answers from it. The score is the official
  LoCoMo metric (F1; for adversarial questions, a point for answering "not mentioned"). "Evidence ever
  shown" is whether a gold turn reached the agent verbatim, so it undercounts when the agent's notes reword
  the turn.

## Baseline results (2026-10-30)

Flat top-k with glm-5.3-flash, 196 questions, budget 1024, 3 follow-ups. Ranges cover two runs. These
runs predate the build phase: the agent searched the original turns, not a memory it built.

| | flat |
|---|---|
| single-shot: evidence direct @1024 | 55.4% |
| agent: score, all | 0.30–0.31 |
| agent: score, adversarial | 0.33–0.35 |
| agent: evidence ever shown | 83–84% |
| agent: context tokens read | ~2350 |

## How this was made

AI agents, mainly Claude Code, wrote the code and ran the experiments. The notes and answers under
`experiments/` were written by the model being tested. I set the goal, the rule that the agent must
build its own memory, and the test budget.

I also decided what the results meant: most of the differences were noise, and the test data was too
small and too poor to settle the question. So I stopped looking for a special tool set and moved to
basic file tools, good instructions, and a separate step that reviews and connects notes later.

## Licence

[MIT](LICENSE), except the parts that come from others, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): `selab/locomo_score.py`, `experiments/runs/` and
`experiments/memories/` derive from LoCoMo and are CC BY-NC 4.0 (non-commercial), and
`selab/porter.py` is Apache-2.0.
