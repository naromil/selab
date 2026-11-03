# setree-py — a lab for agent memory

A free-form workspace for trying agent memory tools and measuring them on memory benchmarks. Each
experiment can add its own tools, and nothing here is bound to a stable design. It needs no other
repository: the data comes from `scripts/fetch_data.sh`.

## Modules

| File | What it holds |
|---|---|
| `flat.py` | flat top-k retrieval, the baseline, and the token estimate |
| `embed.py` | all-MiniLM-L6-v2 via ONNX |
| `llm.py` | OpenAI-compatible chat client |
| `locomo.py` | LoCoMo items (one per turn, `[date] speaker: text`) |
| `locomo_score.py`, `porter.py` | official LoCoMo QA metric and its Porter stemmer |
| `eval.py` | single-shot retrieval baseline |
| `agent.py` | agent loop with `SEARCH <query>` follow-ups |
| `sandbox.py` | bash sandbox for agent tools |
| `paths.py` | locations of `data/` and `out/` |

## Run

Dependencies: `numpy`, `onnxruntime`, `tokenizers` (see `pyproject.toml`).

```bash
scripts/fetch_data.sh                     # model + LoCoMo into data/ (gitignored)
python3 -m pytest tests                   # model-free unit tests
python3 -m setree.eval [--conv conv-26]
python3 -m setree.agent --llm-config chat.config.json [--per-category 4] [--budget 1024] [--steps 3]
```

`--llm-config` reads the `chat` section (`base_url`, `model`, optional `api_key`, `timeout_s`) of a
JSON file; `chat.config.json` is gitignored. Otherwise pass `--llm-base-url`/`--llm-model` and the
key via `SETR_LLM_API_KEY`. Outputs go to `out/` (gitignored).

## Sandbox

Agents get bash through `Sandbox` (needs `bubblewrap`). It shows them `/memory` read-only, a
persistent writable `/work` and the host's `/usr`. The project (so `data/` with its gold answers,
and `out/`), the home dir, the environment and the network are out of reach. `setree/sandbox.py`
lists the rest of what it guarantees, and its limits.

```python
with tempfile.TemporaryDirectory() as memory, Sandbox(memory) as sandbox:
    export_memory(conv, memory)                         # the turns only, no questions or answers
    result = sandbox.run("grep -in paris /memory/turns.txt | head")
    result.output, result.exit_code, result.timed_out, result.truncated
```

Output is capped, so count `result.output` against an experiment's token budget.

## Benchmark: LoCoMo

Items are one per turn, prefixed with the session date and speaker, so who/when questions are
answerable. Category labels are 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial
(checked against the question wording).

- **Single-shot (`eval.py`)**: each gold evidence turn is either **direct** (in the context verbatim)
  or **silent** (a miss).
- **Agent loop (`agent.py`)**: the score is the official LoCoMo metric (F1; for adversarial questions,
  a point for answering "not mentioned"). "Evidence ever shown" is whether any gold turn reached the
  agent.

## Baseline results (2026-10-30)

Flat top-k with glm-5.3-flash, 196 questions, budget 1024, 3 follow-ups. Ranges cover two runs.

| | flat |
|---|---|
| single-shot: evidence direct @1024 | 55.4% |
| agent: score, all | 0.30–0.31 |
| agent: score, adversarial | 0.33–0.35 |
| agent: evidence ever shown | 83–84% |
| agent: context tokens read | ~2350 |
