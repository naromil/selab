# setree-py — a lab for agent memory

A free-form workspace for trying agent memory tools and measuring them on memory benchmarks. Each
experiment can add its own tools, and nothing here is bound to a stable design. It needs no other
repository: the data comes from `scripts/fetch_data.sh`.

The first experiment is the Selective Expansion Tree (SETree), against flat top-k retrieval.

## SETree

Flat top-k RAG returns the k closest chunks and stays silent about the rest, so an agent cannot
tell whether it missed something. SETree organizes the items into a summary tree and returns a
**tree cover**: every item is represented in the context, either verbatim or through a summary
of the group it belongs to. A summary is a signpost ("there are 23 items about X here"), so the
agent can see what it has *not* read and ask for it.

## Modules

| File | What it holds |
|---|---|
| `tree.py` | `Node`/`Tree`, fidelity DP, faithfulness |
| `retrieve.py` | capability score, greedy tree cover, context assembly |
| `cluster.py` | kNN graph, Louvain, natural sub-clustering |
| `build.py` | one-shot build: cluster levels, carry singletons, summarize bottom-up |
| `embed.py` | all-MiniLM-L6-v2 via ONNX |
| `llm.py` | OpenAI-compatible chat client |
| `locomo.py` | LoCoMo items (one per turn, `[date] speaker: text`) and the tree cache |
| `locomo_score.py`, `porter.py` | official LoCoMo QA metric and its Porter stemmer |
| `eval.py` | single-shot retrieval: SETree cover vs flat top-k at equal token budget |
| `agent.py` | agent loop: LLM answers with `EXPAND <id>` (SETree) or `SEARCH <query>` (flat) follow-ups |
| `paths.py` | locations of `data/` and `out/` |

## Run

Dependencies: `numpy`, `onnxruntime`, `tokenizers` (see `pyproject.toml`).

```bash
scripts/fetch_data.sh                         # model + LoCoMo into data/ (gitignored)
python3 -m pytest tests                       # model-free unit tests
python3 -m setree.build items.json tree.json  # LLM-free (extractive) summaries
python3 -m setree.build items.json tree.json --llm-base-url URL --llm-model M
python3 -m setree.eval [--conv conv-26] [--beta 1.0] [--llm-config chat.config.json]
python3 -m setree.agent --llm-config chat.config.json [--per-category 4] [--budget 1024] [--steps 3]
```

`--llm-config` reads the `chat` section (`base_url`, `model`, optional `api_key`, `timeout_s`) of a
JSON file; `chat.config.json` is gitignored. Otherwise pass `--llm-base-url`/`--llm-model` and the
key via `SETR_LLM_API_KEY`. `expand` is `select_cover(..., start=node_id)`: the cover of one node's
subtree. Outputs (trees, eval tables) go to `out/` (gitignored).

## Evals

LoCoMo items are one per turn, prefixed with the session date and speaker, so who/when questions
are answerable. Category labels are 1 multi-hop,
2 temporal, 3 open-domain, 4 single-hop, 5 adversarial (checked against the question wording).

### Single-shot retrieval (`eval.py`)

Each gold evidence turn is classified:

- **direct**: the turn is in the context verbatim (both methods).
- **silent** (flat): a miss — nothing in the context points to it, by construction.
- **pointer** (SETree): a summary covering ≤ 10 items covers it — a specific "look here" signal.
- **vague** (SETree): only a broad summary (> 10 items, up to the root) covers it.

A good SETree result is not "beats top-k on hit at every budget": summaries cost tokens that
top-k spends on raw items. The claim to test is that SETree turns silent misses into specific
pointers that an agent can follow up on.

### Agent loop (`agent.py`)

Both arms get the same LLM, the same token budget per retrieval call and the same number of
follow-ups. Score is the official LoCoMo metric (F1; for adversarial questions, a point for
answering "not mentioned"). "Evidence ever shown" is whether any gold turn reached the agent.

## Results (2026-10-30, glm-5.3-flash summaries and agent, 196 questions, budget 1024, 3 follow-ups)

| | flat | setree β=1 | setree β=0.3 |
|---|---|---|---|
| single-shot: evidence direct @1024 | 55.4% | 6.5% | 9.1% |
| single-shot: evidence under a ≤10-item summary @1024 | — | 6.7% | 6.0% |
| agent: score, all | 0.30–0.31 | 0.19 | 0.22 |
| agent: score, adversarial | 0.33–0.35 | 0.25 | 0.40 |
| agent: evidence ever shown | 83–84% | 38% | 41% |
| agent: context tokens read | ~2350 | ~2400 | ~2400 |

Diagnosis: summaries are ~170 tokens (4x a turn) and fan-out is wide (median 15, max 54), so a
1024-token cover holds ~6 nodes and each summary is too broad to say where an answer is. Only 35%
of the agent's expansions opened a subtree that contained the evidence.
