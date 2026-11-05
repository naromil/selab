# Tool candidates

Ideas to draw on, the user's first. Each cycle picks from them based on its analysis of earlier results (see PROTOCOL.md), so the order is not binding. Move an entry to the bottom section once a cycle decides on it.

## Queue

- **Shorter answers** (from cycle 2). Explanations added to right answers lose the most score: about +0.12 to +0.16 in an offline estimate. Make the prompt ask for the answer alone, and test on a reused memory.
- **Tighter build loop** (from cycle 2). Sessions use all 8 steps, about 20% of calls in the `ls,read,write` build were empty, and a build costs about 30 times the conversation. Find out why the agent does not say DONE and what fills 8000 tokens, then try capping reasoning. Also consider an append or edit tool, so that small updates do not re-send whole files.
- **Replace "evidence ever shown"** (from cycle 2). It reads 0 on agent-built memory, because notes reword the turns. It needs a measure of whether the fact reached the agent, or reached the memory.
1. **Smarter grep** (user's idea, from cycle 1; not implemented). Test with `grep+read+write`, or `grep+read` on a reused memory. Accept or fix what the model actually sends: flags such as `-i`, unquoted multi-word patterns. Return neighbouring turns with each match. When a broad pattern exceeds the output cap, say how many matches there were and how to narrow it, instead of cutting the list off. Consider word-stem matching and filters for speaker and date.
2. **Better system prompt for grep** (user's idea, from cycle 1; not implemented). Test with `grep+read` on a reused memory, with the current grep and with the smarter one, so the two effects can be separated. Say when to use grep instead of search (names, dates, rare words), how to write a pattern, and to answer from what is already shown. A prompt variant needs a way to be selected and recorded in the ledger.
3. **Basic bash tools over the agent's memory** (`ls`, `read`, `grep`, `write`, `bash`; implemented).
   Test as combinations, since they overlap: `search+bash`, `bash`. Questions: does exact-text search help where embeddings miss (names, dates, rare words), and which tools lead the agent to build a useful hierarchy?

## Decided

- Cycle 1 (2026-11-04): `search+grep+read` and `grep+read+write` inconclusive (diff about -0.023, no gain; see DECISIONS.md). Not added and not dropped: reworked as queue items 1 and 2.
- Cycle 2 (2026-11-05): `ls,read,write` is the provisional active set. `bash` not ruled out. GREP, SEARCH and more answering steps showed no gain on 20 questions, which is too few to drop them (see DECISIONS.md).
