# Tool candidates

Ideas to draw on, the user's first. Each cycle picks from them based on its analysis of earlier results (see PROTOCOL.md), so the order is not binding. Move an entry to the bottom section once a cycle decides on it.

## Fix before the next comparison

- **Empty answers**: about 35% of answers are empty in every configuration, control included, and each scores 0 (see cycle 1 in DECISIONS.md). Record raw replies and finish reasons, find the cause, and fix it. If the fix changes a fixed setting such as `max_reply_tokens`, it starts a new series. Until then, tool comparisons mix tool effects with whichever answers came back empty. Builds are affected too: an empty reply ends that session's build, and `build.json` counts them as `empty_replies`.

## Queue

1. **Smarter grep** (user's idea, from cycle 1; not implemented). Test with `grep+read+write`, or `grep+read` on a reused memory. Accept or fix what the model actually sends: flags such as `-i`, unquoted multi-word patterns. Return neighbouring turns with each match. When a broad pattern exceeds the output cap, say how many matches there were and how to narrow it, instead of cutting the list off. Consider word-stem matching and filters for speaker and date.
2. **Better system prompt for grep** (user's idea, from cycle 1; not implemented). Test with `grep+read` on a reused memory, with the current grep and with the smarter one, so the two effects can be separated. Say when to use grep instead of search (names, dates, rare words), how to write a pattern, and to answer from what is already shown. A prompt variant needs a way to be selected and recorded in the ledger.
3. **Basic bash tools over the agent's memory** (`ls`, `read`, `grep`, `write`, `bash`; implemented).
   Test as combinations, since they overlap: `search+bash`, `bash`. Questions: does exact-text search help where embeddings miss (names, dates, rare words), and which tools lead the agent to build a useful hierarchy?

## Decided

- Cycle 1 (2026-11-04): `search+grep+read` and `grep+read+write` inconclusive (diff about -0.023, no gain; see DECISIONS.md). Not added and not dropped: reworked as queue items 1 and 2.
