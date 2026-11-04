# Decisions

One entry per cycle, newest last. The template is in PROTOCOL.md.

## 2026-11-04 cycle 1: first series; exact-text tools (grep, read, write) against the search baseline
- tested: `search+grep+read` (runs 20261104-003012, -003303), `grep+read+write` (20261104-003602, -003901), all on dev (seed 0)
- control: `search` score 0.238 on dev (runs 20261104-002428, -002711); two control runs on holdout (seed 1) score 0.227 (20261104-004200, -004501), recorded as the first-cycle controls and not used for any decision
- results: search+grep+read: diff -0.023 [-0.056, +0.014], tokens 1853 vs 2678 (-31%); grep+read+write: diff -0.024 [-0.058, +0.011], tokens 1008 (-62%), evidence ever shown 0.70 vs 0.86
- holdout: not run (no candidate passed the dev rule)
- decision: neither added, neither dropped; inconclusive, both stay candidates for rework. (Revised at the user's request; this entry first said "both dropped".) Neither met the add rule, and the active set does not change. But these runs tested one grep implementation behind one prompt, so they cannot show that exact-text search is unhelpful: a smarter grep or a better prompt could change the result. The data below points at both. Leave-one-out is not applicable to a one-tool set.
- active set now: search
- notes: the model is z-ai/glm-5.3-flash (series starts here). Two search runs differed by 0.04 (0.258 vs 0.218), larger than the 0.01 the protocol assumes, so the dev control is noisy.
  - Empty answers limit every configuration: 134 of 392 answers in the control are empty, 147 in search+grep+read and 137 in grep+read+write, and each scores 0. Non-empty answers score 0.362, 0.345 and 0.330. In search and search+grep+read the evidence had been shown for about 78% of the empty answers. `Llm.complete` turns missing content into `""` and `parse_action` reads that as an empty ANSWER. Cause of the missing content not confirmed; raw replies are not recorded, and `max_reply_tokens` 400 used up by reasoning is one thing to check. Evidence shown is about the same for search+grep+read and search (0.85 vs 0.85), so these runs do not isolate grep's effect on retrieval.
  - How the model used grep (recorded calls replayed offline with Python regex, so approximate), search+grep+read / grep+read+write: malformed 12% / 16% (`GREP -i "adopt" file` takes `-i` as the pattern; an unquoted `theme park` takes `park` as the file), no matches 18% / 7%, over the 4096-byte output cap 11% / 29%. Results have no neighbouring turns and no ranking, and the prompt gives no guidance on when to use grep.
  - The earlier idea of telling the model to search first is not enough on its own: with `search` in the set, a search for the question already runs before the first call. grep+read+write has no such start, which may explain why it shows the evidence less often (0.70).
  - Multi-hop (cat 1) fell from 0.20 to 0.15 with search+grep+read, and temporal stayed flat. Retests are queued in CANDIDATES.md.
