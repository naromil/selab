# Decisions

One entry per cycle, newest last. The template is in PROTOCOL.md.

## 2026-11-04 cycle 1: first series; exact-text tools (grep, read, write) against the search baseline
- tested: `search+grep+read` (runs 20261104-003012, -003303), `grep+read+write` (20261104-003602, -003901), all on dev (seed 0)
- control: `search` score 0.238 on dev (runs 20261104-002428, -002711); two control runs on holdout (seed 1) score 0.227 (20261104-004200, -004501), recorded as the first-cycle controls and not used for any decision
- results: search+grep+read: diff -0.023 [-0.056, +0.014], tokens 1853 vs 2678 (-31%); grep+read+write: diff -0.024 [-0.058, +0.011], tokens 1008 (-62%), evidence ever shown 0.70 vs 0.86
- holdout: not run (no candidate passed the dev rule)
- decision: both dropped. Neither reached diff >= +0.02 with a lower bound above 0; the token rule needs |diff| < 0.01, and both diffs are about -0.023 (not significant, but not neutral either). Leave-one-out is not applicable to a one-tool set.
- active set now: search
- notes: the model is z-ai/glm-5.3-flash (series starts here). Two search runs differed by 0.04 (0.258 vs 0.218), larger than the 0.01 the protocol assumes, so the dev control is noisy. grep is used on ~50% of questions alongside search, but multi-hop (cat 1) drops (0.20 -> 0.15) and temporal stays flat. grep+read+write uses grep on nearly every question, reads 62% fewer tokens but shows the evidence far less often (0.70). Worth retrying: grep as an add-on if the model prompt tells it to try search first and grep only for names and dates; `search+bash`; `bash` alone were not tested. Consider more per-category questions on the next control to shrink the interval.
