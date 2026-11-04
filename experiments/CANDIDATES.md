# Tool candidates

Top of the list is tested first. Move an entry to the bottom section once a cycle decides on it.

## Queue

1. **Basic bash tools over writable memory** (`ls`, `read`, `grep`, `write`, `bash`; implemented).
   Test as combinations, since they overlap: `search+bash`, `bash` (`search+grep+read` and
   `grep+read+write` were tested in cycle 1 and dropped). Question: does exact-text search help where embeddings miss (names, dates, rare words),
   and does writing notes help at all within one question?

## Decided

- Cycle 1 (2026-11-04): `search+grep+read` and `grep+read+write` dropped (diff about -0.023, no gain; see DECISIONS.md). Retry grep as an add-on with a prompt that says to search first.
