"""The experiment history: every recorded run, committed to the repo.

  experiments/ledger.jsonl     one line per run: id, date, commit, tool set, model, config, metrics
  experiments/runs/<id>.json   its per-question rows, so later runs can be compared question by question
  experiments/usage.jsonl      questions and build tokens spent, for the daily limit in PROTOCOL.md

Runs are comparable only with the same model, budget, steps, question sample (conv, per_category,
seed) and harness; `compare` refuses otherwise unless --force.

    python -m selab.ledger list
    python -m selab.ledger compare <run-id> <run-id> [...]   # paired: first run(s) vs the rest
    python -m selab.ledger best                               # mean score per tool set
    python -m selab.ledger usage                              # spent today, against the daily limit
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
from datetime import UTC, datetime

from .paths import PROJECT

EXPERIMENTS = PROJECT / "experiments"
LEDGER = EXPERIMENTS / "ledger.jsonl"
RUNS = EXPERIMENTS / "runs"
USAGE = EXPERIMENTS / "usage.jsonl"
FULL_SET = 1986  # LoCoMo questions
DAILY_LIMIT = 198  # the most questions below 1/10 of the full set
# What must match for two runs' scores to be compared.
COMPARABLE = ("model", "budget", "steps", "conv", "per_category", "seed", "max_reply_tokens")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT, capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return ""


def code_version() -> dict:
    return {
        "commit": _git("rev-parse", "--short", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", "selab")),
    }


def _today() -> str:
    return f"{datetime.now(UTC):%Y-%m-%d}"


def usage_today() -> dict:
    """Questions and build tokens spent today (UTC), recorded or not."""
    today = {"questions": 0, "build_tokens": 0}
    if USAGE.exists():
        for line in USAGE.read_text().splitlines():
            entry = json.loads(line)
            if entry["date"] == _today():
                today["questions"] += entry.get("questions", 0)
                today["build_tokens"] += entry.get("build_tokens", 0)
    return today


def _log_usage(entry: dict) -> None:
    USAGE.parent.mkdir(parents=True, exist_ok=True)
    with USAGE.open("a") as f:
        f.write(json.dumps({"date": _today(), **entry}) + "\n")


def over_daily_limit(questions: int) -> str | None:
    """Why `questions` more would break the daily limit, if they would."""
    spent = usage_today()["questions"]
    if spent + questions <= DAILY_LIMIT:
        return None
    return f"{questions} questions would make {spent + questions} today (UTC), over the daily limit of {DAILY_LIMIT}"


def charge_questions(questions: int, note: str = "") -> None:
    """Spend questions before asking them, so that a run that crashes still counts."""
    _log_usage({"questions": questions, "note": note})


def charge_build(memory_id: str, tokens: int) -> None:
    _log_usage({"build_tokens": tokens, "memory": memory_id})


def metrics(rows: list[dict]) -> dict:
    def mean(xs: list) -> float | None:
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 4) if xs else None

    out = {k: mean([r[k] for r in rows]) for k in ("score", "evidence_seen", "tokens", "followups")}
    for cat in sorted({r["category"] for r in rows}):
        out[f"score_cat{cat}"] = mean([r["score"] for r in rows if r["category"] == cat])
    used: dict[str, int] = {}
    for r in rows:
        for t in r.get("tools_used", []):
            used[t.lower()] = used.get(t.lower(), 0) + 1
    out["tool_use_rate"] = {t: round(n / len(rows), 3) for t, n in sorted(used.items())}
    out["empty_answers"] = sum(not r.get("answer") for r in rows)
    out["cut_off_replies"] = sum(r.get("cut_off_replies", 0) for r in rows)
    out["unparsed_replies"] = sum(r.get("unparsed_replies", 0) for r in rows)
    out["n"] = len(rows)
    return out


def record(rows: list[dict], tools: list[str], model: str, config: dict, note: str = "") -> str:
    now = datetime.now(UTC)
    run_id = base = f"{now:%Y%m%d-%H%M%S}-{'+'.join(tools)}"
    n = 1
    while (RUNS / f"{run_id}.json").exists():
        n += 1
        run_id = f"{base}-{n}"
    entry = {
        "id": run_id,
        "date": now.isoformat(timespec="seconds"),
        **code_version(),
        "tools": tools,
        "model": model,
        **config,
        "note": note,
        "metrics": metrics(rows),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{run_id}.json").write_text(json.dumps(rows, indent=1) + "\n")
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return run_id


def entries() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]


def _key(row: dict) -> tuple:
    return (row["conv"], row["question"])


def _scores(run_id: str) -> dict[tuple, float]:
    return {_key(r): r["score"] for r in json.loads((RUNS / f"{run_id}.json").read_text())}


def paired(a_ids: list[str], b_ids: list[str], resamples: int = 2000, seed: int = 0) -> dict:
    """Mean per-question score of B minus A (each side averaged over its runs), with a bootstrap 95%
    interval over questions. Averaging repeat runs per question removes some of the LLM's noise."""

    def avg(ids: list[str]) -> dict[tuple, float]:
        runs = [_scores(i) for i in ids]
        common = set.intersection(*(set(r) for r in runs))
        return {k: statistics.mean(r[k] for r in runs) for k in common}

    a, b = avg(a_ids), avg(b_ids)
    keys = sorted(set(a) & set(b))
    diffs = [b[k] - a[k] for k in keys]
    rng = random.Random(seed)
    boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
    return {
        "n": len(keys),
        "a": round(statistics.mean(a[k] for k in keys), 4),
        "b": round(statistics.mean(b[k] for k in keys), 4),
        "diff": round(statistics.mean(diffs), 4),
        "ci95": (round(boot[int(0.025 * resamples)], 4), round(boot[int(0.975 * resamples)], 4)),
        "b_better": sum(d > 0 for d in diffs),
        "a_better": sum(d < 0 for d in diffs),
    }


def check_comparable(runs: list[dict]) -> list[str]:
    mismatched = [k for k in COMPARABLE if len({json.dumps(r.get(k)) for r in runs}) > 1]
    # Runs from before the build phase started from a prepared turns.txt: a different test.
    if len({bool(r.get("memory")) for r in runs}) > 1:
        mismatched.append("memory (agent-built or prepared)")
    return mismatched


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    c = sub.add_parser("compare", help="paired comparison; ids before `vs` are A, after are B")
    c.add_argument("ids", nargs="+", help="A1 [A2 ...] vs B1 [B2 ...]")
    c.add_argument("--force", action="store_true")
    sub.add_parser("best")
    sub.add_parser("usage")
    args = ap.parse_args()
    runs = {e["id"]: e for e in entries()}

    if args.cmd == "list":
        for e in runs.values():
            m = e["metrics"]
            print(
                f"{e['id']}  {'+'.join(e['tools']):28} {e['model']:20} b{e['budget']} s{e['steps']} "
                f"score={m['score']} evidence={m['evidence_seen']} tokens={m['tokens']} "
                f"memory={e.get('memory', 'prepared')} build_tokens={e.get('build_tokens', '-')}  {e['note']}"
            )
    elif args.cmd == "compare":
        if "vs" not in args.ids:
            ap.error("usage: compare A1 [A2 ...] vs B1 [B2 ...]")
        i = args.ids.index("vs")
        a_ids, b_ids = args.ids[:i], args.ids[i + 1 :]
        mismatched = check_comparable([runs[r] for r in a_ids + b_ids])
        if mismatched and not args.force:
            ap.error(f"runs differ in {mismatched}; not comparable (--force to compare anyway)")
        result = paired(a_ids, b_ids)
        for side, ids in (("a", a_ids), ("b", b_ids)):
            result[f"{side}_memory"] = sorted({runs[r].get("memory", "prepared") for r in ids})
        print(json.dumps(result))
    elif args.cmd == "best":
        groups: dict[tuple, list[float]] = {}
        for e in runs.values():
            key = ("+".join(e["tools"]), *(json.dumps(e.get(k)) for k in COMPARABLE), e.get("memory", "prepared"))
            groups.setdefault(key, []).append(e["metrics"]["score"])
        for key, scores in sorted(groups.items(), key=lambda kv: -statistics.mean(kv[1])):
            print(f"{statistics.mean(scores):.4f}  runs={len(scores)}  {key[0]}  {' '.join(key[1:])}")
    elif args.cmd == "usage":
        today = usage_today()
        print(f"questions today (UTC): {today['questions']} of {DAILY_LIMIT}; build tokens: {today['build_tokens']}")


if __name__ == "__main__":
    main()
