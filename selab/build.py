"""The build phase: the agent builds its own memory folder before it sees any question.

The conversation arrives one session at a time, in order, and the agent starts from an empty folder.
It decides what to keep and how to organize it, and can update earlier files as later sessions arrive.

A built memory is kept so that it can be reused when the build tools are not what is being tested:

  experiments/memories/<id>/build.json              who built it, and its tokens per conversation
  experiments/memories/<id>/<conv>.transcript.json  what the agent did, session by session
  experiments/memories/<id>/memory/<conv>/          the memory folder itself
"""

from __future__ import annotations

import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import ledger
from .flat import estimate_tokens
from .locomo import Conversation
from .sandbox import Sandbox
from .tools import TOOLS, Env, Tool, budget_bytes, tool_set_name
from .replies import parse_action

MEMORIES = ledger.EXPERIMENTS / "memories"

PROMPT = """You maintain a long-term memory folder, /memory, for a long conversation between two people.
The conversation reaches you one session at a time. After the last session it is gone, and you will
answer questions about it using /memory alone. You cannot see those questions now.

You decide what to keep and how to organize it. Use any files and subfolders you like, and update or
reorganize what you wrote for earlier sessions when that helps.

Tools, one call per reply:
{tools}

New session ({number} of {total}):
{session}

{history}

You have {left} tool call(s) left for this session. Reply with exactly one tool call, as plain text
starting with the tool's name, or DONE when this session is handled. Only DONE ends the session."""


NO_CALL = "It had no tool call, so nothing happened. Reply with one tool call as plain text, or DONE."


@dataclass(frozen=True)
class BuildSettings:
    tools: list[Tool]
    budget: int  # tokens per tool call
    steps: int  # tool calls per session
    reply_tokens: int  # a WRITE carries a whole file, so this is larger than an answer's limit


def can_build(tools: list[Tool]) -> bool:
    return any(t.writes for t in tools)


def build_conversation(conv: Conversation, memory_dir: Path, llm, embedder, settings: BuildSettings) -> tuple[dict, list]:
    """Build one conversation's memory in memory_dir. Returns its token stats and transcript."""
    stats = {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0, "empty_replies": 0, "unparsed_replies": 0, "cut_off_replies": 0, "sessions_unchanged": 0}
    transcript = []
    by_name = {t.name: t for t in settings.tools}
    tool_lines = "\n".join(f"  {t.usage}: {t.description}" for t in settings.tools)
    sessions = conv.sessions or [list(range(len(conv.items)))]
    with Sandbox(memory_dir, max_output_bytes=budget_bytes(settings.budget), memory_writable=True) as box:
        env = Env(conv, "", settings.budget, embedder, box, memory_dir)
        for number, ids in enumerate(sessions, 1):
            session = "\n".join(conv.items[i] for i in ids)
            history = [f"--- LS /memory ---\n{TOOLS['ls'].run('', env).text or '(empty)'}"]
            actions = []
            env.shown_lines.clear()
            before = fingerprint(memory_dir)
            for left in range(settings.steps, 0, -1):
                prompt = PROMPT.format(
                    tools=tool_lines,
                    number=number,
                    total=len(sessions),
                    session=session,
                    history="\n\n".join(history),
                    left=left,
                )
                reply = llm.complete(prompt, max_tokens=settings.reply_tokens)
                stats["llm_calls"] += 1
                stats["tokens_in"] += estimate_tokens(prompt)
                stats["tokens_out"] += estimate_tokens(reply)
                # A cut-off WRITE still saves, so its file ends early: the count shows it happened.
                stats["cut_off_replies"] += getattr(reply, "finish_reason", None) == "length"
                verb, arg, parsed = parse_action(reply, settings.tools, final="DONE")
                actions.append(f"{verb} {arg}")
                if not parsed:
                    stats["empty_replies" if not reply else "unparsed_replies"] += 1
                    history.append(f"--- your last reply ---\n{NO_CALL}")
                    continue
                if verb == "DONE":
                    break
                result = by_name[verb].run(arg, env).text
                history.append(f"--- {verb} {arg.splitlines()[0] if arg else ''} ---\n{result or '(no output)'}")
            changed = fingerprint(memory_dir) != before
            stats["sessions_unchanged"] += not changed
            transcript.append({"session": number, "changed_memory": changed, "actions": actions})
    stats.update(files_and_bytes(memory_dir))
    return stats, transcript


def fingerprint(memory_dir: Path) -> set[tuple]:
    """Enough to tell whether a session changed the memory."""
    out = set()
    for root, _dirs, names in os.walk(memory_dir):
        for name in names:
            st = os.lstat(os.path.join(root, name))
            out.add((root, name, st.st_size, st.st_mtime_ns))
    return out


def files_and_bytes(memory_dir: Path) -> dict:
    """The size of a built memory. Only regular files count, since the agent can make anything there."""
    files, total, dirs = 0, 0, 0
    for root, subdirs, names in os.walk(memory_dir):
        dirs += len(subdirs)
        for name in names:
            st = os.lstat(os.path.join(root, name))
            if stat.S_ISREG(st.st_mode):
                files += 1
                total += st.st_size
    return {"files": files, "subfolders": dirs, "bytes": total}


def build_memories(convs: list[Conversation], llm, embedder, settings: BuildSettings, workers: int = 8) -> dict:
    """Build a new memory for each conversation, and write its manifest."""
    now = datetime.now(UTC)
    memory_id = base = f"{now:%Y%m%d-%H%M%S}-{tool_set_name(settings.tools)}"
    n = 1
    while (MEMORIES / memory_id).exists():
        n += 1
        memory_id = f"{base}-{n}"
    root = MEMORIES / memory_id

    def one(conv: Conversation) -> tuple[str, dict]:
        memory_dir = root / "memory" / conv.id
        memory_dir.mkdir(parents=True)
        stats, transcript = build_conversation(conv, memory_dir, llm, embedder, settings)
        (root / f"{conv.id}.transcript.json").write_text(json.dumps(transcript, indent=1) + "\n")
        return conv.id, stats

    with ThreadPoolExecutor(workers) as pool:
        per_conv = dict(pool.map(one, convs))
    manifest = {
        "id": memory_id,
        "date": now.isoformat(timespec="seconds"),
        **ledger.code_version(),
        "build_tools": [t.name.lower() for t in settings.tools],
        "model": llm.model,
        "budget": settings.budget,
        "build_steps": settings.steps,
        "build_reply_tokens": settings.reply_tokens,
        "tokens": sum(s["tokens_in"] + s["tokens_out"] for s in per_conv.values()),
        "convs": per_conv,
    }
    (root / "build.json").write_text(json.dumps(manifest, indent=1) + "\n")
    ledger.charge_build(memory_id, manifest["tokens"])
    return manifest


def load_manifest(memory_id: str) -> dict:
    path = MEMORIES / memory_id / "build.json"
    if not path.exists():
        raise ValueError(f"no built memory {memory_id!r} in {MEMORIES}")
    return json.loads(path.read_text())


def memory_path(memory_id: str, conv_id: str) -> Path:
    return MEMORIES / memory_id / "memory" / conv_id
