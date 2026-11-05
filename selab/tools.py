"""The agent's tools. An experiment picks a tool set by name: `--tools search,grep,read`.

Every tool is one verb the agent replies with (`GREP <pattern>`), and returns text that counts
against the token budget of one call. To add a tool: write a function `(arg, Env) -> Observation`
and register it in TOOLS. All of them work on /memory, the folder the agent builds itself (build.py).
It is writable while building and read-only while answering.
"""

from __future__ import annotations

import os
import shlex
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .flat import flat_topk, pack
from .locomo import Conversation
from .sandbox import Result, Sandbox


@dataclass
class Observation:
    text: str
    items: set[int] = field(default_factory=set)  # conversation turns shown verbatim


@dataclass
class Env:
    """What tools can use during one episode."""

    conv: Conversation
    question: str
    budget: int  # tokens per tool call
    embedder: object | None = None  # has embed(texts) -> vectors
    sandbox: Sandbox | None = None
    memory_dir: Path | None = None  # the host's path of /memory
    shown: set[int] = field(default_factory=set)  # every turn shown so far in the episode
    shown_lines: set[str] = field(default_factory=set)  # every memory line SEARCH has shown
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)  # a cache, by line text


@dataclass(frozen=True)
class Tool:
    name: str  # the verb, upper case
    usage: str  # how the agent calls it
    description: str
    run: Callable[[str, Env], Observation]
    multiline: bool = False  # the argument may span lines (file contents, scripts)
    sandboxed: bool = True
    writes: bool = False  # can change /memory, so an agent can build with it
    build_only: bool = False  # useless on the read-only memory, so left out while answering


def items_in(conv: Conversation, text: str) -> set[int]:
    """Turns that appear verbatim in a tool's output: how evidence is tracked for bash tools."""
    return {i for i, item in enumerate(conv.items) if item in text}


def _shell(env: Env, command: str) -> Observation:
    assert env.sandbox is not None, "a sandboxed tool needs Env.sandbox"
    result: Result = env.sandbox.run(command)
    text = result.output
    if result.exit_code not in (0, None) and not text:
        text = f"[exit code {result.exit_code}]"
    return Observation(text, items_in(env.conv, text))


def _path(arg: str, default: str = "/memory") -> str:
    """A path argument, relative to /memory."""
    arg = arg.strip() or default
    return arg if arg.startswith("/") else f"/memory/{arg}"


# The tools


MAX_SEARCH_FILE_BYTES = 4 * 1024 * 1024


def memory_lines(memory_dir: Path) -> list[str]:
    """Every non-empty line of the memory's files, as `path:line: text`. This runs outside the sandbox on
    a folder the agent made, so it reads regular files only: a symlink could point at the gold answers,
    and a FIFO would hang."""
    out = []
    for root, dirs, names in os.walk(memory_dir):
        dirs.sort()
        for name in sorted(names):
            path = Path(root) / name
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_SEARCH_FILE_BYTES:
                continue
            rel = path.relative_to(memory_dir)
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                if line.strip():
                    out.append(f"{rel}:{n}: {line.strip()}")
    return out


def search(arg: str, env: Env) -> Observation:
    """Flat top-k over the lines of the agent's memory: the most similar not yet shown, within the budget."""
    lines = memory_lines(env.memory_dir)
    lines = [line for line in lines if line not in env.shown_lines]
    if not lines:
        return Observation("(no lines in /memory to search)")
    missing = [line for line in lines if line not in env.embeddings]
    if missing:
        env.embeddings.update(zip(missing, env.embedder.embed(missing)))
    q = env.embedder.embed([arg.strip() or env.question])[0]
    embs = np.stack([env.embeddings[line] for line in lines])
    ids = flat_topk(embs, lines, q, env.budget)
    env.shown_lines.update(lines[i] for i in ids)
    text = "\n".join(lines[i] for i in ids)
    return Observation(text, items_in(env.conv, text))


def ls(arg: str, env: Env) -> Observation:
    return _shell(env, f"ls -la {shlex.quote(_path(arg))} && wc -l {shlex.quote(_path(arg))}/* 2>/dev/null")


def read(arg: str, env: Env) -> Observation:
    parts = arg.split()
    if not parts:
        return Observation("usage: READ <file> [first_line [last_line]]")
    path = shlex.quote(_path(parts[0]))
    try:
        first = int(parts[1]) if len(parts) > 1 else 1
        last = int(parts[2]) if len(parts) > 2 else first + 99
    except ValueError:
        return Observation("usage: READ <file> [first_line [last_line]] (line numbers are integers)")
    return _shell(env, f"sed -n '{max(1, first)},{max(first, last)}p' {path}")


def grep(arg: str, env: Env) -> Observation:
    """GREP <regex> [file]: case-insensitive, extended regex, with line numbers."""
    try:
        parts = shlex.split(arg)
    except ValueError:
        parts = arg.split()
    if not parts:
        return Observation("usage: GREP <regex> [file]")
    target = _path(parts[1]) if len(parts) > 1 else "/memory"
    return _shell(env, f"grep -rinE -- {shlex.quote(parts[0])} {shlex.quote(target)}")


def write(arg: str, env: Env) -> Observation:
    """WRITE <file> on the first line, the full new contents on the following lines."""
    head, _, body = arg.partition("\n")
    if not head.strip():
        return Observation("usage: WRITE <file>, then the contents on the next lines")
    path = shlex.quote(_path(head.strip()))
    body = body if body.endswith("\n") or not body else body + "\n"
    return _shell(
        env, f'mkdir -p "$(dirname {path})" && printf %s {shlex.quote(body)} > {path} && wc -l {path}'
    )


def bash(arg: str, env: Env) -> Observation:
    return _shell(env, arg) if arg.strip() else Observation("usage: BASH <command>")


TOOLS: dict[str, Tool] = {
    t.name.lower(): t
    for t in (
        Tool("SEARCH", "SEARCH <query>", "the lines of your /memory files most similar to the query "
             "(other lines may still matter); each call skips lines already shown", search, sandboxed=False),
        Tool("LS", "LS [dir]", "list a directory in /memory with line counts", ls),
        Tool("READ", "READ <file> [first_line [last_line]]", "print lines of a file (default 100 lines)", read),
        Tool("GREP", "GREP <regex> [file]", "case-insensitive extended-regex search with line numbers; "
             "quote a pattern with spaces", grep),
        Tool("WRITE", "WRITE <file>\\n<contents>", "create or replace a file in /memory, making any folders "
             "it needs; the contents go on the lines after the command", write, multiline=True, writes=True,
             build_only=True),
        Tool("BASH", "BASH <command>", "run any bash command (grep, sed, awk, python3, ...); /work is scratch",
             bash, multiline=True, writes=True),
    )
}  # fmt: skip


def resolve(names: str | list[str]) -> list[Tool]:
    if isinstance(names, str):
        names = [n for n in names.split(",") if n.strip()]
    unknown = [n for n in names if n.strip().lower() not in TOOLS]
    if unknown:
        raise ValueError(f"unknown tool(s) {unknown}; known: {', '.join(TOOLS)}")
    return [TOOLS[n.strip().lower()] for n in names]


def tool_set_name(tools: list[Tool]) -> str:
    return "+".join(t.name.lower() for t in tools)


def budget_bytes(budget: int) -> int:
    """Sandbox output cap that keeps one call within `budget` tokens (estimate_tokens is len // 4)."""
    return budget * 4
