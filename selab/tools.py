"""The agent's tools. An experiment picks a tool set by name: `--tools search,grep,read`.

Every tool is one verb the agent replies with (`GREP <pattern>`), and returns text that counts
against the token budget of one call. To add a tool: write a function `(arg, Env) -> Observation`
and register it in TOOLS. Tools over /memory run in the bash sandbox, where /memory is a per-episode
copy of the conversation that the agent may change freely: `turns.txt`, one turn per line
(line n is item id n-1), as `[date] speaker: text`.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass, field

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
    item_embs: np.ndarray | None = None
    embedder: object | None = None  # has embed_one(text) -> vector
    sandbox: Sandbox | None = None
    shown: set[int] = field(default_factory=set)  # every turn shown so far in the episode
    q: np.ndarray | None = None  # the question's embedding


@dataclass(frozen=True)
class Tool:
    name: str  # the verb, upper case
    usage: str  # how the agent calls it
    description: str
    run: Callable[[str, Env], Observation]
    multiline: bool = False  # the argument may span lines (file contents, scripts)
    sandboxed: bool = True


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


def search(arg: str, env: Env) -> Observation:
    """Flat top-k: the most similar turns not yet shown, within the budget."""
    q = env.embedder.embed_one(arg) if arg.strip() else env.q
    if q is None:
        q = env.embedder.embed_one(env.question)
    ids = flat_topk(env.item_embs, env.conv.items, q, env.budget * 4)
    ids = pack(env.conv.items, [i for i in ids if i not in env.shown], env.budget)
    return Observation("\n".join(f"[id={i}] {env.conv.items[i]}" for i in ids), set(ids))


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
        Tool("SEARCH", "SEARCH <query>", "the conversation turns most similar to the query "
             "(turns not shown may still exist); each call skips turns already shown", search, sandboxed=False),
        Tool("LS", "LS [dir]", "list a directory in /memory with line counts", ls),
        Tool("READ", "READ <file> [first_line [last_line]]", "print lines of a file (default 100 lines)", read),
        Tool("GREP", "GREP <regex> [file]", "case-insensitive extended-regex search with line numbers; "
             "quote a pattern with spaces", grep),
        Tool("WRITE", "WRITE <file>\\n<contents>", "create or replace a file in /memory (e.g. notes); "
             "the contents go on the lines after the command", write, multiline=True),
        Tool("BASH", "BASH <command>", "run any bash command (grep, sed, awk, python3, ...); /memory is "
             "yours to reorganize, /work is scratch", bash, multiline=True),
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
