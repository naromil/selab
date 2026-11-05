"""Reading a tool call out of a model's reply, for both the build and the answer phase."""

from __future__ import annotations

import re

from .tools import TOOLS, Tool


def parse_action(reply: str, tools: list[Tool] | None = None, final: str = "ANSWER") -> tuple[str, str, bool]:
    """The verb, argument, and whether a verb was found. `final` is the verb that ends the turn, and a
    reply with no verb counts as it.

    A caller should not take an empty reply or one with no verb as `final` without checking the flag, since
    it usually means the model wrote its call in some other form.

    The call is the last `VERB[:] arg` in the reply. The argument may continue on later lines: joined
    into one line, except for multiline tools (file contents, scripts), whose text is kept as written."""
    tools = tools if tools is not None else [TOOLS["search"]]
    verbs = [final, *(t.name for t in tools)]
    # A call starts a line, or follows the <tool_call> tag this model sometimes writes mid-line.
    action_re = re.compile(rf"(?:^[ \t`]*|<tool_call>\s*)({'|'.join(verbs)})\b[ \t]*:?", re.IGNORECASE | re.MULTILINE)
    reply = reply.replace("</tool_call>", "")
    matches = list(action_re.finditer(reply))
    multiline = {t.name for t in tools if t.multiline}
    # the first multiline call wins: its text may itself contain lines that look like calls
    for m in matches:
        if m.group(1).upper() in multiline:
            return m.group(1).upper(), _strip_fence(reply[m.end() :]), True
    if not matches:
        return final, reply.strip(), False
    m = matches[-1]
    return m.group(1).upper(), " ".join(reply[m.end() :].split()).strip("`").strip(), True


def _strip_fence(text: str) -> str:
    text = text.strip("\n").rstrip()
    lines = text.split("\n")
    if len(lines) > 1 and lines[-1].strip() == "```":
        lines = lines[:-1]
    text = "\n".join(lines)
    return text[1:-1] if text.startswith("`") and text.endswith("`") and "\n" not in text else text
