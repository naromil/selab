"""LoCoMo inputs, shared by eval.py and agent.py.

One item per dialog turn, prefixed with its session date and speaker
("[8 May, 2023] Caroline: ..."), so who/when questions are answerable. Read
from data/locomo/locomo10.json (scripts/fetch_data.sh).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .paths import DATA

DATASET = DATA / "locomo/locomo10.json"


@dataclass
class Conversation:
    id: str
    items: list[str]  # turn texts; item id == index
    turn_index: dict[str, int]  # dia_id -> item index
    qas: list[dict]  # {question, answer, category, evidence: [dia_id]}


def load_conversations(ids: list[str] | None = None) -> list[Conversation]:
    out = []
    for raw in json.loads(DATASET.read_text()):
        if ids and raw["sample_id"] not in ids:
            continue
        conv = raw["conversation"]
        items, turn_index = [], {}
        session = 1
        while f"session_{session}" in conv:
            date = conv.get(f"session_{session}_date_time", "").split(" on ")[-1]
            for turn in conv[f"session_{session}"]:
                turn_index[turn["dia_id"]] = len(items)
                items.append(f"[{date}] {turn['speaker']}: {' '.join(turn['text'].split())}")
            session += 1
        qas = [
            {
                "question": q["question"],
                "answer": q.get("answer"),
                "category": q["category"],
                "evidence": [e for e in q.get("evidence", []) if e in turn_index],
            }
            for q in raw["qa"]
        ]
        out.append(Conversation(raw["sample_id"], items, turn_index, qas))
    return out


def export_memory(conv: Conversation, dest: str | Path) -> Path:
    """Write what an agent may read: turns.txt, one turn per line (line n is item id n-1).

    Only the turns: the questions, gold answers and evidence stay out.
    """
    path = Path(dest) / "turns.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(item + "\n" for item in conv.items))
    return path
