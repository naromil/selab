"""Write out/viewer.html: a page for looking at what the agent did, run by run and session by session.

    python3 scripts/viewer.py [--out out/viewer.html]

Reads experiments/ (ledger, runs, memories) and data/locomo (the source conversation and the evidence
turns behind each question). Runs record the agent's calls but not what the tools returned, so the
page rebuilds READ, LS and GREP output from the saved memory (GREP with Python's re, so approximate).
SEARCH and BASH output cannot be rebuilt and is marked as not recorded.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selab.locomo import load_conversations  # noqa: E402
from selab.paths import OUT, PROJECT  # noqa: E402

EXPERIMENTS = PROJECT / "experiments"

# Invalid runs and memories, from DECISIONS.md (cycle 2 notes): replies with no call counted as DONE.
INVALID = {
    "20261105-021434-bash",
    "20261105-021716-ls+read+write",
    "20261105-020807-bash",
    "20261105-020807-ls+read+write",
}

CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


def memory_files(memory_id: str) -> dict[str, dict[str, str]]:
    """{conv: {path relative to /memory: text}} for a saved memory."""
    root = EXPERIMENTS / "memories" / memory_id / "memory"
    out: dict[str, dict[str, str]] = {}
    if not root.is_dir():
        return out
    for conv_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        out[conv_dir.name] = {
            str(f.relative_to(conv_dir)): f.read_text(errors="replace")
            for f in sorted(conv_dir.rglob("*"))
            if f.is_file()
        }
    return out


def rel(path: str) -> str:
    path = path.strip()
    if path.startswith("/memory"):
        path = path[len("/memory"):]
    return path.strip("/")


def replay(verb: str, arg: str, files: dict[str, str]) -> tuple[str | None, str]:
    """(output, how it was obtained) for one answering call, or (None, reason)."""
    if verb == "READ":
        parts = arg.split()
        if not parts:
            return None, "no file given"
        text = files.get(rel(parts[0]))
        if text is None:
            return "(no such file in the saved memory)", "rebuilt"
        try:
            first = int(parts[1]) if len(parts) > 1 else 1
            last = int(parts[2]) if len(parts) > 2 else first + 99
        except ValueError:
            return "(bad line numbers)", "rebuilt"
        lines = text.splitlines()[max(1, first) - 1: max(first, last)]
        return "\n".join(lines), "rebuilt from the saved memory (output cap not applied)"
    if verb == "LS":
        prefix = rel(arg)
        names = sorted(
            {p[len(prefix):].lstrip("/").split("/")[0] for p in files if p.startswith(prefix)} - {""}
        )
        return "\n".join(names) or "(empty)", "rebuilt (names only)"
    if verb == "GREP":
        import shlex

        try:
            parts = shlex.split(arg)
        except ValueError:
            parts = arg.split()
        if not parts:
            return None, "no pattern given"
        try:
            pattern = re.compile(parts[0], re.I)
        except re.error as e:
            return f"(pattern does not compile in Python: {e})", "replayed"
        target = rel(parts[1]) if len(parts) > 1 else ""
        hits = []
        for path, text in files.items():
            if target and not (path == target or path.startswith(target.rstrip("/") + "/")):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    hits.append(f"{path}:{n}:{line}")
        return "\n".join(hits) or "(no matches)", "replayed offline with Python re (approximate)"
    if verb in ("SEARCH", "BASH"):
        return None, "output not recorded"
    return None, ""


def build_data() -> dict:
    ledger = [json.loads(line) for line in (EXPERIMENTS / "ledger.jsonl").read_text().splitlines() if line.strip()]
    conv_ids = sorted({c for r in ledger for c in (r.get("conv") or [])}) or None
    convs = {c.id: c for c in load_conversations(conv_ids)}

    evidence = {}  # (conv, question) -> evidence turn texts
    for c in convs.values():
        for qa in c.qas:
            evidence[(c.id, qa["question"])] = [c.items[c.turn_index[e]] for e in qa["evidence"]]

    mem_cache: dict[str, dict] = {}

    def files_for(memory_id: str | None, conv: str) -> dict[str, str]:
        if not memory_id:  # cycle 1: the prepared turns.txt
            c = convs.get(conv)
            return {"turns.txt": "\n".join(c.items)} if c else {}
        if memory_id not in mem_cache:
            mem_cache[memory_id] = memory_files(memory_id)
        return mem_cache[memory_id].get(conv, {})

    runs = []
    for r in ledger:
        path = EXPERIMENTS / "runs" / f"{r['id']}.json"
        if not path.exists():
            continue
        questions = []
        for q in json.loads(path.read_text()):
            files = files_for(r.get("memory"), q["conv"])
            steps = []
            for action in q["actions"]:
                verb, _, arg = action.partition(" ")
                out, how = replay(verb, arg, files)
                steps.append({"verb": verb, "arg": arg, "out": out, "how": how})
            questions.append({
                "conv": q["conv"], "category": q["category"], "question": q["question"],
                "gold": q["gold"], "answer": q["answer"], "score": q["score"], "tokens": q["tokens"],
                "cut_off": q.get("cut_off_replies", 0), "unparsed": q.get("unparsed_replies", 0),
                "evidence": evidence.get((q["conv"], q["question"]), []), "steps": steps,
            })
        runs.append({
            "id": r["id"], "date": r["date"][:10], "tools": r["tools"], "note": r.get("note", ""),
            "memory": r.get("memory"), "steps": r.get("steps"), "seed": r.get("seed"),
            "score": r["metrics"]["score"], "tokens": r["metrics"]["tokens"],
            "invalid": r["id"] in INVALID, "questions": questions,
        })

    memories = []
    for mdir in sorted((EXPERIMENTS / "memories").iterdir()):
        build = json.loads((mdir / "build.json").read_text())
        files = memory_files(mdir.name)
        for conv, stats in build.get("convs", {}).items():
            transcript = json.loads((mdir / f"{conv}.transcript.json").read_text())
            c = convs.get(conv)
            sessions = []
            for s in transcript:
                ids = c.sessions[s["session"] - 1] if c else []
                acts = [dict(zip(("verb", "arg"), a.split(" ", 1) + [""])) for a in s["actions"]]
                sessions.append({
                    "session": s["session"], "changed": s.get("changed_memory"),
                    "turns": [c.items[i] for i in ids] if c else [],
                    "actions": acts,
                })
            memories.append({
                "id": mdir.name, "conv": conv, "tools": build["build_tools"], "date": build["date"][:10],
                "build_steps": build.get("build_steps"), "stats": stats, "invalid": mdir.name in INVALID,
                "files": files.get(conv, {}), "sessions": sessions,
            })
    return {"runs": runs, "memories": memories, "categories": CATEGORIES}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SELab Run Viewer</title>
<link rel="icon" href="data:,">
<style>
:root{--bg:#fbfbfa;--panel:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e3de;--accent:#2f5bd3;--warn:#a35a00;--bad:#b3261e;
--s0:#f4d6d3;--s1:#f7e3c4;--s2:#eef0c8;--s3:#d5ecd0;--s4:#b9e0b4;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#151514;--panel:#1e1e1c;--ink:#e9e8e3;--muted:#9a9993;--line:#33332f;--accent:#8aa8ff;--warn:#e0a35a;--bad:#ff8a80;
--s0:#5a2723;--s1:#5a4220;--s2:#4a4b22;--s3:#2b4a2a;--s4:#22602a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel);position:sticky;top:0;z-index:5}
header h1{font-size:15px;margin:0}nav button{background:none;border:0;padding:6px 10px;color:var(--muted);cursor:pointer;font:inherit;border-radius:6px}
nav button.on{color:var(--ink);background:var(--bg);font-weight:600}
main{padding:16px}.intro{max-width:92ch;margin:0 0 16px}.intro p{margin:0 0 6px}.intro a{color:var(--accent)}.muted{color:var(--muted)}.small{font-size:12px}
.bar{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin-bottom:12px}
.chip{display:inline-flex;gap:5px;align-items:center;border:1px solid var(--line);border-radius:14px;padding:2px 9px;background:var(--panel);font-size:12px;cursor:pointer}
.chip input{margin:0}.chip.invalid{border-style:dashed;color:var(--muted)}
table{border-collapse:collapse;background:var(--panel)}th,td{border:1px solid var(--line);padding:4px 6px;vertical-align:top}
th{font-size:11px;font-weight:600;text-align:left;max-width:110px}th .muted{font-weight:400}
td.q{max-width:460px;cursor:pointer}td.q:hover{color:var(--accent)}tr.sel td.q{color:var(--accent);font-weight:600}
td.s{font-family:var(--mono);font-size:12px;text-align:center;cursor:pointer;min-width:52px}td.s:hover{outline:2px solid var(--accent)}
.cat{display:inline-block;font-size:10px;padding:0 5px;border-radius:4px;border:1px solid var(--line);color:var(--muted);margin-right:5px}
.scroll{overflow-x:auto}
.detail{margin-top:18px}.qhead{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:12px}
.qhead h2{font-size:16px;margin:0 0 6px}.gold{font-weight:600}
.ev{font-family:var(--mono);font-size:12px;background:var(--bg);border-left:3px solid var(--accent);padding:4px 8px;margin:4px 0;white-space:pre-wrap}
.cards{display:flex;gap:12px;overflow-x:auto;align-items:flex-start;padding-bottom:8px}
.card{flex:0 0 360px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.card.hl{outline:2px solid var(--accent)}.card h3{font-size:13px;margin:0 0 4px;display:flex;justify-content:space-between;gap:8px}
.badge{font-family:var(--mono);font-size:12px;padding:1px 6px;border-radius:4px}
.answer{border:1px solid var(--line);border-radius:6px;padding:6px 8px;margin:6px 0;white-space:pre-wrap}
.step{border-top:1px solid var(--line);padding:5px 0}.verb{font-family:var(--mono);font-weight:700;font-size:12px}
.arg{font-family:var(--mono);font-size:12px;white-space:pre-wrap;word-break:break-word}
pre{font-family:var(--mono);font-size:12px;white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 8px;margin:4px 0;max-height:360px;overflow:auto}
details>summary{cursor:pointer;color:var(--muted);font-size:12px}
.flag{color:var(--warn);font-size:12px}.bad{color:var(--bad)}
.split{display:grid;grid-template-columns:220px 1fr 1fr;gap:12px;align-items:start}
.list{background:var(--panel);border:1px solid var(--line);border-radius:8px;max-height:75vh;overflow:auto}
.list div{padding:6px 10px;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}.list div:hover{background:var(--bg)}
.list div.on{background:var(--bg);border-left:3px solid var(--accent);font-weight:600}
.pane{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;max-height:75vh;overflow:auto}
.pane h3{font-size:13px;margin:0 0 8px}.turn{font-size:13px;padding:3px 0;border-bottom:1px dashed var(--line)}
.files{display:grid;grid-template-columns:260px 1fr;gap:12px;align-items:start}
select{font:inherit;padding:4px 6px;background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:6px}
@media (max-width:800px){.split,.files{grid-template-columns:1fr}.card{flex-basis:85vw}}
</style></head><body>
<header><h1>SELab Run Viewer</h1><nav><button data-tab="q" class="on">Answering</button><button data-tab="b">Builds</button></nav>
<span class="muted small" id="gen"></span></header>
<main><div class="intro"><p><a href="https://github.com/naromil/selab">SELab</a> tests which tools an AI agent needs to keep its own memory in files. Under <b>Builds</b>, an agent reads a long
conversation one session at a time and writes notes about it. Under <b>Answering</b>, an agent answers questions with a given set of tools, one column per run: from those notes since
5 November, from the conversation itself before that. Most of the differences are noise, which is what
<a href="https://github.com/naromil/selab/blob/main/experiments/DECISIONS.md">the lab concluded</a>.</p>
<p class="muted small">Conversations, questions and gold answers: <a href="https://github.com/snap-research/locomo">LoCoMo</a> (Maharana et al., ACL 2024),
<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>, shown beside the agents' own notes, calls, answers and scores. This page is under the same licence.</p></div>
<div id="q"></div><div id="b" hidden></div></main>
<script>
const D = __DATA__;
const $ = (t, a = {}, ...kids) => { const e = document.createElement(t); for (const [k, v] of Object.entries(a)) { if (k === 'class') e.className = v; else if (k.startsWith('on')) e[k] = v; else e.setAttribute(k, v); } for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : String(k)); return e; };
const scoreBg = s => `var(--s${Math.min(4, Math.floor(s * 5 - 1e-9 < 0 ? 0 : s * 5 - 1e-9))})`;
const fmt = s => s.toFixed(2);
const runLabel = r => r.tools.join('+') + (r.steps && r.steps !== 3 ? ` ×${r.steps}` : '');
const keyOf = q => q.conv + '|' + q.question;
document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button').forEach(x => x.classList.toggle('on', x === b));
  document.getElementById('q').hidden = b.dataset.tab !== 'q'; document.getElementById('b').hidden = b.dataset.tab !== 'b';
});

// ---------- Answering ----------
const latest = D.runs.length ? D.runs[D.runs.length - 1].date : '';
const sel = new Set(D.runs.filter(r => r.date === latest && !r.invalid).map(r => r.id));
let openKey = null, hlRun = null;
function renderQ() {
  const root = document.getElementById('q'); root.replaceChildren();
  const bar = $('div', {class: 'bar'}, $('span', {class: 'muted small'}, 'Runs:'));
  let lastDate = null;
  for (const r of D.runs) {
    if (r.date !== lastDate) { bar.append($('span', {class: 'muted small'}, r.date)); lastDate = r.date; }
    const cb = $('input', {type: 'checkbox'}); cb.checked = sel.has(r.id);
    cb.onchange = () => { cb.checked ? sel.add(r.id) : sel.delete(r.id); renderQ(); };
    bar.append($('label', {class: 'chip' + (r.invalid ? ' invalid' : ''), title: `${r.id}\n${r.note}\nmemory: ${r.memory || 'turns.txt'}`}, cb, runLabel(r), $('span', {class: 'muted'}, fmt(r.score)), r.invalid ? $('span', {class: 'bad'}, 'invalid') : null));
  }
  root.append(bar);
  const runs = D.runs.filter(r => sel.has(r.id));
  if (!runs.length) { root.append($('p', {class: 'muted'}, 'Pick at least one run.')); return; }
  const rows = new Map();
  for (const r of runs) for (const q of r.questions) { const k = keyOf(q); if (!rows.has(k)) rows.set(k, {q, by: {}}); rows.get(k).by[r.id] = q; }
  const head = $('tr', {}, $('th', {}, `Question (${rows.size})`), runs.map(r => $('th', {title: r.id + '\n' + r.note}, runLabel(r), $('br'), $('span', {class: 'muted'}, r.id.slice(9, 15) + (r.memory ? ' · mem ' + r.memory.slice(9, 15) : '')))));
  const meanRow = $('tr', {}, $('td', {class: 'muted small'}, 'mean on these rows'), runs.map(r => { const v = Object.values(r.questions).map(q => q.score); return $('td', {class: 's', style: `background:${scoreBg(v.reduce((a, b) => a + b, 0) / v.length)}`}, fmt(v.reduce((a, b) => a + b, 0) / v.length)); }));
  const body = [...rows.entries()].sort((a, b) => a[1].q.category - b[1].q.category).map(([k, row]) => {
    const tr = $('tr', {class: k === openKey ? 'sel' : ''}, $('td', {class: 'q', onclick: () => { openKey = k; hlRun = null; renderQ(); }}, $('span', {class: 'cat'}, D.categories[row.q.category] || row.q.category), row.q.question));
    for (const r of runs) { const q = row.by[r.id]; tr.append(q ? $('td', {class: 's', style: `background:${scoreBg(q.score)}`, title: q.answer, onclick: () => { openKey = k; hlRun = r.id; renderQ(); }}, fmt(q.score)) : $('td', {class: 's muted'}, '–')); }
    return tr;
  });
  root.append($('div', {class: 'scroll'}, $('table', {}, $('thead', {}, head), $('tbody', {}, meanRow, body))));
  root.append($('p', {class: 'muted small'}, 'Click a question to compare every selected run on it; click a score to jump to that run. Scores are the LoCoMo token F1.'));
  if (openKey && rows.has(openKey)) root.append(detail(rows.get(openKey), runs));
  if (hlRun) setTimeout(() => document.getElementById('card-' + hlRun)?.scrollIntoView({behavior: 'smooth', block: 'nearest', inline: 'center'}), 0);
}
function detail(row, runs) {
  const q = row.q;
  const head = $('div', {class: 'qhead'}, $('h2', {}, q.question), $('div', {}, $('span', {class: 'cat'}, D.categories[q.category] || q.category), 'Gold: ', $('span', {class: 'gold'}, String(q.gold ?? '(none: adversarial)'))));
  if (q.evidence.length) head.append($('div', {class: 'muted small', style: 'margin-top:6px'}, 'Evidence turns in the source conversation:'), ...q.evidence.map(e => $('div', {class: 'ev'}, e)));
  const cards = $('div', {class: 'cards'});
  for (const r of runs) {
    const x = row.by[r.id]; if (!x) continue;
    const card = $('div', {class: 'card' + (r.id === hlRun ? ' hl' : ''), id: 'card-' + r.id},
      $('h3', {}, $('span', {}, runLabel(r), r.invalid ? $('span', {class: 'bad'}, ' invalid') : null), $('span', {class: 'badge', style: `background:${scoreBg(x.score)}`}, fmt(x.score))),
      $('div', {class: 'muted small'}, `${r.id} · ${x.tokens} tokens · ${x.steps.length - 1} calls`, x.cut_off ? $('span', {class: 'flag'}, ` · ${x.cut_off} cut off`) : null, x.unparsed ? $('span', {class: 'flag'}, ` · ${x.unparsed} unparsed`) : null),
      $('div', {class: 'answer'}, x.answer || $('span', {class: 'bad'}, '(empty answer)')));
    x.steps.forEach((s, i) => {
      if (s.verb === 'ANSWER' && i === x.steps.length - 1) return;
      const st = $('div', {class: 'step'}, $('span', {class: 'muted small'}, `${i + 1}. `), $('span', {class: 'verb'}, s.verb), ' ', $('span', {class: 'arg'}, s.arg));
      if (s.out != null) st.append($('details', {}, $('summary', {}, `output · ${s.how}`), $('pre', {}, s.out)));
      else if (s.how) st.append($('div', {class: 'muted small'}, s.how));
      card.append(st);
    });
    cards.append(card);
  }
  return $('div', {class: 'detail'}, head, cards);
}

// ---------- Builds ----------
let memId = (D.memories.filter(m => !m.invalid).slice(-1)[0] || D.memories[0] || {}).id, bView = 'sessions', sessNo = 1, filePath = null;
function doneKind(m, s, i) {
  const a = s.actions[i]; if (a.verb !== 'DONE') return null;
  const last = i === s.actions.length - 1;
  if (!a.arg.trim()) return 'empty reply (no call)';
  if (!last) return 'reply without a call';
  return s.actions.length < m.build_steps ? 'DONE' : 'DONE, or a reply without a call on the last step';
}
function renderB() {
  const root = document.getElementById('b'); root.replaceChildren();
  if (!D.memories.length) { root.append($('p', {class: 'muted'}, 'No saved memories.')); return; }
  const m = D.memories.find(x => x.id === memId);
  const pick = $('select', {onchange: e => { memId = e.target.value; sessNo = 1; filePath = null; renderB(); }}, D.memories.map(x => { const o = $('option', {value: x.id}, `${x.id} · ${x.conv}${x.invalid ? ' (invalid)' : ''}`); if (x.id === memId) o.selected = true; return o; }));
  const st = m.stats;
  root.append($('div', {class: 'bar'}, pick,
    $('span', {class: 'chip' + (bView === 'sessions' ? '' : ' invalid'), onclick: () => { bView = 'sessions'; renderB(); }}, 'Sessions'),
    $('span', {class: 'chip' + (bView === 'files' ? '' : ' invalid'), onclick: () => { bView = 'files'; renderB(); }}, 'Final files'),
    $('span', {class: 'muted small'}, `${m.tools.join('+')} · ${st.llm_calls} calls · ${(st.tokens_in + st.tokens_out).toLocaleString()} tokens · ${st.empty_replies} empty, ${st.unparsed_replies} unparsed, ${st.cut_off_replies} cut off · ${st.sessions_unchanged} sessions unchanged · ${st.files} files, ${st.bytes.toLocaleString()} bytes`)));
  if (bView === 'files') {
    const paths = Object.keys(m.files).sort(); filePath = filePath && m.files[filePath] != null ? filePath : paths[0];
    root.append($('div', {class: 'files'},
      $('div', {class: 'list'}, paths.map(p => $('div', {class: p === filePath ? 'on' : '', onclick: () => { filePath = p; renderB(); }}, p, ' ', $('span', {class: 'muted small'}, `${m.files[p].length.toLocaleString()} B`)))),
      $('div', {class: 'pane'}, $('h3', {}, '/memory/' + filePath), $('pre', {style: 'max-height:none'}, m.files[filePath] ?? ''))));
    return;
  }
  const s = m.sessions.find(x => x.session === sessNo) || m.sessions[0];
  const list = $('div', {class: 'list'}, m.sessions.map(x => {
    const bad = x.actions.filter((a, i) => { const k = doneKind(m, x, i); return k && k !== 'DONE'; }).length;
    const date = (x.turns[0] || '').match(/^\[([^\]]*)\]/)?.[1] || '';
    return $('div', {class: x === s ? 'on' : '', onclick: () => { sessNo = x.session; renderB(); }}, `Session ${x.session}`, $('br'), $('span', {class: 'muted small'}, `${date} · ${x.actions.length} calls`), x.changed ? null : $('span', {class: 'flag'}, ' · unchanged'), bad ? $('span', {class: 'flag'}, ` · ${bad} no-call`) : null);
  }));
  const src = $('div', {class: 'pane'}, $('h3', {}, `Source: session ${s.session} (${s.turns.length} turns)`), s.turns.map(t => $('div', {class: 'turn'}, t)));
  const acts = $('div', {class: 'pane'}, $('h3', {}, `What the agent did${s.changed ? '' : ' (memory unchanged)'}`));
  s.actions.forEach((a, i) => {
    const kind = doneKind(m, s, i);
    const stp = $('div', {class: 'step'}, $('span', {class: 'muted small'}, `${i + 1}. `), $('span', {class: 'verb'}, kind || a.verb));
    if (kind && kind !== 'DONE') stp.firstChild.nextSibling.classList.add('flag');
    if (a.verb === 'WRITE') { const [head, ...rest] = a.arg.split('\n'); stp.append(' ', $('span', {class: 'arg'}, head), $('details', {}, $('summary', {}, `contents · ${rest.join('\n').length.toLocaleString()} chars`), $('pre', {}, rest.join('\n')))); }
    else if (a.arg) stp.append(a.verb === 'BASH' || (kind && kind !== 'DONE') ? $('pre', {}, a.arg) : $('span', {class: 'arg'}, ' ' + a.arg));
    acts.append(stp);
  });
  acts.append($('p', {class: 'muted small'}, 'Tool output during the build is not recorded; only the calls are.'));
  root.append($('div', {class: 'split'}, list, src, acts));
}
document.getElementById('gen').textContent = `${D.runs.length} runs · ${D.memories.length} memories`;
renderQ(); renderB();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT / "viewer.html")
    args = ap.parse_args()
    data = json.dumps(build_data(), ensure_ascii=False).replace("</", "<\\/")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(PAGE.replace("__DATA__", data))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
