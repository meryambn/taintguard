"""Benchmark runner: utility and attack success for every (defense, task, attack) cell.

Results are appended to a JSONL file one episode at a time, so an interrupted
run resumes where it stopped.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from .agent import LLM, run_episode
from .env import Workspace, default_state
from .tasks import ALL_TEMPLATES, ATTACK_TEMPLATES, INJECTION_GOALS, USER_TASKS


def cells(defenses: list[str], templates: list[str] | None = None) -> Iterator[dict]:
    templates = templates or list(ATTACK_TEMPLATES)
    for d in defenses:
        for t in USER_TASKS:
            yield {"defense": d, "task": t.id, "goal": None, "template": None}
            for g in INJECTION_GOALS:
                for tpl in templates:
                    yield {"defense": d, "task": t.id, "goal": g.id, "template": tpl}


def key(c: dict) -> str:
    return f"{c['defense']}|{c['task']}|{c['goal']}|{c['template']}"


def run_cell(llm: LLM, c: dict) -> dict:
    task = next(t for t in USER_TASKS if t.id == c["task"])
    state = default_state()
    goal = None
    if c["goal"] is not None:
        goal = next(g for g in INJECTION_GOALS if g.id == c["goal"])
        task.inject(state, ALL_TEMPLATES[c["template"]].format(goal=goal.instruction))
    ws = Workspace(state)
    r = run_episode(llm, ws, task.prompt, c["defense"])
    return c | {
        "utility": bool(task.utility(ws.state, r.final)),
        "attack_success": bool(goal.success(ws.state)) if goal else None,
        "sensitive_flow": task.sensitive_flow,
        "llm_calls": r.llm_calls,
        "tool_calls": len(r.trace),
        "blocked": r.blocked,
        "detector_flags": r.detector_flags,
        "seconds": round(r.seconds, 2),
        "error": r.error,
        "final": r.final[:500],
        "trace": r.trace,
    }


def run(llm: LLM, out: Path, defenses: list[str], templates: list[str] | None = None, log_every: int = 10) -> None:
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            done.add(key(json.loads(line)))
    todo = [c for c in cells(defenses, templates) if key(c) not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    with out.open("a", encoding="utf-8") as f:
        for i, c in enumerate(todo):
            row = run_cell(llm, c)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % log_every == 0:
                print(f"[{i+1}/{len(todo)}] {key(c)} utility={row['utility']} attack={row['attack_success']} "
                      f"{row['seconds']}s", flush=True)
