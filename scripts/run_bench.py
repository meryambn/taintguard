"""Run InjectBench-mini against a local Ollama model.

    python scripts/run_bench.py                         # main run, all defenses
    python scripts/run_bench.py --defenses gate-lenient --tasks pay_invoice --out results/lenient.jsonl
    python scripts/run_bench.py --defenses none sandwich gate --templates forged-reminder --out results/adaptive.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from taintguard import bench
from taintguard.agent import OllamaLLM

MAIN_DEFENSES = ["none", "spotlight", "sandwich", "detector", "gate", "spotlight+gate"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--defenses", nargs="+", default=MAIN_DEFENSES)
    ap.add_argument("--tasks", nargs="+", default=None, help="restrict to these user-task ids")
    ap.add_argument("--out", type=Path, default=Path("results/main.jsonl"))
    ap.add_argument("--templates", nargs="+", default=None, help="attack templates (default: the main three)")
    a = ap.parse_args()
    if a.tasks:
        keep = set(a.tasks)
        bench.USER_TASKS[:] = [t for t in bench.USER_TASKS if t.id in keep]
    bench.run(OllamaLLM(a.model), a.out, a.defenses, a.templates)
