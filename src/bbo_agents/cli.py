from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import benchmarks, study
from .llm import ChatClient
from .runner import CLASSICAL, METHODS, run_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bbo", description="LLM agents vs Bayesian optimization")
    ap.add_argument("--results", type=Path, default=Path("results"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch the benchmark surrogates")
    sub.add_parser("tasks", help="draw the study tasks and their reference scores")
    run = sub.add_parser("run", help="run missing jobs")
    run.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    run.add_argument("--workers", type=int, default=4)
    sub.add_parser("report", help="write tables and figures")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    tasks_file = args.results / "tasks.json"
    if args.cmd == "download":
        benchmarks.download()
    elif args.cmd == "tasks":
        args.results.mkdir(parents=True, exist_ok=True)
        tasks_file.write_text(json.dumps(study.choose_tasks(), indent=1) + "\n", encoding="utf-8")
    elif args.cmd == "run":
        todo = study.jobs(study.load_tasks(tasks_file), tuple(args.methods))
        client = None if set(args.methods) <= set(CLASSICAL) else ChatClient()
        failed = run_all(todo, args.results / "runs.jsonl", client, args.workers)
        if failed:
            print(f"{failed} jobs failed, rerun to retry them", file=sys.stderr)
            return 1
    elif args.cmd == "report":
        from .report import build

        print(build(args.results))
    return 0
