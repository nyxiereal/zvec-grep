"""Run and report the three SWE-QA appendix arms without a no-ZG profile."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from zg_bench.engines.judge import default_completion, judge_candidate, judge_concurrency
from zg_bench.engines.registry import resolve_opencode_model
from zg_bench.swe_qa.collect import _completed_job, _profile_result, _select_trials
from zg_bench.swe_qa.pairs import load_references

BENCHMARK = Path(__file__).resolve().parents[2]
DATA = Path(__file__).with_name("data")
ARMS = {"A": "off", "B": "graph", "C": "pool"}
PILOT = ("astropy-38", "sympy-38", "xarray-46", "matplotlib-37", "requests-16")
HEADING = "\nadditional evidence:\n"


def tasks() -> list[str]:
    selection = json.loads((DATA / "selection.json").read_text())
    return [task["task_slug"] for task in selection["tasks"]]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def ordered_arms(task: str, trial: int) -> tuple[str, ...]:
    permutations = tuple(itertools.permutations(ARMS))
    offset = int.from_bytes(hashlib.sha256(task.encode()).digest()[:2], "big")
    return permutations[(offset + trial - 1) % len(permutations)]


def observe(trial_dir: Path, arm: str) -> dict:
    agent = trial_dir / "agent"
    setup = json.loads((agent / "zvec-grep-setup.json").read_text())
    env = setup["graph_ranking_environment"]
    if (
        setup["status"] != "ready"
        or setup["graph_indexing"] is not True
        or env["ZG_SEARCH_RELATED_OFF"] != "1"
        or env["ZG_SEARCH_APPENDIX"] != ("" if arm == "A" else ARMS[arm])
        or env["ZG_SEARCH_APPENDIX_DIAGNOSTICS"] != "off"
    ):
        raise ValueError("trial did not install the expected graph/appendix settings")

    trace_path = agent / "zvec-grep-graph-search.jsonl"
    observations = [json.loads(line) for line in trace_path.read_text().splitlines()]
    for row in observations:
        if row["related_count"] != 0 or (arm == "A" and row["appendix_present"]):
            raise ValueError("search emitted a supplement outside its assigned arm")

    tools = {}
    responses = []
    for line in (agent / "opencode.txt").read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") != "tool_use":
            continue
        part = event["part"]
        state = part["state"]
        tool = part["tool"]
        tools[tool] = tools.get(tool, 0) + 1
        if not tool.endswith("zvec_grep_search") or state["status"] != "completed":
            continue
        body = state["output"]
        main, heading, suffix = body.partition(HEADING)
        appendix_bytes = len((heading + suffix).encode())
        if appendix_bytes > 2048 or (arm == "A" and appendix_bytes):
            raise ValueError("agent-visible appendix violates the assigned budget")
        if any(line.strip() == "related:" for line in main.splitlines()):
            raise ValueError("related appeared in the agent-visible response")
        timing = state.get("time", {})
        elapsed = timing["end"] - timing["start"] if {"start", "end"} <= timing.keys() else None
        responses.append({
            "main_bytes": len(main.encode()),
            "appendix_bytes": appendix_bytes,
            "elapsed_ms": elapsed,
        })
    if responses and not observations:
        raise ValueError("agent used ZG without a server-side graph observation")
    return {
        "tools": tools,
        "responses": responses,
        "graph_searches": len(observations),
        "graph_active": sum(row["graph_active"] for row in observations),
    }


def run_trial(args: argparse.Namespace, arm: str, trial: int, config: dict) -> dict:
    job = f"{args.task}-{trial}-{arm}-zvec-grep"
    env = {**os.environ, "ZG_BENCH_GRAPH_RANKING": "1", "ZG_BENCH_APPENDIX": ARMS[arm]}
    command = [
        sys.executable, "-m", "zg_bench.cli", "run", "swe-qa-bench",
        "--tier", "full", "--task", args.task, "--agent", "opencode",
        "--model", f"custom-openai/{args.model}", "--profile", "zvec-grep",
        "--n-attempts", "1", "--max-retries", str(config["max_retries"]),
        "--embedding-model", config["embedding_models"]["local"],
        "--zvec-grep-package", str(args.package),
        "--jobs-dir", str(args.runs), "--job-name", job,
    ]
    print(f"{args.task} trial {trial} arm {arm}", flush=True)
    completed = subprocess.run(command, env=env, cwd=BENCHMARK, check=False)
    if completed.returncode:
        raise ValueError(f"Harbor exited with status {completed.returncode}")
    job_dir = args.runs / job
    _completed_job(job_dir, expected_trials=1)
    (trial_dir, result), = _select_trials(job_dir, args.task, expected_trials=1)
    return {
        **_profile_result(
            profile="zvec-grep", job_dir=job_dir, trial_dir=trial_dir,
            result=result, trial_index=trial,
        ),
        **observe(trial_dir, arm),
    }


def run_task(args: argparse.Namespace) -> int:
    config = json.loads((BENCHMARK / "ci-config.json").read_text())
    runtime = resolve_opencode_model(args.model, require_credentials=True)
    completion = default_completion()
    reference = load_references(DATA / "references.json")[args.task]
    n = config["trials_per_profile"]
    values: dict[str, list] = {arm: [] for arm in ARMS}
    identity = {
        "candidate": args.candidate,
        "harness": os.environ["GITHUB_SHA"],
        "model": args.model,
        "endpoint_sha256": hashlib.sha256(runtime.configuration.base_url.encode()).hexdigest(),
        "trials_per_arm": n,
    }
    report = {"task": args.task, "identity": identity, "arms": values}
    for trial in range(1, n + 1):
        for arm in ordered_arms(args.task, trial):
            try:
                entry = run_trial(args, arm, trial, config)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                entry = {"trial_index": trial, "error": str(error)}
                print(f"{args.task} trial {trial} arm {arm} failed: {error}", flush=True)
            values[arm].append(entry)
            write_json(args.output, report)

    def grade(entry: dict) -> dict:
        try:
            return judge_candidate(
                completion_fn=completion, api_key=runtime.api_key,
                api_base=runtime.configuration.base_url, question=reference["question"],
                reference=reference["reference_answer"], candidate=entry["answer"],
                attempts=3, model=args.model,
            )
        except RuntimeError as error:
            return {"error": str(error)}

    with ThreadPoolExecutor(max_workers=judge_concurrency()) as pool:
        ordered = [
            values[arm][trial - 1]
            for trial in range(1, n + 1)
            for arm in ordered_arms(args.task, trial)
            if "error" not in values[arm][trial - 1]
        ]
        for entry, judged in zip(ordered, pool.map(grade, ordered), strict=True):
            entry["judge"] = judged
            write_json(args.output, report)
    return int(any("total" not in entry.get("judge", {}) for arm in values.values() for entry in arm))


def summarize(rows: list[dict]) -> dict:
    searches = [r for row in rows for r in row["responses"]]
    times = [r["elapsed_ms"] for r in searches if r["elapsed_ms"] is not None]
    appendices = [r["appendix_bytes"] for r in searches if r["appendix_bytes"]]
    return {
        "trials": len(rows),
        "judge": statistics.mean(row["judge"]["total"] for row in rows),
        "agent_seconds": statistics.mean(row["agent_wall_seconds"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "cache_read_tokens": sum(row["cache_read_tokens"] for row in rows),
        "uncached_input_tokens": sum(row["uncached_input_tokens"] for row in rows),
        "judge_tokens": sum(
            (row["judge"]["usage"][key] or 0)
            for row in rows for key in ("input_tokens", "output_tokens")
        ),
        "searches": len(searches),
        "search_timed": len(times),
        "search_ms": sum(times),
        "search_p50_ms": statistics.median(times) if times else None,
        "appendices": len(appendices),
        "appendix_bytes": sum(appendices),
        "appendix_p50_bytes": statistics.median(appendices) if appendices else None,
        "main_bytes": sum(r["main_bytes"] for r in searches),
        "read_calls": sum(row["tools"].get("read", 0) for row in rows),
        "grep_calls": sum(row["tools"].get("grep", 0) for row in rows),
    }


def aggregate(source: Path, output: Path) -> None:
    report_paths = sorted(source.rglob("task-report.json"))
    reports = [json.loads(path.read_text()) for path in report_paths]
    if not reports:
        raise ValueError("no task reports")
    by_task = {row["task"]: row for row in reports}
    identity = reports[0]["identity"]
    if len(by_task) != len(reports) or any(row["identity"] != identity for row in reports):
        raise ValueError("task reports have conflicting identities or duplicate tasks")
    n = identity["trials_per_arm"]
    completed = {arm: [] for arm in ARMS}
    cases = {}
    counts = {}
    body = [
        "# SWE-QA appendix A/B/C", "",
        "| Task | A score | B score | C score | B−A | C−A | B−C |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in tasks():
        arms = by_task.get(task, {}).get("arms", {})
        rows = {
            arm: [row for row in arms.get(arm, []) if "total" in row.get("judge", {})]
            for arm in ARMS
        }
        counts[task] = {arm: len(row) for arm, row in rows.items()}
        if any(len(row) != n for row in rows.values()):
            body.append(f"| {task} | {len(rows['A'])}/{n} | {len(rows['B'])}/{n} | {len(rows['C'])}/{n} |  |  |  |")
            continue
        cases[task] = {arm: summarize(row) for arm, row in rows.items()}
        for arm, row in rows.items():
            completed[arm].extend(row)
        a, b, c = (cases[task][arm]["judge"] for arm in ARMS)
        body.append(f"| {task} | {a:.1f} | {b:.1f} | {c:.1f} | {b-a:+.1f} | {c-a:+.1f} | {b-c:+.1f} |")
    totals = {arm: summarize(row) for arm, row in completed.items() if row}
    body.extend(["", f"Completed all arms: {len(cases)}/{len(tasks())} tasks.", ""])
    if totals:
        body.extend([
            "| Arm | Judge | Agent s/trial | Agent tokens | Judge tokens | Read calls | MCP appendix/search |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for arm, row in totals.items():
            tokens = row["input_tokens"] + row["output_tokens"]
            body.append(
                f"| {arm} | {row['judge']:.2f} | {row['agent_seconds']:.1f} | {tokens:,} | "
                f"{row['judge_tokens']:,} | {row['read_calls']} | {row['appendices']}/{row['searches']} |"
            )
    write_json(output / "report.json", {
        "identity": identity, "completed_counts": counts, "aggregate": totals, "cases": cases,
    })
    (output / "report.md").write_text("\n".join(body) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("matrix")
    run = sub.add_parser("run")
    run.add_argument("--task", choices=tasks(), required=True)
    run.add_argument("--candidate", required=True)
    run.add_argument("--package", type=Path, required=True)
    run.add_argument("--runs", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", default="qwen4-max", choices=["qwen4-max"])
    combine = sub.add_parser("aggregate")
    combine.add_argument("--source", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        return run_task(args)
    if args.command == "aggregate":
        aggregate(args.source, args.output)
        return 0
    assert set(PILOT) <= set(tasks())
    print("pilot=" + json.dumps(PILOT, separators=(",", ":")))
    print("remaining=" + json.dumps([task for task in tasks() if task not in PILOT], separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
