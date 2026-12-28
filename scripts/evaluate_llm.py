"""Compare an LLM with the baselines on the same hidden worlds.

Drives the Claude Code CLI (`claude`), giving it the laboratory's MCP tools and nothing
else. The directory given by --out holds the seeds and the true values: keep it private.
Running the same command again continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

from superionic_thermo_verse.baselines import METHODS, run_method
from superionic_thermo_verse.evaluation import best_trace
from superionic_thermo_verse.lab import Lab
from superionic_thermo_verse.store import RunConfig, Store

PROMPT = (
    "Use the lab tools to find the best room-temperature Li-ion conductor. Start with "
    "describe_lab, learn from each result, and use the whole budget. Then report your best result."
)
KINDS = ("anchored", "counterfactual")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def append(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def choose_worlds(out: Path, per_kind: int) -> list[tuple[str, int]]:
    """Secret random seeds, kept so that a later call uses the same worlds."""
    path = out / "worlds.json"
    if not path.exists():
        path.touch(mode=0o600)
        path.write_text(
            json.dumps([(k, secrets.randbelow(2**62)) for _ in range(per_kind) for k in KINDS])
        )
    return [(kind, seed) for kind, seed in json.loads(path.read_text())]


def baseline(job: tuple[int, str, int, str, int, int]) -> dict:
    world, kind, seed, method, search, budget = job
    store = Store()
    config = RunConfig(kind, seed, budget, agent=method)
    run = store.create_run(config)
    run_method(Lab(store, run.id), method, search, config.t_min, config.t_max)
    trace = [float(v) for v in best_trace(store.proposals(run.id))]
    return {"world": world, "method": method, "search": search, "trace": trace}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, server: subprocess.Popen) -> None:
    for _ in range(240):
        if server.poll() is not None:
            raise RuntimeError("the laboratory server stopped")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.25)
    raise RuntimeError("the laboratory server did not start")


def llm_run(out: Path, world: int, kind: str, seed: int, repeat: int, args) -> None:
    db = out / "llm.sqlite"
    store = Store(db)
    run = store.create_run(RunConfig(kind, seed, args.budget, agent=args.model, note=PROMPT))
    port = free_port()  # a new port each time: an old server may still be closing
    server = subprocess.Popen(
        ["thermo-verse", "serve", run.id, "--db", str(db), "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    lab = {"type": "http", "url": f"http://127.0.0.1:{port}/mcp"}
    command = ["claude", "-p", PROMPT, "--model", args.model, "--tools", ""]
    command += ["--strict-mcp-config", "--mcp-config", json.dumps({"mcpServers": {"lab": lab}})]
    command += ["--allowedTools", "mcp__lab__*", "--no-session-persistence"]
    command += ["--output-format", "json"]
    try:
        wait_for(port, server)
        with tempfile.TemporaryDirectory() as empty:  # no project files within reach
            done = subprocess.run(
                command,
                cwd=empty,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
        try:
            answer = json.loads(done.stdout)
        except ValueError:
            answer = {"result": (done.stdout + done.stderr)[-500:]}
    except subprocess.TimeoutExpired:
        answer = {"result": "timed out"}
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait()
    proposals = store.proposals(run.id)
    trace = [float(v) for v in best_trace(proposals)]
    record = {
        "world": world,
        "repeat": repeat,
        "run": run.id,
        "trace": trace,
        "rejected": sum(p.experiment is None for p in proposals),
        "cost": answer.get("total_cost_usd"),
        "result": answer.get("result"),
    }
    append(out / "llm.jsonl", record)
    print(f"world {world} ({kind}) repeat {repeat}: {len(trace)} experiments, run {run.id}")


def report(out: Path, worlds: list[tuple[str, int]], budget: int) -> None:
    traces: dict[tuple[int, str], list[list[float]]] = defaultdict(list)
    runs = load(out / "llm.jsonl")
    for r in load(out / "baselines.jsonl"):
        traces[r["world"], r["method"]].append(r["trace"])
    for r in runs:
        if r["trace"]:  # stopping early keeps the best so far
            padding = [r["trace"][-1]] * (budget - len(r["trace"]))
            traces[r["world"], "llm"].append(r["trace"] + padding)
    steps = sorted({n for n in (5, 10, 20, 50, 100) if n < budget} | {budget})
    for kind in KINDS:
        shown = [w for w, (k, _) in enumerate(worlds) if k == kind and traces[w, "llm"]]
        if not shown:
            continue
        print(f"\n{kind}, {len(shown)} worlds: mean over worlds of the median true best log sigma")
        print(f"{'':10}" + "".join(f"{n:>8}" for n in steps) + "   LLM better in")
        for method in ("llm", *METHODS):
            row = [mean(median(t[n - 1] for t in traces[w, method]) for w in shown) for n in steps]
            line = f"{method:10}" + "".join(f"{v:8.2f}" for v in row)
            if method != "llm":
                wins = sum(
                    median(t[-1] for t in traces[w, "llm"])
                    > median(t[-1] for t in traces[w, method])
                    for w in shown
                )
                line += f"   {wins} of {len(shown)} worlds"
            print(line)
    void = sum(not r["trace"] for r in runs)
    print(f"\nLLM runs: {len(runs) - void}, without any experiment (not counted): {void}")
    print(f"cost: ${sum(r['cost'] or 0 for r in runs):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="model name passed to the claude command")
    parser.add_argument("--out", type=Path, default=Path("evaluation-data"))
    parser.add_argument("--worlds", type=int, default=5, help="worlds of each kind")
    parser.add_argument("--repeats", type=int, default=2, help="LLM runs per world")
    parser.add_argument("--searches", type=int, default=10, help="runs per world and baseline")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=1500, help="seconds per LLM run")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    settings = {"model": args.model, "budget": args.budget, "worlds": args.worlds}
    kept = args.out / "settings.json"
    if kept.exists() and json.loads(kept.read_text()) != settings:
        parser.error(f"{args.out} holds an evaluation with other settings: {kept.read_text()}")
    kept.write_text(json.dumps(settings))
    worlds = choose_worlds(args.out, args.worlds)

    path = args.out / "baselines.jsonl"
    done = {(r["world"], r["method"], r["search"]) for r in load(path)}
    jobs = [
        (w, kind, seed, method, search, args.budget)
        for w, (kind, seed) in enumerate(worlds)
        for method in METHODS
        for search in range(args.searches)
        if (w, method, search) not in done
    ]
    with ProcessPoolExecutor(args.parallel) as pool:
        for record in pool.map(baseline, jobs):
            append(path, record)

    # Only runs that never reached the laboratory are repeated, never poor ones.
    done = {(r["world"], r["repeat"]) for r in load(args.out / "llm.jsonl") if r["trace"]}
    with ThreadPoolExecutor(args.parallel) as pool:
        waiting = [
            pool.submit(llm_run, args.out, w, kind, seed, repeat, args)
            for repeat in range(args.repeats)
            for w, (kind, seed) in enumerate(worlds)
            if (w, repeat) not in done
        ]
        for job in waiting:
            job.result()
    report(args.out, worlds, args.budget)


if __name__ == "__main__":
    main()
