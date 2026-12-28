"""Inspect worlds, run the laboratory and compare methods. For people, not agents."""

from __future__ import annotations

import argparse
import secrets
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import uvicorn

from .agent_server import create_server
from .baselines import METHODS
from .composition import Composition, CompositionError, valence_assignments
from .elements import ELEMENTS, ordered
from .equilibrium import ROUTES, energy_above_hull, solve
from .evaluation import benchmark, best_trace
from .lab import Lab
from .solutions import row
from .store import RunConfig, Store
from .viewer import WEB_DIST, create_app, export_runs
from .world import T_ROOM, World


def _elements(_: argparse.Namespace) -> int:
    print(f"{'element':8}{'valences':12}{'EN':>5}")
    for e in ELEMENTS.values():
        valences = ", ".join(f"{v:+d}" for v in e.valences)
        print(f"{e.symbol:8}{valences:12}{e.electronegativity:5.2f}")
    return 0


def _phases(args: argparse.Namespace) -> int:
    world = World.create(args.world, args.seed)
    els = ordered(Composition({e: 1 for e in args.system.split("-")}).elements)
    phases = list(world.phases(els))
    # Solid solutions are listed by their end members that use exactly these elements.
    for s in world.solutions(els):
        ends = {
            p.id: p
            for p in (world.instance(s, row(s.vertices, k)) for k in range(len(s.vertices[0])))
        }
        phases += [p for p in ends.values() if s.kind != "liquid"]
    rows = [(energy_above_hull(world, p, args.temperature), p) for p in phases]
    if args.stable:
        rows = [r for r in rows if r[0] < 1e-6]
    print(f"{'-'.join(els)} at {args.temperature:g} K: {len(rows)} phases")
    print(f"{'phase':36}{'above hull':>12}{'log sigma':>11}")
    print(f"{'':36}{'meV/atom':>12}{'300 K':>11}")
    for e, p in sorted(rows, key=lambda r: (r[0], r[1].id)):
        print(f"{p.id:36}{1e3 * e:12.1f}{p.log_sigma:11.2f}")
    return 0


def _equilibrium(args: argparse.Namespace) -> int:
    world = World.create(args.world, args.seed)
    comp = Composition.parse(args.formula)
    eq = solve(world, comp, args.temperature, args.method)
    choices = valence_assignments(comp)
    world_name = f"{args.world} world, seed {args.seed}"
    print(f"{comp.formula} at {args.temperature:g} K, {args.method} ({world_name})")
    if choices:
        text = " or ".join(" ".join(f"{e}{v:+d}" for e, v in c.items()) for c in choices)
        print(f"valences: {text}")
    else:
        print("valences: no charge-balanced assignment")
    print(f"log sigma(300 K) after quench: {eq.log_sigma(world.params.mixing_penalty):.2f}")
    print(f"{'phase':36}{'atomic %':>10}{'log sigma':>11}")
    for a in eq.phases:
        print(f"{a.phase.id:36}{100 * a.atomic:10.1f}{a.phase.log_sigma:11.2f}")
    return 0


def _run_new(args: argparse.Namespace) -> int:
    # A random seed is never printed: whoever knows it can compute every answer.
    seed = secrets.randbelow(2**62) if args.seed is None else args.seed
    config = RunConfig(args.world, seed, args.budget, agent=args.agent, note=args.note)
    with closing(Store(args.db)) as store:
        print(store.create_run(config).id)
    return 0


def _run_list(args: argparse.Namespace) -> int:
    with closing(Store(args.db)) as store:
        print(f"{'run':10}{'created':22}{'world':16}{'agent':24}{'used':>10}{'best':>8}")
        for run in store.runs():
            trace = best_trace(store.proposals(run.id))
            c, used = run.config, f"{len(trace)}/{run.config.budget}"
            best = f"{trace[-1]:.2f}" if trace else "-"
            print(
                f"{run.id:10}{run.created_at[:19]:22}{c.world_kind:16}{c.agent[:23]:24}"
                f"{used:>10}{best:>8}"
            )
    return 0


def _run_show(args: argparse.Namespace) -> int:
    with closing(Store(args.db)) as store:
        store.run(args.run_id)
        proposals = store.proposals(args.run_id)
    print(
        f"{'#':>4} {'composition':30}{'method':11}{'T/K':>6}{'seen':>8}{'true':>8}  phases (true)"
    )
    for p in proposals:
        if p.experiment is None:
            print(f"{'-':>4} {p.formula[:29]:30}{'':33}  rejected: {p.observed['rejected']}")
        else:
            seen = p.observed.get("log_sigma")
            text = "failed" if p.status == "failed" else "<limit" if seen is None else f"{seen:.2f}"
            phases = " + ".join(f"{x['id']} {100 * x['atomic']:.0f}%" for x in p.truth["phases"])
            print(
                f"{p.experiment:4} {p.composition[:29]:30}{p.method:11}{p.temperature:6.0f}"
                f"{text:>8}{p.truth['log_sigma']:8.2f}  {phases}"
            )
        if args.reasons and p.reason:
            print(f"{'':5}{p.reason}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    with closing(Store(args.db)) as store:
        server = create_server(Lab(store, args.run_id))
        url = f"http://{args.host}:{args.port}/mcp"
        print(f"run {args.run_id}: MCP endpoint {url} (Ctrl+C to stop)", file=sys.stderr)
        server.run("streamable-http", host=args.host, port=args.port)
    return 0


def _view(args: argparse.Namespace) -> int:
    if not WEB_DIST.is_dir():
        raise ValueError(f"the web page is not built ({WEB_DIST} is missing): see README")
    with closing(Store(args.db)) as store:
        app = create_app(store, {"127.0.0.1", "localhost", args.host})
        print(f"viewer: http://{args.host}:{args.port}/ (Ctrl+C to stop)", file=sys.stderr)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _export(args: argparse.Namespace) -> int:
    with closing(Store(args.db)) as store:
        export_runs(store, args.run_ids, Path(args.out))
    print(f"{len(args.run_ids)} runs written to {args.out}")
    return 0


def _bench(args: argparse.Namespace) -> int:
    seeds = range(args.first_seed, args.first_seed + args.worlds)
    traces = benchmark(args.db, args.methods, args.world, seeds, args.budget)
    marks = sorted({n for n in (10, 20, 50, 100, 200, 500) if n < args.budget} | {args.budget})
    print(f"median true best log sigma over {args.worlds} {args.world} worlds")
    print(f"{'experiments':14}" + "".join(f"{n:8}" for n in marks))
    for name, t in traces.items():
        print(f"{name:14}" + "".join(f"{np.median(t[:, n - 1]):8.2f}" for n in marks))
    names = list(traces)
    for other in names[1:]:
        a, b = traces[names[0]][:, -1], traces[other][:, -1]
        print(f"{other} beats {names[0]} in {int((b > a).sum())}, loses in {int((b < a).sum())}")
    return 0


def _parser() -> argparse.ArgumentParser:
    world = argparse.ArgumentParser(add_help=False)
    world.add_argument("--world", choices=("anchored", "counterfactual"), default="anchored")
    world.add_argument("--seed", type=int, default=0)
    world.add_argument(
        "-t", "--temperature", type=float, default=T_ROOM, help="synthesis temperature, K"
    )
    parser = argparse.ArgumentParser(prog="thermo-verse", description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("elements", help="element table and allowed valences")
    p.set_defaults(run=_elements)
    p = sub.add_parser("phases", parents=[world], help="phases of a system, e.g. Li-P-S")
    p.add_argument("system")
    p.add_argument("--stable", action="store_true", help="only phases on the hull")
    p.set_defaults(run=_phases)
    p = sub.add_parser("equilibrium", parents=[world], help="equilibrium of e.g. Li6PS5Cl")
    p.add_argument("formula")
    p.add_argument(
        "--method", choices=ROUTES, default="solid_state", help="milling: a glass, then heat"
    )
    p.set_defaults(run=_equilibrium)

    db = argparse.ArgumentParser(add_help=False)
    db.add_argument("--db", default="runs.sqlite", help="record of all runs (holds true values)")
    kinds = ("anchored", "counterfactual")
    p = sub.add_parser("run", help="create and inspect laboratory runs")
    runs = p.add_subparsers(required=True)
    p = runs.add_parser("new", parents=[db], help="create a run and print its id")
    p.add_argument("--world", choices=kinds, required=True)
    p.add_argument("--seed", type=int, help="default: random and not shown")
    p.add_argument("--budget", type=int, default=50, help="number of experiments")
    p.add_argument("--agent", default="", help="model or method name, for the record")
    p.add_argument("--note", default="", help="e.g. the prompt, for the record")
    p.set_defaults(run=_run_new)
    p = runs.add_parser("list", parents=[db], help="all runs with their true best")
    p.set_defaults(run=_run_list)
    p = runs.add_parser("show", parents=[db], help="every proposal of a run, with true values")
    p.add_argument("run_id", metavar="RUN")
    p.add_argument("--reasons", action="store_true", help="also print the agent's reasons")
    p.set_defaults(run=_run_show)
    p = sub.add_parser("serve", parents=[db], help="give an LLM one run over MCP")
    p.add_argument("run_id", metavar="RUN")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(run=_serve)
    p = sub.add_parser("view", parents=[db], help="browse runs in a web page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=_view)
    p = sub.add_parser("export", parents=[db], help="write runs as static files for the web page")
    p.add_argument("run_ids", nargs="+", metavar="RUN")
    p.add_argument("--out", required=True, help="folder; its files are public once deployed")
    p.set_defaults(run=_export)
    p = sub.add_parser("bench", parents=[db], help="compare search methods on many worlds")
    p.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS))
    p.add_argument("--world", choices=kinds, default="counterfactual")
    p.add_argument("--worlds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=100)
    p.set_defaults(run=_bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (CompositionError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
