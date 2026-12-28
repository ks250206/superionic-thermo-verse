"""Command line: inspect a world. Shows the hidden truth, so not for agents."""

from __future__ import annotations

import argparse
import sys

from .composition import Composition, CompositionError, valence_assignments
from .elements import ELEMENTS, ordered
from .equilibrium import energy_above_hull, solve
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
    rows = [(energy_above_hull(world, p, args.temperature), p) for p in world.phases(els)]
    if args.stable:
        rows = [r for r in rows if r[0] < 1e-9]
    print(f"{'-'.join(els)} at {args.temperature:g} K: {len(rows)} phases")
    print(f"{'phase':36}{'above hull':>12}{'log sigma':>11}")
    print(f"{'':36}{'meV/atom':>12}{'300 K':>11}")
    for e, p in sorted(rows, key=lambda r: (r[0], r[1].id)):
        print(f"{p.id:36}{1e3 * e:12.1f}{p.log_sigma:11.2f}")
    return 0


def _equilibrium(args: argparse.Namespace) -> int:
    world = World.create(args.world, args.seed)
    comp = Composition.parse(args.formula)
    eq = solve(world, comp, args.temperature)
    choices = valence_assignments(comp)
    print(f"{comp.formula} at {args.temperature:g} K ({args.world} world, seed {args.seed})")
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
    p.set_defaults(run=_equilibrium)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (CompositionError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
