"""Read-only web viewer for people. Serves true values: keep agents away from it.

Every JSON document has a file-like path (``api/runs.json``), so a finished
record can be exported as static files and browsed without this server.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .composition import Composition, CompositionError
from .equilibrium import ROUTES
from .evaluation import best_trace
from .section import Plane, suggest_members, suggest_path, temperature_section, ternary_section
from .store import Proposal, Run, Store
from .world import WORLD_VERSION, World

WEB_DIST = Path(__file__).parents[2] / "web" / "dist"
_POLL_SECONDS = 0.7
# Layers of the composition-temperature prism, K. Known to the web page through meta.json.
PRISM_TEMPERATURES = tuple(range(300, 1201, 100))
_T_RANGE = (300.0, 1200.0)
_FINE, _COARSE = 24, 12


@lru_cache(maxsize=16)
def _world(kind: str, seed: int) -> World:
    return World.create(kind, seed)


@lru_cache(maxsize=256)
def _compute(
    kind: str, seed: int, members: tuple[str, ...], temperature: float, method: str, coarse: bool
) -> dict[str, Any]:
    """Geometry of a section, the slow part. Two members: against temperature."""
    world, parsed = _world(kind, seed), [Composition.parse(m) for m in members]
    size = _COARSE if coarse else _FINE
    if len(members) == 2:
        section = temperature_section(world, parsed, *_T_RANGE, method, size, size)
    else:
        section = ternary_section(world, parsed, temperature, method, size)
    return {
        "members": list(members),
        "temperatures": list(section.temperatures),
        "method": method,
        "regions": [
            {"phases": list(r.phases), "outline": [[_round(p) for p in o] for o in r.outline]}
            for r in section.regions
        ],
        "compounds": [
            {"series": p.series, "at": _round(p.at), "log_sigma": round(p.log_sigma, 3)}
            for p in section.points
        ],
    }


class Sections:
    """Computes sections, in worker processes if any, and remembers them."""

    def __init__(self, workers: int = 0):
        self._workers = workers
        self._pool: ProcessPoolExecutor | None = None
        self._results: dict[tuple, Future] = {}

    def geometry(self, *key) -> dict[str, Any]:
        if not self._workers:
            return _compute(*key)
        return self.submit(*key).result()

    def submit(self, *key) -> Future:
        if self._pool is None:
            # Not forked: the parent runs a server with threads.
            context = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(self._workers, mp_context=context)
        if key not in self._results:
            if len(self._results) >= 5000:
                self._results.pop(next(iter(self._results)))
            self._results[key] = self._pool.submit(_compute, *key)
        return self._results[key]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)


def _workers() -> int:
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def run_summary(run: Run, proposals: Sequence[Proposal]) -> dict[str, Any]:
    seen = [p.observed["log_sigma"] for p in proposals if p.observed.get("log_sigma") is not None]
    trace = best_trace(proposals)
    return {
        "id": run.id,
        "created_at": run.created_at,
        "agent": run.config.agent,
        "budget": run.config.budget,
        "used": len(trace),
        "rejected": sum(p.experiment is None for p in proposals),
        "best_seen": max(seen, default=None),
        # The seed is left out on purpose: it would reveal every answer.
        "truth": {"world": run.config.world_kind, "best": trace[-1] if trace else None},
    }


def run_document(run: Run, proposals: Sequence[Proposal]) -> dict[str, Any]:
    fields = "seq experiment created_at formula temperature method reason status observed truth"
    return {
        **run_summary(run, proposals),
        "note": run.config.note,
        "noise_sd": run.config.noise_sd,
        "proposals": [
            {
                **{k: getattr(p, k) for k in fields.split()},
                "elements": Composition.parse(p.composition).elements if p.composition else [],
                "section": _members_text(p),
                "path": _path_text(p),
            }
            for p in proposals
        ],
    }


def _members_text(p: Proposal) -> list[str] | None:
    members = suggest_members(Composition.parse(p.composition)) if p.composition else None
    return [m.formula for m in members] if members else None


def _path_text(p: Proposal) -> list[str] | None:
    path = suggest_path(Composition.parse(p.composition)) if p.composition else None
    return [m.formula for m in path] if path else None


def _section_key(
    run: Run, members: Sequence[str], temperature: float, method: str, coarse: bool = False
) -> tuple:
    if run.world_version != WORLD_VERSION:
        raise ValueError(f"run uses world version {run.world_version}, this code {WORLD_VERSION}")
    if not 100 <= temperature <= 3000:
        raise ValueError("temperature must be 100 to 3000 K")
    if method not in ROUTES:
        raise ValueError(f"method must be one of: {', '.join(ROUTES)}")
    Plane([Composition.parse(m) for m in members])  # refuses bad members before any work
    c = run.config
    return (c.world_kind, c.world_seed, tuple(members), float(temperature), method, coarse)


def section_document(
    sections: Sections, proposals: Sequence[Proposal], key: tuple
) -> dict[str, Any]:
    """A section with the experiments whose composition lies in it.

    The geometry follows the section's own method; every experiment says its own.
    """
    plane = Plane([Composition.parse(m) for m in key[2]])
    located = []
    for p in proposals:
        if p.experiment is not None and p.composition:
            w = plane.locate(Composition.parse(p.composition))
            if w is not None:
                located.append(
                    {
                        "experiment": p.experiment,
                        "at": _round(w),
                        "temperature": p.temperature,
                        "method": p.method,
                    }
                )
    return {**sections.geometry(*key), "experiments": located}


def _round(w) -> list[float]:
    return [round(float(v), 6) for v in w]


def _meta(live: bool) -> dict[str, Any]:
    return {
        "live": live,
        "world_version": WORLD_VERSION,
        "prism_temperatures": list(PRISM_TEMPERATURES),
    }


def create_app(
    store: Store,
    hosts: Sequence[str] = ("127.0.0.1", "localhost"),
    workers: int | None = None,
) -> FastAPI:
    sections = Sections(_workers() if workers is None else workers)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        sections.close()

    app = FastAPI(title="superionic-thermo-verse viewer", openapi_url=None, lifespan=lifespan)
    # Refuse other host names, so that a web page cannot reach this server by DNS tricks.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))

    def load(run_id: str) -> tuple[Run, list[Proposal]]:
        try:
            return store.run(run_id), store.proposals(run_id)
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    @app.get("/api/meta.json")
    def meta() -> dict[str, Any]:
        return _meta(live=True)

    @app.get("/api/runs.json")
    def runs() -> list[dict[str, Any]]:
        return [run_summary(r, store.proposals(r.id)) for r in store.runs()]

    @app.get("/api/runs/{run_id}.json")
    def run(run_id: str) -> dict[str, Any]:
        return run_document(*load(run_id))

    @app.get("/api/runs/{run_id}/section.json")
    def section(
        run_id: str,
        a: str,
        b: str,
        c: str | None = None,
        t: float = 300,
        method: str = "solid_state",
        coarse: bool = False,
    ) -> dict[str, Any]:
        """Three members: a triangle at t. Two: composition against temperature."""
        r, proposals = load(run_id)
        try:
            key = _section_key(r, (a, b, c) if c else (a, b), t, method, coarse)
        except (CompositionError, ValueError) as e:
            raise HTTPException(422, str(e)) from None
        return section_document(sections, proposals, key)

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request) -> StreamingResponse:
        load(run_id)

        async def stream() -> AsyncIterator[str]:
            last = -1
            while not await request.is_disconnected():
                # The agent server is another process, so the shared record is polled.
                count = await asyncio.to_thread(store.count, run_id)
                yield f"data: {count}\n\n" if count != last else ": waiting\n\n"
                last = count
                await asyncio.sleep(_POLL_SECONDS)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True))
    return app


def export_runs(
    store: Store, run_ids: Sequence[str], out: Path, workers: int | None = None
) -> None:
    """Write the documents of finished runs as static files under ``out``."""

    workers = _workers() if workers is None else workers

    def write(path: str, document: Any) -> None:
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
        target.write_text(text + "\n", encoding="utf-8")

    summaries = []
    todo: list[tuple[str, list[Proposal], tuple]] = []
    for run_id in run_ids:
        run, proposals = store.run(run_id), store.proposals(run_id)
        summaries.append(run_summary(run, proposals))
        document = run_document(run, proposals)
        write(f"runs/{run_id}.json", document)
        for p in document["proposals"]:
            if not p["section"] or p["experiment"] is None:
                continue
            # File names mirror sectionPath() in web/src/lib/api.ts.
            base, method = f"runs/{run_id}/sections/{p['experiment']}", p["method"]
            key = _section_key(run, p["section"], p["temperature"], method)
            todo.append((base, proposals, key))
            todo.append((f"{base}-path", proposals, _section_key(run, p["path"], 300, method)))
            for layer in PRISM_TEMPERATURES:
                key = _section_key(run, p["section"], layer, method, coarse=True)
                todo.append((f"{base}-{layer}", proposals, key))
    sections = Sections(workers)
    if workers:
        for *_, key in todo:
            sections.submit(*key)
    for path, proposals, key in todo:
        write(f"{path}.json", section_document(sections, proposals, key))
    sections.close()
    write("runs.json", summaries)
    write("meta.json", _meta(live=False))
