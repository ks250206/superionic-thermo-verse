"""Read-only web viewer for people. Serves true values: keep agents away from it.

Every JSON document has a file-like path (``api/runs.json``), so a finished
record can be exported as static files and browsed without this server.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .composition import Composition, CompositionError
from .evaluation import best_trace
from .section import Plane, compute_section, suggest_members
from .store import Proposal, Run, Store
from .world import WORLD_VERSION, World

WEB_DIST = Path(__file__).parents[2] / "web" / "dist"
_POLL_SECONDS = 0.7


@lru_cache(maxsize=16)
def _world(kind: str, seed: int) -> World:
    return World.create(kind, seed)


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
    fields = "seq experiment created_at formula temperature reason status observed truth"
    return {
        **run_summary(run, proposals),
        "note": run.config.note,
        "noise_sd": run.config.noise_sd,
        "proposals": [
            {
                **{k: getattr(p, k) for k in fields.split()},
                "elements": Composition.parse(p.composition).elements if p.composition else [],
                "section": _members_text(p),
            }
            for p in proposals
        ],
    }


def _members_text(p: Proposal) -> list[str] | None:
    members = suggest_members(Composition.parse(p.composition)) if p.composition else None
    return [m.formula for m in members] if members else None


def section_document(
    run: Run, proposals: Sequence[Proposal], members: Sequence[str], temperature: float
) -> dict[str, Any]:
    if run.world_version != WORLD_VERSION:
        raise ValueError(f"run uses world version {run.world_version}, this code {WORLD_VERSION}")
    if not 100 <= temperature <= 3000:
        raise ValueError("temperature must be 100 to 3000 K")
    parsed = [Composition.parse(m) for m in members]
    plane = Plane(parsed)
    world = _world(run.config.world_kind, run.config.world_seed)
    section = compute_section(world, parsed, temperature)
    compounds = {}
    for phase in {p.id: p for r in section.regions for p in r.phases}.values():
        w = plane.locate(phase.composition)
        if w is not None:
            compounds[phase.id] = {"id": phase.id, "log_sigma": phase.log_sigma, "at": _round(w)}
    located = []
    for p in proposals:
        if p.experiment is not None and p.composition:
            w = plane.locate(Composition.parse(p.composition))
            if w is not None:
                located.append({"experiment": p.experiment, "at": _round(w)})
    return {
        "members": list(members),
        "temperature": temperature,
        "coverage": section.coverage,
        "regions": [
            {"phases": [p.id for p in r.phases], "polygon": [_round(w) for w in r.polygon]}
            for r in section.regions
        ],
        "compounds": sorted(compounds.values(), key=lambda c: c["id"]),
        "experiments": located,
    }


def _round(w) -> list[float]:
    return [round(float(v), 6) for v in w]


def create_app(store: Store, hosts: Sequence[str] = ("127.0.0.1", "localhost")) -> FastAPI:
    app = FastAPI(title="superionic-thermo-verse viewer", openapi_url=None)
    # Refuse other host names, so that a web page cannot reach this server by DNS tricks.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))

    def load(run_id: str) -> tuple[Run, list[Proposal]]:
        try:
            return store.run(run_id), store.proposals(run_id)
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    @app.get("/api/meta.json")
    def meta() -> dict[str, Any]:
        return {"live": True, "world_version": WORLD_VERSION}

    @app.get("/api/runs.json")
    def runs() -> list[dict[str, Any]]:
        return [run_summary(r, store.proposals(r.id)) for r in store.runs()]

    @app.get("/api/runs/{run_id}.json")
    def run(run_id: str) -> dict[str, Any]:
        return run_document(*load(run_id))

    @app.get("/api/runs/{run_id}/section.json")
    def section(run_id: str, a: str, b: str, c: str, t: float) -> dict[str, Any]:
        r, proposals = load(run_id)
        try:
            return section_document(r, proposals, (a, b, c), t)
        except (CompositionError, ValueError) as e:
            raise HTTPException(422, str(e)) from None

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


def export_runs(store: Store, run_ids: Sequence[str], out: Path) -> None:
    """Write the documents of finished runs as static files under ``out``."""

    def write(path: str, document: Any) -> None:
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
        target.write_text(text + "\n", encoding="utf-8")

    summaries = []
    for run_id in run_ids:
        run, proposals = store.run(run_id), store.proposals(run_id)
        summaries.append(run_summary(run, proposals))
        document = run_document(run, proposals)
        write(f"runs/{run_id}.json", document)
        for p in document["proposals"]:
            if p["section"] and p["experiment"] is not None:
                section = section_document(run, proposals, p["section"], p["temperature"])
                write(f"runs/{run_id}/sections/{p['experiment']}.json", section)
    write("runs.json", summaries)
    write("meta.json", {"live": False, "world_version": WORLD_VERSION})
