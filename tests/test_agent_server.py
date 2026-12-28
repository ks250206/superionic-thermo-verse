import json

import anyio
from mcp import Client

from superionic_thermo_verse.agent_server import create_server
from superionic_thermo_verse.lab import Lab
from superionic_thermo_verse.store import RunConfig, Store


def session(budget, steps):
    """Run ``steps(call)`` against an in-memory MCP client."""
    store = Store()
    run = store.create_run(RunConfig("anchored", 0, budget, failure_rate=0.0))

    async def main():
        async with Client(create_server(Lab(store, run.id))) as client:

            async def call(name, **arguments):
                if name == "synthesize":
                    arguments = {"temperature": 800, "method": "milling", **arguments}
                r = await client.call_tool(name, arguments)
                text = r.content[0].text
                return text if r.is_error else json.loads(text)

            tools = {t.name for t in (await client.list_tools()).tools}
            assert tools == {"describe_lab", "synthesize", "list_experiments"}
            return await steps(call)

    return anyio.run(main)


def test_an_agent_can_spend_the_whole_budget():
    async def steps(call):
        info = await call("describe_lab")
        assert info["budget"] == 2
        a = await call(
            "synthesize",
            composition="Li6PS5Cl",
            temperature=800,
            method="solid_state",
            reason="start",
        )
        assert a["outcome"] == "ok" and a["remaining"] == 1
        bad = await call("synthesize", composition="Li3PS5", reason="typo")
        assert "Rejected, no budget used: charges do not balance" in bad
        b = await call(
            "synthesize",
            composition="Li10GeP2S12",
            temperature=800,
            method="milling",
            reason="more",
        )
        assert b["remaining"] == 0
        end = await call("synthesize", composition="Li3PS4", reason="again")
        assert "No experiments remain" in end
        log = await call("list_experiments")
        assert [e["reason"] for e in log["experiments"]] == ["start", "more"]

    session(2, steps)


def test_internal_errors_are_not_shown(monkeypatch):
    def broken(*_):
        raise RuntimeError("world seed 12345")

    monkeypatch.setattr("superionic_thermo_verse.lab.solve", broken)

    async def steps(call):
        r = await call("synthesize", composition="Li3PS4", reason="x")
        assert isinstance(r, str) and "12345" not in r

    session(1, steps)
