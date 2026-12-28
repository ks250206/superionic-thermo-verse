"""MCP server giving an LLM one run of the laboratory, and nothing else."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from .lab import Lab, ProposalRejected
from .store import BudgetExhausted

INSTRUCTIONS = (
    "A simulated laboratory for sulfide solid electrolytes. Call describe_lab first. Then "
    "propose compositions with synthesize, learn from each result, and keep improving the "
    "room-temperature conductivity until no experiments remain."
)


def create_server(lab: Lab) -> MCPServer:
    server = MCPServer("sulfide-lab", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    def describe_lab() -> dict[str, Any]:
        """Objective, rules, available elements and valences, and the remaining budget."""
        return lab.describe()

    @server.tool()
    def synthesize(
        composition: Annotated[
            str, Field(description="Flat formula, decimals allowed, e.g. Li2S or Li1.5Zn0.25S")
        ],
        temperature: Annotated[float, Field(description="Synthesis temperature in K")],
        method: Annotated[
            Literal["solid_state", "milling"],
            Field(description="Equilibrate and quench, or mill to a glass and then heat"),
        ],
        reason: Annotated[str, Field(description="One or two sentences: why this experiment")],
    ) -> dict[str, Any]:
        """Make one sample and measure it. Costs one experiment unless rejected."""
        try:
            return lab.synthesize(composition, temperature, reason, method)
        except ProposalRejected as e:
            raise ToolError(f"Rejected, no budget used: {e}") from e
        except BudgetExhausted as e:
            raise ToolError("No experiments remain. Report your best result.") from e

    @server.tool()
    def list_experiments() -> dict[str, Any]:
        """All your experiments so far, with their results and your reasons."""
        return {"experiments": lab.experiments(), "remaining": lab.remaining}

    return server
