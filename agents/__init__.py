"""WorkBuddy multi-agent registry and router."""

from agents.registry import AgentRegistry, AgentSpec, load_agents
from agents.router import RouteResult, format_agents_help, route_message

__all__ = [
    "AgentRegistry",
    "AgentSpec",
    "RouteResult",
    "format_agents_help",
    "load_agents",
    "route_message",
]
