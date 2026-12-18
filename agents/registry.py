"""Agent specification and YAML registry loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


@dataclass(frozen=True)
class AgentSpec:
    id: str
    name: str
    card_title: str
    card_template: str
    description: str
    commands: tuple[str, ...]
    keywords: tuple[str, ...]
    system_prompt: str
    sandbox: str = "read-only"
    workdir: str | None = None
    model_preset: str | None = None
    is_default: bool = False
    access: str = "member"
    isolated_workdir: bool = False
    confirm_keywords: tuple[str, ...] = ()
    runner: str = "api"
    toolset: str = "none"


class AgentRegistry:
    def __init__(self, agents: Iterable[AgentSpec]) -> None:
        self._agents: dict[str, AgentSpec] = {}
        self._command_map: dict[str, AgentSpec] = {}
        self._default: AgentSpec | None = None

        for agent in agents:
            if agent.id in self._agents:
                raise ValueError(f"Duplicate agent id: {agent.id}")
            self._agents[agent.id] = agent
            for cmd in agent.commands:
                normalized = cmd.strip().lower()
                if not normalized.startswith("/"):
                    normalized = f"/{normalized}"
                self._command_map[normalized] = agent
            if agent.is_default:
                self._default = agent

        if not self._agents:
            raise ValueError("AgentRegistry requires at least one agent.")
        if self._default is None:
            self._default = next(iter(self._agents.values()))

    @property
    def default_agent(self) -> AgentSpec:
        assert self._default is not None
        return self._default

    def all(self) -> list[AgentSpec]:
        return list(self._agents.values())

    def get(self, agent_id: str) -> AgentSpec | None:
        return self._agents.get(agent_id)

    def match_command(self, command: str) -> AgentSpec | None:
        return self._command_map.get(command.strip().lower())


def load_agents(agents_dir: str | Path) -> AgentRegistry:
    directory = Path(agents_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Agents directory not found: {directory}")

    specs: list[AgentSpec] = []
    for path in sorted(directory.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid agent config in {path}: expected mapping")
        agent_id = str(raw.get("id") or path.stem).strip()
        commands = tuple(
            (c if str(c).startswith("/") else f"/{c}").lower()
            for c in (raw.get("commands") or [])
        )
        keywords = tuple(str(k).strip().lower() for k in (raw.get("keywords") or []) if str(k).strip())
        confirm_keywords = tuple(
            str(k).strip().lower() for k in (raw.get("confirm_keywords") or []) if str(k).strip()
        )
        access = str(raw.get("access") or "member").strip().lower()
        if access not in ("member", "admin", "owner"):
            raise ValueError(f"Invalid access level {access!r} in {path}: expected member/admin/owner")
        runner = str(raw.get("runner") or "api").strip().lower()
        if runner not in ("api", "codex"):
            raise ValueError(f"Invalid runner {runner!r} in {path}: expected api/codex")
        toolset = str(raw.get("toolset") or "none").strip().lower()
        specs.append(
            AgentSpec(
                id=agent_id,
                name=str(raw.get("name") or agent_id),
                card_title=str(raw.get("card_title") or f"WorkBuddy · {raw.get('name') or agent_id}"),
                card_template=str(raw.get("card_template") or "blue"),
                description=str(raw.get("description") or "").strip(),
                commands=commands,
                keywords=keywords,
                system_prompt=str(raw.get("system_prompt") or "").strip(),
                sandbox=str(raw.get("sandbox") or "read-only"),
                workdir=raw.get("workdir") or None,
                model_preset=raw.get("model_preset") or None,
                is_default=bool(raw.get("is_default", False)),
                access=access,
                isolated_workdir=bool(raw.get("isolated_workdir", False)),
                confirm_keywords=confirm_keywords,
                runner=runner,
                toolset=toolset,
            )
        )
    return AgentRegistry(specs)
