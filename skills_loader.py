"""Lightweight Markdown + YAML frontmatter skill loader for WorkBuddy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


@dataclass(frozen=True)
class SkillSpec:
    id: str
    name: str
    description: str
    triggers: tuple[str, ...]
    agents: tuple[str, ...]
    body: str
    path: Path


class SkillRegistry:
    def __init__(self, skills: Iterable[SkillSpec]) -> None:
        self._skills: dict[str, SkillSpec] = {}
        for skill in skills:
            self._skills[skill.id.lower()] = skill

    def all(self) -> list[SkillSpec]:
        return list(self._skills.values())

    def get(self, skill_id: str) -> SkillSpec | None:
        return self._skills.get(skill_id.strip().lower())

    def match(
        self,
        text: str,
        *,
        agent_id: str | None = None,
        explicit_skill_id: str | None = None,
        max_skills: int = 2,
    ) -> list[SkillSpec]:
        if explicit_skill_id:
            found = self.get(explicit_skill_id)
            return [found] if found is not None else []
        lowered = (text or "").lower()
        scored: list[tuple[int, SkillSpec]] = []
        for skill in self._skills.values():
            if agent_id and skill.agents and agent_id not in skill.agents:
                continue
            hits = sum(1 for kw in skill.triggers if kw in lowered)
            if hits > 0:
                scored.append((hits, skill))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [s for _, s in scored[:max_skills]]

    def format_list(self) -> str:
        if not self._skills:
            return "当前 `skills/` 目录下尚无技能文件。"
        lines = [
            "**WorkBuddy 可用技能（Skills）**",
            "",
            "在 `skills/*.md` 或 `skills/<id>/SKILL.md` 中维护，命中关键词自动加载，也可用 `/skill <ID> <需求>` 显式调用：",
            "",
        ]
        for skill in self._skills.values():
            agent_scope = ", ".join(skill.agents) if skill.agents else "全部助手"
            lines.append(
                f"- **`{skill.id}`**（{skill.name} · 适用：`{agent_scope}`）：{skill.description}"
            )
        return "\n".join(lines)


def _parse_skill_markdown(path: Path, *, default_id: str | None = None) -> SkillSpec | None:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    meta: dict = {}
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            parsed = yaml.safe_load(parts[1]) or {}
            if isinstance(parsed, dict):
                meta = parsed
            body = parts[2].strip()
    fallback_id = default_id or path.stem
    skill_id = str(meta.get("id") or fallback_id).strip().lower()
    name = str(meta.get("name") or skill_id).strip()
    description = str(meta.get("description") or "").strip()
    triggers = tuple(
        str(t).strip().lower() for t in (meta.get("triggers") or []) if str(t).strip()
    )
    agents = tuple(
        str(a).strip().lower() for a in (meta.get("agents") or []) if str(a).strip()
    )
    return SkillSpec(
        id=skill_id,
        name=name,
        description=description,
        triggers=triggers,
        agents=agents,
        body=body,
        path=path,
    )


def load_skills(skills_dir: str | Path) -> SkillRegistry:
    directory = Path(skills_dir)
    if not directory.is_dir():
        return SkillRegistry([])
    specs: list[SkillSpec] = []
    # Support both flat skills/*.md and directory-based skills/<id>/SKILL.md
    for entry in sorted(directory.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".md":
            if entry.name.lower() == "readme.md":
                continue
            spec = _parse_skill_markdown(entry)
            if spec is not None:
                specs.append(spec)
        elif entry.is_dir() and not entry.name.startswith("."):
            skill_file = entry / "SKILL.md"
            if skill_file.is_file():
                spec = _parse_skill_markdown(skill_file, default_id=entry.name)
                if spec is not None:
                    specs.append(spec)
    return SkillRegistry(specs)
