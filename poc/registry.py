"""The registry: every agent is data (instructions, model, tools, skills, sub-agents), kept in one JSON file.

The file is read on every lookup, so an agent registered while the server runs is visible to the very next call.
Nothing is compiled ahead of time and nothing has to restart.
"""

import json
import os
import pathlib
import threading
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional

REQUIRED = ("id", "name", "description", "instructions")


class RegistryError(ValueError):
    """An agent definition that cannot be registered."""


@dataclass(frozen=True)
class AgentSpec:
    id: str
    name: str
    owner: str
    description: str
    instructions: str
    tools: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    sub_agents: tuple[str, ...] = ()  # agent ids on this server, or full A2A URLs of agents hosted elsewhere
    model: Optional[str] = None  # None: the server's default model
    version: int = 1

    @classmethod
    def from_dict(cls, data: dict) -> "AgentSpec":
        missing = [k for k in REQUIRED if not str(data.get(k, "")).strip()]
        if missing:
            raise RegistryError(f"missing fields: {', '.join(missing)}")
        return cls(
            id=data["id"].strip(),
            name=data["name"].strip(),
            owner=data.get("owner", "").strip(),
            description=data["description"].strip(),
            instructions=data["instructions"].strip(),
            tools=tuple(data.get("tools", ())),
            skills=tuple(data.get("skills", ())),
            sub_agents=tuple(data.get("sub_agents", ())),
            model=data.get("model"),
            version=int(data.get("version", 1)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Registry:
    path: pathlib.Path
    known_tools: frozenset[str]
    known_skills: frozenset[str]
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def seed(self, seed_dir: pathlib.Path) -> None:
        """Start a fresh registry from the definitions in seed_dir. An existing registry is kept as it is."""
        if self.path.exists():
            return
        for file in sorted(seed_dir.glob("*.json")):
            self.register(json.loads(file.read_text(encoding="utf-8")))

    def all(self) -> list[AgentSpec]:
        return [AgentSpec.from_dict(d) for d in self._read().values()]

    def get(self, agent_id: str) -> Optional[AgentSpec]:
        data = self._read().get(agent_id)
        return AgentSpec.from_dict(data) if data else None

    def register(self, data: dict) -> AgentSpec:
        """Add an agent, or publish a new version of an existing one."""
        spec = AgentSpec.from_dict(data)
        self._check(spec.tools, self.known_tools, "tools")
        self._check(spec.skills, self.known_skills, "skills")
        with self._lock:
            agents = self._read()
            previous = agents.get(spec.id)
            version = int(previous["version"]) + 1 if previous else 1
            stored = AgentSpec.from_dict({**spec.to_dict(), "version": version})
            agents[spec.id] = stored.to_dict()
            self._write(agents)
        return stored

    @staticmethod
    def _check(names: Iterable[str], known: frozenset[str], kind: str) -> None:
        unknown = sorted(set(names) - known)
        if unknown:
            raise RegistryError(f"unknown {kind}: {', '.join(unknown)}")

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, agents: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(agents, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
