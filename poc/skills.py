"""Skills: Markdown files with a name and a description in front matter, and the full instructions below.

The LLM sees only the name and description of each skill an agent has. It asks for the full text when it needs it.
"""

import pathlib
from dataclasses import dataclass

SKILLS_DIR = pathlib.Path(__file__).resolve().parent / "skills"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str


def _parse(path: pathlib.Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"{path.name}: no front matter")
    _, front, body = text.split("---", 2)
    fields = {}
    for line in front.strip().splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    if not fields.get("name") or not fields.get("description"):
        raise ValueError(f"{path.name}: front matter needs a name and a description")
    return Skill(name=fields["name"], description=fields["description"], body=body.strip())


def load_skills(directory: pathlib.Path = SKILLS_DIR) -> dict[str, Skill]:
    skills = [_parse(p) for p in sorted(directory.glob("*.md"))]
    return {s.name: s for s in skills}
