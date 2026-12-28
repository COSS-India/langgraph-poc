"""Draws a demo scenario after it has run.

demo.py writes down every step it sees. When the scenario ends, this makes flows/<scenario>.html and opens it in the
browser. The page needs no server and no internet. It is only for the demo: the harness does not know about it.
"""

import json
import pathlib
import time
import webbrowser

FLOWS = pathlib.Path(__file__).resolve().parent.parent / "flows"
PAGE = pathlib.Path(__file__).with_name("flow.html")
_steps: list[dict] = []


def start(agents: list[dict]) -> None:
    """Begin a new recording, with the agents that exist before the scenario."""
    _steps.clear()
    record("start", agents=[{k: a[k] for k in ("id", "name", "owner", "sub_agents")} for a in agents])


def record(kind: str, **data) -> None:
    """Write down one step."""
    _steps.append({"kind": kind, "at": time.time(), **data})


def show(scenario: str) -> None:
    """Make the page for this scenario and open it."""
    FLOWS.mkdir(exist_ok=True)
    steps = json.dumps({"latest": scenario, "runs": {scenario: _steps}}).replace("<", "\\u003c")
    page = FLOWS / f"{scenario}.html"
    page.write_text(PAGE.read_text(encoding="utf-8").replace("/*STEPS*/null", steps), encoding="utf-8")
    print(f"\nGraph of this scenario: {page.as_uri()}")
    webbrowser.open(page.as_uri())
