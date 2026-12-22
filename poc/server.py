"""Starts the harness: every registered agent over A2A at /a2a/{agent}, and the registry API beside it.
There is no other way to run an agent: no /runs API.

Run: python -m poc.server   (PORT, SEED_DIR and the rest come from the environment or .env)
"""

import logging
import os

import uvicorn
from starlette.applications import Starlette
from starlette.routing import Mount

from poc import api, config
from poc.a2a_server import AgentRouter
from poc.registry import Registry
from poc.runtime import AgentRuntime
from poc.skills import load_skills
from poc.tools import build_tools

log = logging.getLogger("harness")


def create_app(settings: config.Settings) -> tuple[Starlette, Registry]:
    tools = build_tools(settings)
    skills = load_skills()
    registry = Registry(settings.registry_path, frozenset(tools), frozenset(skills))
    registry.seed(settings.seed_dir)
    runtime = AgentRuntime(settings, tools, skills)
    app = Starlette(routes=[Mount("/a2a", app=AgentRouter(registry, runtime, settings)),
                            *api.routes(registry, settings)])
    return app, registry


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "a2a"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = config.load()
    app, registry = create_app(settings)
    log.info("harness on %s  (pid %s)  agents: %s", settings.public_base_url, os.getpid(),
             ", ".join(s.id for s in registry.all()))
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
