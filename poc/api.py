"""The registry and health endpoints. These manage agents; they never run one (that is A2A's job).

    GET  /registry/agents   every agent, with its A2A address
    POST /registry/agents   register an agent, or a new version of one, while the server runs
    GET  /health            process id and uptime, to show nothing restarted
"""

import logging
import os
import time

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from poc.config import Settings
from poc.registry import AgentSpec, Registry, RegistryError

log = logging.getLogger("harness")


def routes(registry: Registry, settings: Settings) -> list[Route]:
    started_at = time.time()

    def public(spec: AgentSpec) -> dict:
        return {**spec.to_dict(), "a2a_url": settings.agent_url(spec.id)}

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"pid": os.getpid(), "uptime_s": round(time.time() - started_at, 1),
                             "agents": len(registry.all())})

    async def list_agents(_request: Request) -> JSONResponse:
        return JSONResponse([public(s) for s in registry.all()])

    async def register_agent(request: Request) -> JSONResponse:
        try:
            spec = registry.register(await request.json())
        except (RegistryError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        log.info("REG   %-22s v%s  registered while running (pid %s)", spec.id, spec.version, os.getpid())
        return JSONResponse(public(spec), status_code=201)

    return [Route("/health", health),
            Route("/registry/agents", list_agents, methods=["GET"]),
            Route("/registry/agents", register_agent, methods=["POST"])]
