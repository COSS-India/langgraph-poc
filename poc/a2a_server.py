"""Serving agents over A2A: each agent's card, the executor that runs its tasks, and the router that finds the agent.

    GET  /a2a/{agent}/.well-known/agent-card.json   the agent's card
    POST /a2a/{agent}                               A2A JSON-RPC: send, stream, get, list and cancel tasks
"""

import asyncio
import logging
import time

from a2a.helpers.proto_helpers import new_task, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Part, TaskState
from google.protobuf.json_format import MessageToDict
from starlette.applications import Starlette
from starlette.responses import JSONResponse

from poc.config import Settings
from poc.registry import AgentSpec, Registry
from poc.runtime import AgentRuntime

log = logging.getLogger("harness")


def agent_card(spec: AgentSpec, url: str) -> AgentCard:
    """What an A2A client learns about an agent. Its instructions are never shown."""
    skills = [AgentSkill(id=t, name=t, description=f"tool: {t}", tags=["tool"]) for t in spec.tools]
    skills += [AgentSkill(id=s, name=s, description=f"skill: {s}", tags=["skill"]) for s in spec.skills]
    skills += [AgentSkill(id=a, name=a, description=f"uses the agent {a}", tags=["agent"]) for a in spec.sub_agents]
    return AgentCard(
        name=spec.name,
        description=spec.description,
        version=str(spec.version),
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text"],
        default_output_modes=["text"],
        skills=skills,
    )


class AgentTaskExecutor(AgentExecutor):
    """Runs the tasks of one agent. Each task reads the agent's current version and keeps it to the end."""

    def __init__(self, agent_id: str, registry: Registry, runtime: AgentRuntime):
        self.agent_id = agent_id
        self.registry = registry
        self.runtime = runtime
        self._running: dict[str, asyncio.Task] = {}

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        spec = self.registry.get(self.agent_id)
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        task = context.task_id[:8]
        log.info("A2A   %-22s v%s  task %s  called by %s", spec.id, spec.version, task, self._caller(context))
        started = time.perf_counter()

        async def progress(text: str) -> None:
            message = new_text_message(text, context_id=context.context_id, task_id=context.task_id)
            await updater.update_status(TaskState.TASK_STATE_WORKING, message=message)

        if context.current_task is None:  # a new task must be published before any update about it
            await event_queue.enqueue_event(new_task(context.task_id, context.context_id, TaskState.TASK_STATE_SUBMITTED,
                                                     history=[context.message]))
        await updater.start_work()
        self._running[context.task_id] = asyncio.current_task()
        try:
            answer = await self.runtime.run(spec, context.get_user_input(), progress, context.context_id)
        except asyncio.CancelledError:
            log.info("A2A   %-22s       task %s  cancelled", spec.id, task)
            await updater.cancel()
            return
        except Exception as exc:  # the task fails with its reason; the server carries on
            log.warning("A2A   %-22s       task %s  failed: %s", spec.id, task, exc)
            await updater.failed(new_text_message(f"{type(exc).__name__}: {exc}", context_id=context.context_id,
                                                  task_id=context.task_id))
            return
        finally:
            self._running.pop(context.task_id, None)
        await updater.add_artifact([Part(text=answer)], name="answer")
        await updater.complete()
        log.info("A2A   %-22s       task %s  done in %.1f s", spec.id, task, time.perf_counter() - started)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        running = self._running.get(context.task_id)
        if running:
            running.cancel()

    @staticmethod
    def _caller(context: RequestContext) -> str:
        """Which agent sent the message: sub-agent calls say so in the message metadata."""
        return MessageToDict(context.message.metadata).get("caller", "outside")


class AgentRouter:
    """The ASGI app mounted at /a2a. It looks the agent up in the registry on every request and hands the request to
    that agent's A2A handler, so an agent registered a moment ago answers straight away, with no restart."""

    def __init__(self, registry: Registry, runtime: AgentRuntime, settings: Settings):
        self.registry = registry
        self.runtime = runtime
        self.settings = settings
        self._apps: dict[str, Starlette] = {}

    async def __call__(self, scope, receive, send) -> None:
        mount = scope["root_path"]  # "/a2a"
        agent_id = scope["path"][len(mount):].strip("/").split("/", 1)[0]
        if self.registry.get(agent_id) is None:
            await JSONResponse({"error": f"no agent {agent_id!r}"}, status_code=404)(scope, receive, send)
            return
        agent_root = f"{mount}/{agent_id}"
        path = scope["path"] if scope["path"] != agent_root else agent_root + "/"  # POST /a2a/{agent} works too
        await self._app_for(agent_id)(dict(scope, root_path=agent_root, path=path), receive, send)

    def _app_for(self, agent_id: str) -> Starlette:
        """One A2A handler per agent, made on first use and kept, so its tasks outlive new versions of the agent."""
        if agent_id not in self._apps:
            url = self.settings.agent_url(agent_id)

            async def current_card(_card: AgentCard) -> AgentCard:
                return agent_card(self.registry.get(agent_id), url)

            card = agent_card(self.registry.get(agent_id), url)
            handler = DefaultRequestHandler(agent_executor=AgentTaskExecutor(agent_id, self.registry, self.runtime),
                                            task_store=InMemoryTaskStore(), agent_card=card)
            self._apps[agent_id] = Starlette(routes=[*create_agent_card_routes(card, card_modifier=current_card),
                                                     *create_jsonrpc_routes(handler, rpc_url="/")])
        return self._apps[agent_id]
