"""Calling agents over A2A. Sub-agent tools use this to call other agents, and the demo uses it to call any agent.

Every call goes over the A2A protocol (JSON-RPC over HTTP), whether the agent is on this server or elsewhere.
"""

import uuid
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers.proto_helpers import get_artifact_text, get_message_text
from a2a.types import AgentCard, ListTasksRequest, Message, Part, Role, SendMessageRequest, Task, TaskState
from google.protobuf.struct_pb2 import Struct
from google.protobuf.timestamp_pb2 import Timestamp

TIMEOUT = httpx.Timeout(600.0, connect=10.0)
FINAL_STATES = {"TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"}


@dataclass
class Update:
    """One event from an agent's stream, flattened to what the callers here need."""
    kind: str  # "task", "status", "artifact" or "message"
    task_id: str = ""
    state: str = ""
    text: str = ""

    @property
    def finished(self) -> bool:
        return self.state in FINAL_STATES


def _to_update(resp) -> Update:
    if resp.HasField("task"):
        return Update("task", resp.task.id, TaskState.Name(resp.task.status.state))
    if resp.HasField("status_update"):
        event = resp.status_update
        text = get_message_text(event.status.message) if event.status.HasField("message") else ""
        return Update("status", event.task_id, TaskState.Name(event.status.state), text)
    if resp.HasField("artifact_update"):
        event = resp.artifact_update
        return Update("artifact", event.task_id, text=get_artifact_text(event.artifact))
    return Update("message", resp.message.task_id, text=get_message_text(resp.message))


async def stream(url: str, text: str, metadata: Optional[dict] = None,
                 context_id: Optional[str] = None) -> AsyncIterator[Update]:
    """Send one message to the agent at url (A2A SendStreamingMessage) and yield its updates until the task ends.
    Send the same context_id again to continue a conversation; leave it out to start a new one."""
    meta = Struct()
    meta.update(metadata or {})
    message = Message(message_id=str(uuid.uuid4()), role=Role.ROLE_USER, parts=[Part(text=text)], metadata=meta,
                      context_id=context_id)
    async with httpx.AsyncClient(timeout=TIMEOUT) as http:
        client = await create_client(url, ClientConfig(streaming=True, httpx_client=http))
        async for resp in client.send_message(SendMessageRequest(message=message)):
            yield _to_update(resp)


async def ask(url: str, text: str, metadata: Optional[dict] = None,
              context_id: Optional[str] = None) -> tuple[str, str]:
    """Send one message and wait for the answer. Returns (answer, task id); raises if the task failed."""
    answer, task_id, failure = "", "", ""
    async for update in stream(url, text, metadata, context_id):
        task_id = update.task_id or task_id
        if update.kind == "artifact":
            answer = update.text
        elif update.state == "TASK_STATE_FAILED":
            failure = update.text
    if failure:
        raise RuntimeError(failure)
    return answer, task_id


async def card(url: str) -> AgentCard:
    """The agent card published at url/.well-known/agent-card.json."""
    async with httpx.AsyncClient(timeout=TIMEOUT) as http:
        return await A2ACardResolver(http, url).get_agent_card()


async def list_tasks(url: str, since: Optional[float] = None) -> list[Task]:
    """The agent's tasks (A2A ListTasks), optionally only those updated after the unix time `since`."""
    request = ListTasksRequest(history_length=50)
    if since is not None:
        request.status_timestamp_after.CopyFrom(Timestamp(seconds=int(since)))
    async with httpx.AsyncClient(timeout=TIMEOUT) as http:
        client = await create_client(url, ClientConfig(streaming=True, httpx_client=http))
        return list((await client.list_tasks(request)).tasks)
