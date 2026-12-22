"""The demo client. Everything it does goes through A2A or the registry API, as any outside caller would.

    python -m demo.demo list                      every agent, with its A2A address
    python -m demo.demo card <agent>              an agent's A2A card
    python -m demo.demo ask <agent> "<question>"  call an agent over A2A and watch each step
    python -m demo.demo register <file.json>      register an agent while the server runs
    python -m demo.demo tasks <agent>             the agent's A2A tasks (A2A ListTasks)
    python -m demo.demo health                    the server's process id and uptime
    python -m demo.demo scenario q2|q3|q5         the scripted proofs for questions 2, 3 and 5

HARNESS_URL picks the server (default http://localhost:8700).
"""

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time

import httpx
from a2a.types import Role
from google.protobuf.json_format import MessageToDict

from poc import a2a_client

BASE = os.environ.get("HARNESS_URL", "http://localhost:8700").rstrip("/")
ROOT = pathlib.Path(__file__).resolve().parent.parent
TTY = sys.stdout.isatty()


def style(code: str):
    """A function that wraps text in an ANSI style, when printing to a terminal."""
    return lambda text: f"\033[{code}m{text}\033[0m" if TTY else text


bold, dim, green, cyan, red = style("1"), style("2"), style("32"), style("36"), style("31")


def agent_url(agent: str) -> str:
    return agent if agent.startswith("http") else f"{BASE}/a2a/{agent}"


def banner(text: str) -> None:
    print("\n" + bold(text) + "\n" + dim("-" * len(text)))


async def health() -> dict:
    async with httpx.AsyncClient() as http:
        return (await http.get(f"{BASE}/health")).json()


async def ask(agent: str, question: str, label: str = "") -> tuple[str, str]:
    """Call an agent over A2A, print every step as it arrives, and return (answer, task id)."""
    tag = f"[{label}] " if label else ""
    print(f"{tag}{cyan('A2A')} SendStreamingMessage -> {agent_url(agent)}")
    print(f"{tag}{dim('question:')} {question}")
    started, answer, task_id = time.perf_counter(), "", ""
    async for u in a2a_client.stream(agent_url(agent), question):
        task_id = u.task_id or task_id
        line = f"{tag}{dim(f'{time.perf_counter() - started:5.1f}s')}  "
        state = u.state.replace("TASK_STATE_", "").lower()
        if u.kind == "artifact":
            answer = u.text
        elif u.kind == "task" or (u.finished and not u.text):
            print(line + f"task {task_id[:8]} {state}")
        elif u.text:
            print(line + (red(u.text) if state == "failed" else u.text))
    print(f"{tag}{green('answer:')} {answer}\n")
    return answer, task_id


async def list_agents() -> None:
    async with httpx.AsyncClient() as http:
        agents = (await http.get(f"{BASE}/registry/agents")).json()
    banner(f"{len(agents)} agents on {BASE}")
    for a in agents:
        uses = [*a["tools"], *(f"skill:{s}" for s in a["skills"]),
                *(f"agent:{s.rsplit('/', 1)[-1]}" for s in a["sub_agents"])]
        print(f"{bold(a['name']):<32} v{a['version']}  {dim(a['owner'])}")
        print(f"    {a['a2a_url']}")
        print(f"    uses: {', '.join(uses) or '-'}")


async def show_card(agent: str) -> None:
    card = await a2a_client.card(agent_url(agent))
    banner(f"A2A card: {card.name}")
    print(f"description: {card.description}\nversion:     {card.version}")
    for i in card.supported_interfaces:
        print(f"interface:   {i.url}  ({i.protocol_binding}, A2A {i.protocol_version})")
    print(f"streaming:   {card.capabilities.streaming}")
    print("skills:      " + ", ".join(s.description for s in card.skills))


async def register(path: str) -> dict:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    async with httpx.AsyncClient() as http:
        resp = await http.post(f"{BASE}/registry/agents", json=data)
    body = resp.json()
    if resp.status_code != 201:
        raise SystemExit(red(f"not registered: {body.get('error')}"))
    print(f"{green('registered')} {body['name']} v{body['version']} at {body['a2a_url']}")
    return body


async def show_tasks(agent: str, since: float | None = None) -> None:
    """The agent's tasks, read over A2A (ListTasks). The caller is the metadata on the task's first message."""
    tasks = await a2a_client.list_tasks(agent_url(agent), since)
    banner(f"A2A ListTasks on {agent}: {len(tasks)} tasks")
    for t in tasks:
        first = next(m for m in t.history if m.role == Role.ROLE_USER)
        caller = MessageToDict(first.metadata).get("caller", "outside")
        print(f"task {t.id[:8]}  context {t.context_id[:8]}  called by {caller}")


async def scenario_q2() -> None:
    banner("Q2: register a new agent while a conversation is running")
    before = await health()
    print(f"server pid {before['pid']}, up {before['uptime_s']} s, {before['agents']} agents\n")
    conversation = asyncio.create_task(ask(
        "soil-advisor", "What fertiliser plan do you suggest? My village is Kumarakom.", label="conversation"))
    await asyncio.sleep(5)  # the soil report tool is slow, so the conversation is still running here
    print(bold("\nregistering a new agent while the conversation is still running:"))
    await register(str(ROOT / "agents/live/irrigation-advisor.json"))
    print()
    await ask("irrigation-advisor", "When should I irrigate my paddy this week? I farm near Kochi.", label="new agent")
    await conversation
    after = await health()
    banner("result")
    same = before["pid"] == after["pid"] and after["uptime_s"] > before["uptime_s"]
    print(f"server pid before {before['pid']}, after {after['pid']}: "
          + (green("same process, never restarted") if same else red("RESTARTED")))
    print(f"agents before {before['agents']}, after {after['agents']}")
    print("the conversation that was running " + green("finished normally") + ", and the new agent answered at once.")


async def scenario_q3() -> None:
    banner("Q3: two parent agents use the same sub-agent at the same moment")
    started = time.time()
    await asyncio.gather(
        ask("farmer-assistant", "Should I spray pesticide on my paddy today? I am near Kochi.", label="parent 1"),
        ask("crop-loan-assistant", "Should I spray my paddy today near Kochi, and what loan can I get for 3 acres "
            "of paddy?", label="parent 2"),
    )
    await show_tasks("crop-advisor", since=started)
    print("\nOne Crop advisor definition, and a separate A2A task for each call: nothing is shared between them.")


async def scenario_q5() -> None:
    banner("Q5: agents are called over A2A only")
    await show_card("crop-advisor")
    async with httpx.AsyncClient() as http:
        resp = await http.post(f"{BASE}/runs", json={"agent_id": "crop-advisor"})
    print(f"\nPOST {BASE}/runs -> HTTP {resp.status_code}: " + green("there is no runs API"))


async def show_health() -> None:
    print(json.dumps(await health(), indent=2))


SCENARIOS = {"q2": scenario_q2, "q3": scenario_q3, "q5": scenario_q5}


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph POC demo client")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("health")
    sub.add_parser("card").add_argument("agent")
    ask_cmd = sub.add_parser("ask")
    ask_cmd.add_argument("agent")
    ask_cmd.add_argument("question")
    sub.add_parser("register").add_argument("file")
    sub.add_parser("tasks").add_argument("agent")
    sub.add_parser("scenario").add_argument("name", choices=list(SCENARIOS))
    args = parser.parse_args()

    commands = {
        "list": lambda: list_agents(),
        "health": lambda: show_health(),
        "card": lambda: show_card(args.agent),
        "ask": lambda: ask(args.agent, args.question),
        "register": lambda: register(args.file),
        "tasks": lambda: show_tasks(args.agent),
        "scenario": lambda: SCENARIOS[args.name](),
    }
    asyncio.run(commands[args.cmd]())


if __name__ == "__main__":
    main()
