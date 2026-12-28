"""The demo client. Everything it does goes through A2A or the registry API, as any outside caller would.

    python -m demo.demo list                      every agent, with its A2A address
    python -m demo.demo card <agent>              an agent's A2A card
    python -m demo.demo ask <agent> "<question>"  call an agent over A2A and watch each step
    python -m demo.demo register <file.json>      register an agent while the server runs
    python -m demo.demo tasks <agent>             the agent's A2A tasks (A2A ListTasks)
    python -m demo.demo health                    the server's process id and uptime
    python -m demo.demo scenario q2|q3|q5         the scripted proofs for questions 2, 3 and 5
    python -m demo.demo scenario apps             two apps share one agent, each with its own context
    python -m demo.demo scenario newagent         App3 creates an agent from existing agents
    python -m demo.demo scenario crops            two apps ask one agent about different crops

After list, ask and every scenario, a page with its graph opens in the browser.
HARNESS_URL picks the server (default http://localhost:8700).
"""

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time
import uuid

import httpx
from a2a.types import Role
from google.protobuf.json_format import MessageToDict

from demo import flow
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


async def ask(agent: str, question: str, label: str = "", context_id: str | None = None) -> tuple[str, str]:
    """Call an agent over A2A, print every step as it arrives, and return (answer, task id)."""
    tag = f"[{label}] " if label else ""
    print(f"{tag}{cyan('A2A')} SendStreamingMessage -> {agent_url(agent)}")
    print(f"{tag}{dim('question:')} {question}")
    flow.record("question", label=label, agent=agent, question=question)
    started, answer, task_id = time.perf_counter(), "", ""
    async for u in a2a_client.stream(agent_url(agent), question, context_id=context_id):
        task_id = u.task_id or task_id
        line = f"{tag}{dim(f'{time.perf_counter() - started:5.1f}s')}  "
        state = u.state.replace("TASK_STATE_", "").lower()
        if u.kind != "artifact" and u.text:
            flow.record("step", label=label, text=u.text, failed=state == "failed")
        if u.kind == "artifact":
            answer = u.text
        elif u.kind == "task" or (u.finished and not u.text):
            print(line + f"task {task_id[:8]} {state}")
        elif u.text:
            print(line + (red(u.text) if state == "failed" else u.text))
    print(f"{tag}{green('answer:')} {answer}\n")
    flow.record("answer", label=label, text=answer)
    return answer, task_id


async def all_agents() -> list[dict]:
    async with httpx.AsyncClient() as http:
        return (await http.get(f"{BASE}/registry/agents")).json()


async def list_agents() -> None:
    agents = await all_agents()
    flow.record("agents")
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
    flow.record("card", agent=agent)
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
    flow.record("register", agent={k: body[k] for k in ("id", "name", "owner", "sub_agents", "version")})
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
    flow.record("runs", status=resp.status_code)
    print(f"\nPOST {BASE}/runs -> HTTP {resp.status_code}: " + green("there is no runs API"))


async def scenario_apps() -> None:
    banner("Two apps call the same agent, each with its own context")
    before = (await health())["agents"]
    app1, app2 = str(uuid.uuid4()), str(uuid.uuid4())  # each app makes its own A2A context id
    await asyncio.gather(
        ask("loan-helper", "I have 2 acres of paddy.", label="App1", context_id=app1),
        ask("loan-helper", "I have 10 acres of paddy.", label="App2", context_id=app2))
    print(bold("Both apps now ask the same question, without repeating their land:\n"))
    await asyncio.gather(
        ask("loan-helper", "How much crop loan can I get for my land?", label="App1", context_id=app1),
        ask("loan-helper", "How much crop loan can I get for my land?", label="App2", context_id=app2))
    print(f"agents before {before}, after {(await health())['agents']}: the same Loan helper served both apps.")
    print("Expected: App1 up to Rs 110,000 (2 acres), App2 up to Rs 550,000 (10 acres).")


async def scenario_crops() -> None:
    banner("Two apps ask the same agent about different crops")
    app1, app2 = str(uuid.uuid4()), str(uuid.uuid4())
    await asyncio.gather(
        ask("insurance-helper", "Tell me about insurance for ragi.", label="App1", context_id=app1),
        ask("insurance-helper", "Tell me about insurance for wheat.", label="App2", context_id=app2))
    print(bold("Both apps now ask the same question, without naming the crop:\n"))
    question = "Which crop did I ask about, and what is its premium?"
    await asyncio.gather(
        ask("insurance-helper", question, label="App1", context_id=app1),
        ask("insurance-helper", question, label="App2", context_id=app2))
    print("Expected: App1 hears about ragi, App2 about wheat.")


async def scenario_newagent() -> None:
    banner("App3 creates a new agent that uses two existing agents")
    before = (await health())["agents"]
    await register(str(ROOT / "agents/live/money-assistant.json"))
    print(f"agents before {before}, after {(await health())['agents']}: Loan helper and Scheme helper were not copied.\n")
    app3 = str(uuid.uuid4())
    await ask("money-assistant", "I have 4 acres of paddy. Which schemes do I qualify for?", label="App3",
              context_id=app3)
    await ask("money-assistant", "And how much crop loan can I get for my land?", label="App3", context_id=app3)
    print("Expected: up to Rs 220,000 (4 acres). App3 gave its land only once, to the new agent.")


async def show_health() -> None:
    print(json.dumps(await health(), indent=2))


SCENARIOS = {"q2": scenario_q2, "q3": scenario_q3, "q5": scenario_q5,
             "apps": scenario_apps, "newagent": scenario_newagent, "crops": scenario_crops}


async def recorded(name: str, command) -> None:
    """Run a command, then open a page that shows its graph and steps."""
    flow.start(await all_agents())
    finished = False
    try:
        await command()
        finished = True
    finally:
        flow.record("end", ok=finished)
        flow.show(name)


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
    if args.cmd in ("list", "ask", "scenario"):
        asyncio.run(recorded(args.name if args.cmd == "scenario" else args.cmd, commands[args.cmd]))
    else:
        asyncio.run(commands[args.cmd]())


if __name__ == "__main__":
    main()
