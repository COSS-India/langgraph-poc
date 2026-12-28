# LangGraph POC: how agents are modelled

A running answer to the review question: how does the harness run agents that use other agents, in LangGraph,
called over A2A, without restarts and without inventing a protocol?

Everything here runs locally: one harness server with the agents, a second server playing "an agent hosted
elsewhere", and Qwen 2.5 7B in Ollama as the model. All tool data is fixed demo data.

![The six-agent scenario](diagram/six-agent-scenario.svg)

## The scenario

| Owner | Agents |
|---|---|
| Agriculture department | Crop advisor, Weather advisor, Soil advisor |
| Welfare department | Scheme helper, Loan helper, Insurance helper |
| Institution C | Farmer assistant (uses all six, plus the agent hosted elsewhere), Crop loan assistant (uses Crop advisor and Loan helper) |
| Hosted elsewhere (port 8701) | Market price agent |

Every agent has its own A2A address, `http://localhost:8700/a2a/<agent>`, so each one can also be called directly.

## Answers

| # | Question | Answer | Shown by |
|---|---|---|---|
| 1 | Is each agent its own graph, or a node in one big parent graph? | Its own graph. Each A2A call builds that agent's graph from its stored definition, using one two-node template (LLM node, tool node). This takes 2 to 120 ms | `built ... as its own graph` in every `ask` |
| 2 | Does registering a new agent restart anything? | No. Registering writes the registry; the next call builds the new agent. A conversation already running finishes on the version it started with, and the process id never changes | `scenario q2` |
| 3 | Two parents use the same sub-agent: two copies, or one? | One definition; each call is its own A2A task, with nothing shared | `scenario q3` |
| 4 | Sub-agents over A2A, or as tools? | Both, at different layers: the parent's LLM sees each sub-agent as a tool, and the tool's code sends an A2A message | `ask farmer-assistant ...` |
| 5 | A2A only, no `/runs`? | Yes. Each agent has a card and one JSON-RPC address (send, stream, get, list, cancel); `POST /runs` returns 404 | `scenario q5` |
| 6 | Where do tools and skills sit inside one agent? | The agent's own tools and a skill list go to the LLM; it asks for a skill's full text when needed, calls its tools, then answers | `ask crop-advisor ...` |

Why not agents as nodes in one parent graph: the agents would share one compiled graph. Adding an agent means
rebuilding that graph, and with LangGraph's hosted server, graphs are part of the deployment, so a new one means a
redeploy. Separate graphs keep each agent independent: its own address, version, model, tools and skills.

## For the review

1. **Run queue and workers.** Not needed for this design. They earn their place only with long background runs:
   LangGraph's own hosted server keeps a run queue in PostgreSQL, uses Redis to stream between servers, and runs a
   sweeper that puts runs from a crashed instance back on the queue
   ([data plane](https://docs.langchain.com/langsmith/data-plane),
   [scalability and resilience](https://docs.langchain.com/langgraph-platform/scalability-and-resilience)).
   Tasks here are short, so each runs inside its A2A call; a task lost with its pod is sent again. This POC runs
   with no queue, no workers and no Redis.
2. **LangGraph's checkpoint database.** The PostgreSQL saver creates four tables: `checkpoints` (a snapshot of a
   thread's state after each step), `checkpoint_blobs` (the large values in that state, such as the messages),
   `checkpoint_writes` (writes from a step still in progress) and `checkpoint_migrations`. With a shared database,
   any pod can resume a thread from its last step, but something still has to notice a crash and restart it, and
   the rows grow with every step of every thread. It is optional: this POC compiles every graph without a
   checkpointer.
3. **Custom Python tools.** Each uploaded file should run as its own MCP server in its own container, with no
   network access and with CPU, memory and time limits, and never bundled with another institution's file. An agent
   lists only the functions it binds. A review before publishing does not make tenant code safe. Not built in this
   POC.

## Run it

Needs Python 3.12 and Ollama with `qwen2.5:7b`.

```bash
cd "LangGraph PoC"
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .       # makes poc importable, so demo.py runs from any folder
cp .env.example .env            # defaults use local Qwen in Ollama
ollama serve                    # if Ollama is not already running
```

Start the two servers, each in its own terminal, so their logs are visible:

```bash
# terminal 1: the harness, with the 8 agents
PORT=8700 SEED_DIR=agents/local .venv/bin/python -m poc.server

# terminal 2: the server that plays "an agent hosted elsewhere"
PORT=8701 SEED_DIR=agents/external .venv/bin/python -m poc.server
```

To start again from the seed agents, stop both servers and delete `data/`.

## Demo script

Run these from a third terminal, in this order.

| Step | Command | What to point out |
|---|---|---|
| 1 | `.venv/bin/python -m demo.demo list` | Seven agents from three owners, each with its own A2A address |
| 2 | `.venv/bin/python -m demo.demo scenario q5` | The A2A card, and no `/runs` API (Q5) |
| 3 | `.venv/bin/python -m demo.demo ask crop-advisor "Should I spray pesticide on my paddy today? I am near Kochi."` | Inside one agent: its graph is built, then the weather tool, the skill, and the answer (Q1, Q6) |
| 4 | `.venv/bin/python -m demo.demo ask farmer-assistant "What is the paddy price at the market today, and which schemes do I qualify for with 2 acres?"` | The parent delegates to two agents in parallel, one of them on the other server, each in its own A2A task (Q4) |
| 5 | `.venv/bin/python -m demo.demo scenario q2` | A conversation is running, a new agent is registered, it answers at once, and the process id is unchanged (Q2) |
| 6 | `.venv/bin/python -m demo.demo scenario q3` | Two parents call the Crop advisor at the same moment: two separate A2A tasks (Q3) |

Two more scenarios show how context is handled:

| Command | What to point out |
|---|---|
| `.venv/bin/python -m demo.demo scenario apps` | Two apps call the same Loan helper. The A2A context id keeps their conversations apart, and each app is remembered |
| `.venv/bin/python -m demo.demo scenario newagent` | App3 registers an agent that uses two existing agents. It passes the details they need, each in its own conversation |

After each scenario a page with its graph opens in the browser. The pages are kept in `flows/`.

Conversations are kept in memory, by agent and context id, and are lost on restart.

Other commands: `card <agent>`, `tasks <agent>`, `register <file.json>`, `health`.

## How it is built

```
poc/config.py       settings, from the environment or .env
poc/registry.py     agents stored as data in one JSON file, read on every call
poc/skills.py       skill files: a name and a description, then the full text
poc/tools.py        the domain tools, with fixed demo data
poc/runtime.py      LangGraph: builds and runs one agent's graph for one task
poc/a2a_client.py   calling an agent over A2A
poc/a2a_server.py   serving agents over A2A: card, task executor, router
poc/api.py          registry and health endpoints
poc/server.py       wires the pieces together and starts the server
demo/demo.py        the demo client
agents/             agent definitions: local, external, and one to register live
```

Library versions are pinned to the ones harness-service uses (LangGraph 1.3.4, a2a-sdk 1.4.1).

## What this shows, and what it does not

Shown working: per-call graphs, registration with no restart, separate tasks for a shared sub-agent, sub-agents
called over A2A as tools, parallel delegation, an agent on another server, skills loaded on demand.

Not covered, and worth deciding before building:

1. **Loops between agents.** Nothing stops two agents calling each other forever. The agents here cannot form a
   loop, so the POC proves nothing about it. One option: pass the call chain in the A2A message metadata (it already
   carries the caller) and refuse a repeat.
2. **Latency.** Each sub-agent call is a full LLM loop of its own. With local Qwen the Farmer assistant takes 7 to
   14 seconds for a two-part question.
3. **A small model needs explicit instructions.** Qwen 2.5 7B sometimes skipped a tool or invented the weather until
   the agent's instructions gave the order of steps. A larger model would need less of this.
4. **Tasks live in memory.** A restart loses the task history, which matches the design: the harness keeps no state.
5. **Authentication, billing and the per-pod limit** are not in the POC.
