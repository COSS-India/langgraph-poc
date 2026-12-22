"""The agent runtime: for every task, build that agent's LangGraph graph from its stored definition, then run it.

Every agent is its own graph, built from one two-node template: an LLM node and a tool node. Nothing is compiled
ahead of time, so a newly registered agent, or a new version of one, is used by the next task, while a task that is
already running keeps the version it started with. Sub-agents are tools whose code sends an A2A message.
"""

import json
import re
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from poc import a2a_client
from poc.config import Settings
from poc.registry import AgentSpec
from poc.skills import Skill

Emit = Callable[[str], Awaitable[None]]  # reports one step, as a line of text
LOAD_SKILL = "load_skill"
SUB_AGENT_PREFIX = "ask_"


class StepLimitReached(RuntimeError):
    """The task used up its LLM calls without an answer."""


class SkillRequest(BaseModel):
    name: str = Field(description="The name of the skill to load, exactly as listed.")


class SubAgentTask(BaseModel):
    task: str = Field(description="The task for this agent in plain words, with every detail it needs.")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _short(text: str, limit: int = 110) -> str:
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."


def build_graph(model, tools: list[BaseTool], max_steps: int, emit: Emit):
    """The two-node template: the LLM node calls the model; the tool node runs every tool call the model asked for,
    in parallel. The loop ends when the model answers without asking for a tool."""
    calls = 0

    async def llm(state: MessagesState):
        nonlocal calls
        calls += 1
        if calls > max_steps:
            raise StepLimitReached(f"no answer after {max_steps} LLM calls")
        await emit(f"LLM call {calls}")
        return {"messages": [await model.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("llm", llm)
    graph.add_node("tool", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", tools_condition, {"tools": "tool", END: END})
    graph.add_edge("tool", "llm")
    return graph.compile()  # no checkpointer: the harness keeps no state between tasks


@dataclass
class AgentRuntime:
    settings: Settings
    tool_catalog: dict[str, BaseTool]
    skills: dict[str, Skill]

    async def run(self, spec: AgentSpec, text: str, emit: Emit) -> str:
        started = time.perf_counter()
        tools = [self.tool_catalog[name] for name in spec.tools]
        if spec.skills:
            tools.append(self._skill_tool(spec.skills))
        for target in spec.sub_agents:
            sub_agent = await self._sub_agent_tool(target, spec, emit)
            if sub_agent:
                tools.append(sub_agent)
        model = ChatOpenAI(model=spec.model or self.settings.llm_model, base_url=self.settings.llm_base_url,
                           api_key=self.settings.llm_api_key, temperature=0)
        graph = build_graph(model.bind_tools(tools) if tools else model, tools, self.settings.max_steps, emit)
        built_ms = (time.perf_counter() - started) * 1000
        await emit(f"built {spec.name} v{spec.version} as its own graph, with {len(tools)} tools, in {built_ms:.0f} ms")

        messages = [SystemMessage(self._prompt(spec)), HumanMessage(text)]
        answer = ""
        async for update in graph.astream({"messages": messages}, {"recursion_limit": 4 * self.settings.max_steps},
                                          stream_mode="updates"):
            for step in update.values():
                for msg in step.get("messages", []):
                    if isinstance(msg, AIMessage) and not msg.tool_calls:
                        answer = str(msg.content)  # the model answered: the loop ends after this step
                    else:
                        await self._report(msg, emit)
        return answer

    async def _report(self, msg, emit: Emit) -> None:
        """Turn one step of the loop into a line of progress."""
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                await emit(self._describe(call))
        elif msg.name == LOAD_SKILL:
            await emit(f"skill text returned to the LLM ({len(str(msg.content))} characters)")
        elif not msg.name.startswith(SUB_AGENT_PREFIX):  # sub-agents report their own answers
            await emit(f"result of {msg.name}: {_short(msg.content)}")

    @staticmethod
    def _describe(call: dict) -> str:
        name, args = call["name"], call["args"]
        if name == LOAD_SKILL:
            return f"LLM asks for the skill '{args.get('name')}'"
        if name.startswith(SUB_AGENT_PREFIX):
            return f"LLM delegates to {name[len(SUB_AGENT_PREFIX):]}"
        return f"LLM calls the tool {name}({json.dumps(args)})"

    def _prompt(self, spec: AgentSpec) -> str:
        if not spec.skills:
            return spec.instructions
        lines = "\n".join(f"- {name}: {self.skills[name].description}" for name in spec.skills)
        return (f"{spec.instructions}\n\n<available_skills>\n{lines}\n</available_skills>\n"
                f"When the question matches one of these skills, call {LOAD_SKILL} with that skill's name before you "
                "answer, and follow what it says.")

    def _skill_tool(self, names: tuple[str, ...]) -> BaseTool:
        async def load_skill(name: str) -> str:
            if name not in names:
                return f"There is no skill named {name!r}. Available: {', '.join(names)}."
            return (f"{self.skills[name].body}\n\nFollow these steps now. Call every tool they name yourself, "
                    "before you answer.")

        return StructuredTool.from_function(
            coroutine=load_skill, name=LOAD_SKILL, args_schema=SkillRequest,
            description=f"Load the full instructions of one of your skills: {', '.join(names)}.")

    async def _sub_agent_tool(self, target: str, caller: AgentSpec, emit: Emit) -> Optional[BaseTool]:
        """Another agent, offered to the LLM as a tool. Calling it sends that agent an A2A message.
        An agent whose card cannot be fetched is left out of this task, and the task says so."""
        url = target if target.startswith("http") else self.settings.agent_url(target)
        try:
            card = await a2a_client.card(url)
        except Exception as exc:  # unreachable or unknown agent: carry on without it
            await emit(f"left out {target}: its agent card could not be fetched ({type(exc).__name__})")
            return None

        async def call_agent(task: str) -> str:
            await emit(f"sends {card.name} an A2A message: {_short(task, 90)}")
            answer, task_id = await a2a_client.ask(url, task, {"caller": caller.id})
            await emit(f"{card.name} answered, from its own A2A task {task_id[:8]}")
            return answer

        return StructuredTool.from_function(
            coroutine=call_agent, name=SUB_AGENT_PREFIX + _slug(card.name), args_schema=SubAgentTask,
            description=f"An agent: {card.description}")
