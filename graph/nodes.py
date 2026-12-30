import logging
from functools import lru_cache
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, ToolMessage, AIMessage
from pydantic import BaseModel, Field
from typing import Literal

# Local Imports
from graph.state import GraphState
from tools import search_tools
from graph.prompts import (
    SUPERVISOR_SYSTEM_PROMPT,
    PROPONENT_SYSTEM_PROMPT,
    CRITIC_SYSTEM_PROMPT,
    LIBRARIAN_SYSTEM_PROMPT,
    NOVELTY_SYSTEM_PROMPT,
    METHODOLOGY_SYSTEM_PROMPT
)


MODEL_ID = "openai/gpt-oss-120b"
MAX_DEBATE_TURNS = 10
ALLOWED_SPEAKERS = {
    "Proponent",
    "Critic",
    "Librarian",
    "Novelty_Detector",
    "Methodology_Auditor",
    "End",
}
logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _model(temperature: float):
    """Initialize only when invoked; offline imports and tests need no API key."""
    return ChatGroq(model=MODEL_ID, temperature=temperature, timeout=30, max_retries=2)


def execute_tools_inline(response, tools_list):
    """Return exactly one ToolMessage per call, even when a tool fails."""
    tool_map = {tool.name: tool for tool in tools_list}
    tool_outputs = []
    for call in response.tool_calls:
        name = call["name"]
        if name not in tool_map:
            result = "Search unavailable: unknown tool."
        else:
            try:
                result = tool_map[name].invoke(call["args"])
            except Exception:
                logger.warning("Literature search tool failed: %s", name)
                result = "Search unavailable: tool execution failed. No evidence retrieved."
        tool_outputs.append(ToolMessage(
            tool_call_id=call["id"], content=str(result), name=name,
        ))
    return tool_outputs


def _finish_turn(state, response, speaker):
    response.name = speaker
    return {
        "messages": [response],
        "current_speaker": speaker,
        "debate_round": state.get("debate_round", 0) + 1,
    }


def _search_node(state, prompt, speaker):
    messages = state["messages"]
    try:
        llm = _model(0.5)
        response = llm.bind_tools(search_tools).invoke([
            SystemMessage(content=prompt), *messages,
        ])
    except Exception as error:
        logger.warning("Literature search request failed: %s", type(error).__name__)
        response = AIMessage(content="Literature search request failed; no evidence retrieved.")
    if response.tool_calls:
        results = execute_tools_inline(response, search_tools)
        # Deliberately use the unbound model for synthesis: no recursive search calls.
        try:
            response = llm.invoke([
                SystemMessage(content=prompt), *messages, response, *results,
                SystemMessage(content="Summarize only the available search evidence. "
                              "Report search failures and uncertainty. Do not claim novelty "
                              "or factual verification solely from missing search results."),
            ])
        except Exception as error:
            logger.warning("Literature search synthesis failed: %s", type(error).__name__)
            response = AIMessage(content="")
    if response.tool_calls or not response.content:
        response = AIMessage(
            content="Literature search response was inconclusive; no supported conclusion can be drawn."
        )
    return _finish_turn(state, response, speaker)


class RouteSchema(BaseModel):
    """
    Schema for routing decisions made by the Supervisor.
    """
    next_speaker: Literal[
        "Proponent", 
        "Critic", 
        "Librarian",
        "Novelty_Detector",
        "Methodology_Auditor", 
        "End"] = Field(description="The next agent node to activate.")
    reasoning: str = Field(description="The reasoning behind the routing decision.")


def supervisor_node(state: GraphState):
    """
    Supervisor node that routes the conversation
    """
    messages = state.get("messages", [])
    current_round = state.get("debate_round", 0)
    
    if current_round >= MAX_DEBATE_TURNS or not messages:
        return {"next_speaker": "End"}

    # 2. Prepare Context
    last_msg = messages[-1]
    last_speaker = "User"
    if hasattr(last_msg, "name") and last_msg.name:
        last_speaker = last_msg.name
        
    system_prompt = SUPERVISOR_SYSTEM_PROMPT.format(
        debate_round=current_round,
        last_speaker=last_speaker
    )
    
    try:
        structured_llm = _model(0.5).with_structured_output(RouteSchema)
        decision = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            *messages
        ])
        next_node = decision.next_speaker
    except Exception as e:
        logger.warning("Supervisor routing failed: %s", type(e).__name__)
        next_node = "End"

    if next_node not in ALLOWED_SPEAKERS:
        logger.warning("Supervisor returned an unsupported route; ending debate")
        next_node = "End"

    logger.info("Supervisor selected %s (turn %s)", next_node, current_round)
    return {"next_speaker": next_node}





def proponent_node(state: GraphState):
    response = _model(0.7).invoke([
        SystemMessage(content=PROPONENT_SYSTEM_PROMPT), *state["messages"],
    ])
    return _finish_turn(state, response, "Proponent")


def critic_node(state: GraphState):
    response = _model(0.7).invoke([
        SystemMessage(content=CRITIC_SYSTEM_PROMPT), *state["messages"],
    ])
    return _finish_turn(state, response, "Critic")


def librarian_node(state: GraphState):
    return _search_node(state, LIBRARIAN_SYSTEM_PROMPT, "Librarian")


def novelty_node(state: GraphState):
    return _search_node(state, NOVELTY_SYSTEM_PROMPT, "Novelty_Detector")


def methodology_node(state: GraphState):
    response = _model(0.7).invoke([
        SystemMessage(content=METHODOLOGY_SYSTEM_PROMPT), *state["messages"],
    ])
    return _finish_turn(state, response, "Methodology_Auditor")
