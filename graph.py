"""
Multi-Agent Task Planner — LangGraph Workflow
Orchestrates 4 specialized agents in a stateful graph:
  Planner → Prioritizer → Resource Allocator → Reviewer
"""

from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from agents import (
    create_planner_agent,
    create_prioritizer_agent,
    create_resource_agent,
    create_reviewer_agent,
)


class PlannerState(TypedDict):
    goal: str
    constraints: Optional[str]
    tasks: Optional[list]
    prioritized_tasks: Optional[list]
    allocated_tasks: Optional[list]
    review: Optional[dict]
    current_phase: str


def route_phase(state: PlannerState) -> str:
    phase = state.get("current_phase", "plan")
    routing = {
        "plan": "planner",
        "prioritize": "prioritizer",
        "assign": "resource_allocator",
        "review": "reviewer",
        "complete": END,
    }
    return routing.get(phase, END)


def build_graph() -> StateGraph:
    graph = StateGraph(PlannerState)

    graph.add_node("planner", create_planner_agent())
    graph.add_node("prioritizer", create_prioritizer_agent())
    graph.add_node("resource_allocator", create_resource_agent())
    graph.add_node("reviewer", create_reviewer_agent())

    graph.set_entry_point("planner")

    graph.add_conditional_edges("planner", route_phase)
    graph.add_conditional_edges("prioritizer", route_phase)
    graph.add_conditional_edges("resource_allocator", route_phase)
    graph.add_conditional_edges("reviewer", route_phase)

    return graph.compile()
