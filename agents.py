"""
Multi-Agent Task Planner — Agent Definitions
Each agent is a specialized LLM-powered node in the LangGraph workflow.
Uses AWS Bedrock (Claude) for reasoning.
"""

import json
from typing import Any
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage
from config import get_model


def create_planner_agent():
    """Decomposes a high-level goal into actionable sub-tasks."""
    llm = get_model()

    def planner(state: dict) -> dict:
        goal = state["goal"]
        messages = [
            SystemMessage(content=(
                "You are a Task Planner agent. Given a high-level goal, decompose it into "
                "3-6 concrete, actionable sub-tasks. Return a JSON array of objects with "
                "'id', 'task', 'description', and 'dependencies' (list of task ids this depends on). "
                "Output ONLY valid JSON, no markdown."
            )),
            HumanMessage(content=f"Goal: {goal}")
        ]
        response = llm.invoke(messages)
        tasks = json.loads(response.content)
        return {**state, "tasks": tasks, "current_phase": "prioritize"}

    return planner


def create_prioritizer_agent():
    """Ranks tasks by urgency, impact, and dependency order."""
    llm = get_model()

    def prioritizer(state: dict) -> dict:
        tasks = state["tasks"]
        messages = [
            SystemMessage(content=(
                "You are a Task Prioritizer agent. Given a list of tasks with dependencies, "
                "return them in optimal execution order. Add a 'priority' field (1=highest) "
                "and 'reasoning' for each. Output ONLY valid JSON array, no markdown."
            )),
            HumanMessage(content=json.dumps(tasks, indent=2))
        ]
        response = llm.invoke(messages)
        prioritized = json.loads(response.content)
        return {**state, "prioritized_tasks": prioritized, "current_phase": "assign"}

    return prioritizer


def create_resource_agent():
    """Assigns resources, estimates effort, and identifies risks."""
    llm = get_model()

    def resource_allocator(state: dict) -> dict:
        tasks = state["prioritized_tasks"]
        constraints = state.get("constraints", "No specific constraints.")
        messages = [
            SystemMessage(content=(
                "You are a Resource Allocation agent. For each task, assign: "
                "'estimated_hours', 'required_skills' (list), 'risk_level' (low/medium/high), "
                "and 'risk_mitigation' strategy. Consider the constraints provided. "
                "Output ONLY valid JSON array, no markdown."
            )),
            HumanMessage(content=(
                f"Tasks:\n{json.dumps(tasks, indent=2)}\n\nConstraints: {constraints}"
            ))
        ]
        response = llm.invoke(messages)
        allocated = json.loads(response.content)
        return {**state, "allocated_tasks": allocated, "current_phase": "review"}

    return resource_allocator


def create_reviewer_agent():
    """Reviews the full plan for completeness, gaps, and provides final summary."""
    llm = get_model()

    def reviewer(state: dict) -> dict:
        goal = state["goal"]
        tasks = state["allocated_tasks"]
        messages = [
            SystemMessage(content=(
                "You are a Plan Reviewer agent. Review the complete task plan against the "
                "original goal. Provide:\n"
                "1. 'completeness_score' (0-100)\n"
                "2. 'gaps' — any missing tasks or risks\n"
                "3. 'suggestions' — improvements\n"
                "4. 'final_plan' — the approved task list with any modifications\n"
                "5. 'summary' — a 2-3 sentence executive summary\n"
                "Output ONLY valid JSON object, no markdown."
            )),
            HumanMessage(content=(
                f"Original Goal: {goal}\n\nProposed Plan:\n{json.dumps(tasks, indent=2)}"
            ))
        ]
        response = llm.invoke(messages)
        review = json.loads(response.content)
        return {**state, "review": review, "current_phase": "complete"}

    return reviewer
