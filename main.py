"""
Multi-Agent Task Planner — CLI Entry Point
Accepts a goal and optional constraints, runs the 4-agent pipeline,
and prints a structured execution plan.
"""

import argparse
import json
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint
from graph import build_graph


console = Console()


def display_plan(result: dict):
    review = result.get("review", {})

    console.print(Panel(
        f"[bold]{result['goal']}[/bold]",
        title="Goal",
        border_style="cyan"
    ))

    if "summary" in review:
        console.print(Panel(review["summary"], title="Executive Summary", border_style="green"))

    table = Table(title="Execution Plan", show_lines=True)
    table.add_column("Priority", style="bold yellow", width=8)
    table.add_column("Task", style="bold white", width=30)
    table.add_column("Hours", width=8)
    table.add_column("Skills", width=25)
    table.add_column("Risk", width=8)

    final_tasks = review.get("final_plan", result.get("allocated_tasks", []))
    for task in final_tasks:
        risk_color = {"low": "green", "medium": "yellow", "high": "red"}.get(
            task.get("risk_level", "low"), "white"
        )
        table.add_row(
            str(task.get("priority", "-")),
            task.get("task", task.get("description", "")),
            str(task.get("estimated_hours", "-")),
            ", ".join(task.get("required_skills", [])),
            f"[{risk_color}]{task.get('risk_level', '-')}[/{risk_color}]",
        )
    console.print(table)

    score = review.get("completeness_score", "N/A")
    console.print(f"\n[bold]Completeness Score:[/bold] {score}/100")

    gaps = review.get("gaps", [])
    if gaps:
        console.print("\n[bold red]Gaps Identified:[/bold red]")
        for gap in (gaps if isinstance(gaps, list) else [gaps]):
            console.print(f"  - {gap}")

    suggestions = review.get("suggestions", [])
    if suggestions:
        console.print("\n[bold blue]Suggestions:[/bold blue]")
        for s in (suggestions if isinstance(suggestions, list) else [suggestions]):
            console.print(f"  - {s}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Task Planner powered by LangGraph + AWS Bedrock")
    parser.add_argument("goal", help="The high-level goal to plan")
    parser.add_argument("--constraints", "-c", default="", help="Optional constraints (budget, timeline, team size)")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted table")
    args = parser.parse_args()

    console.print("\n[bold cyan]Multi-Agent Task Planner[/bold cyan]")
    console.print("Agents: Planner -> Prioritizer -> Resource Allocator -> Reviewer\n")

    with console.status("[bold green]Running agent pipeline..."):
        graph = build_graph()
        result = graph.invoke({
            "goal": args.goal,
            "constraints": args.constraints or "No specific constraints.",
            "current_phase": "plan",
        })

    if args.json:
        print(json.dumps(result.get("review", {}), indent=2))
    else:
        display_plan(result)


if __name__ == "__main__":
    main()
