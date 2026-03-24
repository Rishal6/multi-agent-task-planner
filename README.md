# Multi-Agent Task Planner

A multi-agent orchestration system built with **LangGraph** and **AWS Bedrock (Claude)** that decomposes high-level goals into structured, prioritized execution plans.

## Architecture

```
Goal Input
    |
    v
[Planner Agent] -----> Decomposes goal into 3-6 sub-tasks
    |
    v
[Prioritizer Agent] -> Ranks by urgency, impact & dependencies
    |
    v
[Resource Agent] ----> Assigns hours, skills, risks
    |
    v
[Reviewer Agent] ----> Validates plan, scores completeness
    |
    v
Structured Plan Output
```

The system uses a **stateful graph** where each agent is a node. State flows through the graph, with each agent enriching the plan before passing it to the next.

## Tech Stack

- **LangGraph** — Stateful multi-agent orchestration with conditional routing
- **LangChain** — LLM abstraction and message handling
- **AWS Bedrock** — Claude Sonnet for reasoning (swappable to any Bedrock model)
- **Pydantic** — State schema validation
- **Rich** — Terminal output formatting

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your AWS credentials
```

## Usage

```bash
# Basic usage
python main.py "Build a RAG chatbot for internal documentation"

# With constraints
python main.py "Launch MVP in 2 weeks" -c "Team of 3 engineers, $5K budget"

# JSON output
python main.py "Migrate monolith to microservices" --json
```

## Example Output

```
Goal: Build a RAG chatbot for internal documentation

Executive Summary: The plan covers 5 tasks spanning document ingestion,
vector store setup, retrieval chain, API layer, and testing.

| Priority | Task                    | Hours | Skills              | Risk   |
|----------|-------------------------|-------|---------------------|--------|
| 1        | Set up vector store     | 4     | FAISS, Pinecone     | low    |
| 2        | Build ingestion pipeline| 8     | Python, LangChain   | medium |
| 3        | Implement RAG chain     | 6     | LangChain, Bedrock  | low    |
| 4        | Build FastAPI endpoint  | 4     | FastAPI, Docker      | low    |
| 5        | Integration testing     | 6     | pytest, evaluation   | medium |

Completeness Score: 92/100
```

## Key Concepts

- **Conditional Routing**: Each agent sets `current_phase` to determine the next node
- **State Accumulation**: Tasks get richer as they flow through agents (raw → prioritized → resourced → reviewed)
- **Separation of Concerns**: Each agent has a single responsibility with its own system prompt
