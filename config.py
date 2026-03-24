"""
Configuration for Multi-Agent Task Planner.
Loads AWS credentials and model settings.
"""

import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrock

load_dotenv()

DEFAULT_MODEL = os.getenv("MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")


def get_model(model_id: str = None, temperature: float = 0.3) -> ChatBedrock:
    return ChatBedrock(
        model_id=model_id or DEFAULT_MODEL,
        region_name=AWS_REGION,
        model_kwargs={"temperature": temperature, "max_tokens": 4096},
    )
