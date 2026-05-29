import os
from typing import Dict
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()


def get_openai_client(config: Dict) -> ChatOpenAI:
    model_name = config.get("model", {}).get("model_name", "gpt-3.5-turbo")
    kwargs = config.get("model", {}).get("kwargs", {})
    return ChatOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENAI_API_KEY"), max_completion_tokens=10000, model=model_name, **kwargs)


