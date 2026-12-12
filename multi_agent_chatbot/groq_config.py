"""Point the OpenAI Agents SDK at Groq's OpenAI-compatible API.

Set GROQ_API_KEY in the environment (Render dashboard -> Environment).
Optionally set GROQ_MODEL to override the default model.
"""

import os

import dotenv
from agents import (
    OpenAIChatCompletionsModel,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

dotenv.load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# llama-3.3-70b-versatile was retired by Groq in Aug 2026; gpt-oss-120b is the recommended replacement.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError(
        "GROQ_API_KEY is not set. Add it as an environment variable (e.g. in Render -> Environment)."
    )

groq_client = AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=os.environ["GROQ_API_KEY"])

# Groq only implements Chat Completions (not the OpenAI Responses API),
# and traces would otherwise be uploaded to OpenAI with no OpenAI key.
set_default_openai_client(groq_client, use_for_tracing=False)
set_default_openai_api("chat_completions")
set_tracing_disabled(True)

groq_model = OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client)
