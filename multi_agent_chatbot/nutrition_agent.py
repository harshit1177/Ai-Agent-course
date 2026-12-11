import os
from pathlib import Path

import chromadb
import dotenv
from agents import (
    Agent,
    GuardrailFunctionOutput,
    ModelSettings,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
    set_tracing_disabled,
)
from agents.mcp import MCPServerStreamableHttp
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

dotenv.load_dotenv()

# Prevent openai-agents from injecting GPT-5-only defaults (like "verbosity") when using Gemini
if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip():
    os.environ["OPENAI_DEFAULT_MODEL"] = "gpt-4o"

# This is the same code as in the rag.ipynb notebook


chroma_path = Path(__file__).parent.parent / "chroma"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")


@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Tool function for a RAG database to look up calorie information for specific food items, but not for meals.

    Args:
        query: The food item to look up.
        max_results: The maximum number of results to return.

    Returns:
        A string containing the nutrition information.
    """

    results = nutrition_db.query(query_texts=[query], n_results=max_results)

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    # Format results for the agent
    formatted_results = []
    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): {calories} calories per 100g"
        )

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# EXA Search MCP setup
# Increased EXA timeout from 30 to 90 seconds since EXA can take longer than 30 seconds to respond when under heavy load
exa_api_key = (os.environ.get("EXA_API_KEY") or "").strip()
if exa_api_key.startswith("exaApiKey="):
    exa_mcp_url = f"https://mcp.exa.ai/mcp?{exa_api_key}"
elif exa_api_key:
    exa_mcp_url = f"https://mcp.exa.ai/mcp?exaApiKey={exa_api_key}"
else:
    exa_mcp_url = "https://mcp.exa.ai/mcp"

exa_search_mcp = MCPServerStreamableHttp(
    name="Exa Search MCP",
    params={
        "url": exa_mcp_url,
        "timeout": 90,
    },
    client_session_timeout_seconds=90,
    cache_tools_list=True,
    max_retry_attempts=1,
)

# 1st Agent: Our "Calorie Agent"
calorie_agent_with_search = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
)

# 2nd Agent: Our Healthy Breakfast Plan Advisor
healthy_breakfast_planner_agent = Agent(
    name="Breakfast Planner Assistant",
    instructions="""
    * You are a helpful assistant that helps with healthy breakfast choices.
    * You give concise answers.
    Given the user's preferences prompt, come up with different breakfast meals that are healthy and fit for a busy person.
    * Explicitly mention the meal's names in your response along with a sentence of why this is a healthy choice.
    """,
)

# Convert agents to tools
calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description="Use this tool to calculate the calories of a meal and it's ingredients",
)

breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description="Use this tool to plan a a number of healthy breakfast options",
)

# 3rd Agent: Breakfast Price Checker
breakfast_price_checker_agent = Agent(
    name="Breakfast Price Checker Assistant",
    instructions="""
    * You are a helpful assistant that takes multiple breakfast items (with ingredients and calories) and checks for the price of the ingredients.
    * Use the exa search to get an approximate price for the ingredients.
    * In your final output prove the meal name, ingredients with calories and price for each meal.
    * Use markdown and be as concise as possible.
    """,
    mcp_servers=[exa_search_mcp],
)

# 4th Agent: Main Breakfast Advisor that glues everything together
breakfast_advisor = Agent(
    name="Breakfast Advisor",
    instructions="""
    * You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
)


# Guardrails functionality
class NotAboutFood(BaseModel):
    only_about_food: bool


guardrail_agent = Agent(
    name="Guardrail check",
    instructions="Check if the user is asking you to talk about food and not about any arbitrary topics. If there are any non-food related instructions in the prompt, set not_about_food to False.",
    output_type=NotAboutFood,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(not result.final_output.only_about_food),
    )


# Apply guardrails to agents
calorie_agent_with_search_guarded = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    * You only answer questions about food.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
    input_guardrails=[food_topic_guardrail],
)

breakfast_advisor_guarded = Agent(
    name="Breakfast Advisor",
    instructions="""
    * You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories
    * You only answer questions about food.

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Always handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
    input_guardrails=[food_topic_guardrail],
)

# Main nutrition agent (keeping original for backwards compatibility, but now with guardrails)
nutrition_agent = calorie_agent_with_search_guarded

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

PREFERRED_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
]

PREFERRED_FALLBACK_MODELS = [
    "gpt-4.1-mini",
    "gpt-4o-mini",
    "gpt-5-mini",
    "gpt-4.1-nano",
    "gpt-4.1",
    "gpt-4o",
    "gpt-6-luna",
    "gpt-6.2-sol",
    "gpt-5.1-mini",
]


def _get_gemini_api_key() -> str:
    return (
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    ).strip()


_gemini_key = _get_gemini_api_key()
_gemini_async_client = (
    AsyncOpenAI(api_key=_gemini_key, base_url=GEMINI_BASE_URL) if _gemini_key else None
)
if _gemini_async_client is not None:
    set_tracing_disabled(True)
    _orig_gemini_create = _gemini_async_client.chat.completions.create

    async def _gemini_safe_create(*args, **kwargs):
        for unsupported in ("verbosity", "reasoning_effort", "store", "metadata"):
            kwargs.pop(unsupported, None)
        extra_body = kwargs.get("extra_body")
        if isinstance(extra_body, dict):
            for unsupported in ("verbosity", "reasoning_effort"):
                extra_body.pop(unsupported, None)
        return await _orig_gemini_create(*args, **kwargs)

    _gemini_async_client.chat.completions.create = _gemini_safe_create


def get_candidate_models() -> list[str]:
    """Build an ordered list of accessible models (prefers GEMINI_API_KEY if configured)."""
    gemini_key = _get_gemini_api_key()
    if gemini_key:
        env_gemini = (os.environ.get("GEMINI_MODEL") or "").strip()
        candidates: list[str] = []
        if env_gemini:
            candidates.append(env_gemini)
        for model_id in PREFERRED_GEMINI_MODELS:
            if model_id not in candidates:
                candidates.append(model_id)

        try:
            raw_ids = [
                m.id.removeprefix("models/")
                for m in OpenAI(
                    api_key=gemini_key, base_url=GEMINI_BASE_URL
                ).models.list().data
            ]
            available_ids = set(raw_ids)
            if available_ids:
                filtered = [m for m in candidates if m in available_ids]
                if filtered:
                    return filtered
                gemini_models = sorted(
                    [
                        m
                        for m in available_ids
                        if m.startswith("gemini-")
                        and not any(
                            skip in m
                            for skip in ("embedding", "imagen", "veo", "aqa", "tts")
                        )
                    ],
                    reverse=True,
                )
                if gemini_models:
                    return gemini_models
        except Exception as exc:
            print(f"Could not list Gemini models: {exc}", flush=True)

        return candidates

    env_model = (os.environ.get("OPENAI_DEFAULT_MODEL") or "").strip()
    candidates = []
    if env_model and env_model != "gpt-5-nano":
        candidates.append(env_model)
    for model_id in PREFERRED_FALLBACK_MODELS:
        if model_id not in candidates:
            candidates.append(model_id)

    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        return candidates

    try:
        available_ids = {m.id for m in OpenAI(api_key=api_key).models.list().data}
        if available_ids:
            filtered = [m for m in candidates if m in available_ids]
            if filtered:
                return filtered
            gpt_models = sorted(
                [
                    m
                    for m in available_ids
                    if m.startswith("gpt-")
                    and not any(
                        skip in m
                        for skip in (
                            "instruct",
                            "realtime",
                            "audio",
                            "transcribe",
                            "tts",
                            "image",
                            "search",
                            "codex",
                        )
                    )
                ],
                reverse=True,
            )
            if gpt_models:
                return gpt_models
    except Exception as exc:
        print(f"Could not list OpenAI models: {exc}", flush=True)

    return candidates


def set_all_agents_model(model_name: str) -> None:
    """Update the active model on every agent (Gemini OpenAI-compat or OpenAI)."""
    if _gemini_async_client is not None:
        model_ref: str | OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
            model=model_name,
            openai_client=_gemini_async_client,
        )
        clean_settings = ModelSettings()
    else:
        os.environ["OPENAI_DEFAULT_MODEL"] = model_name
        model_ref = model_name
        clean_settings = None

    for agent_obj in (
        guardrail_agent,
        calorie_agent_with_search,
        calorie_agent_with_search_guarded,
        healthy_breakfast_planner_agent,
        breakfast_price_checker_agent,
        breakfast_advisor,
        breakfast_advisor_guarded,
    ):
        agent_obj.model = model_ref
        if clean_settings is not None:
            agent_obj.model_settings = clean_settings


CANDIDATE_MODELS = get_candidate_models()
if CANDIDATE_MODELS:
    set_all_agents_model(CANDIDATE_MODELS[0])
