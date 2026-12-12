import csv
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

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

# Fast in-memory nutrition lookup over data/calories.csv (avoids heavy ONNX downloads on Render Free Tier)
_CALORIES_CSV = Path(__file__).parent.parent / "data" / "calories.csv"


def _tokenize_food(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_food_rows() -> list[tuple[str, str, str, str, frozenset[str]]]:
    rows: list[tuple[str, str, str, str, frozenset[str]]] = []
    with _CALORIES_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            item = (row.get("FoodItem") or "").strip()
            category = (row.get("FoodCategory") or "").strip()
            cals = (row.get("Cals_per100grams") or "").replace(" cal", "").strip()
            if not item:
                continue
            norm = " ".join(_tokenize_food(item))
            tokens = frozenset(_tokenize_food(f"{item} {category}"))
            rows.append((item, category, cals, norm, tokens))
    return rows


_FOOD_ROWS = _load_food_rows()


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
    q_tokens = _tokenize_food(query)
    q_norm = " ".join(q_tokens)
    if not q_norm:
        return f"No nutrition information found for: {query}"

    q_set = set(q_tokens)
    scored: list[tuple[float, str, str, str]] = []
    for item, category, cals, norm, tokens in _FOOD_ROWS:
        score = 0.0
        if norm == q_norm:
            score += 100.0
        elif q_norm in norm:
            score += 40.0 + (len(q_norm) / max(len(norm), 1)) * 20.0
        elif norm in q_norm:
            score += 30.0

        overlap = len(q_set & tokens)
        if overlap > 0:
            score += (overlap / len(q_set)) * 25.0

        score += SequenceMatcher(None, q_norm, norm).ratio() * 15.0
        if score >= 12.0:
            scored.append((score, item, category, cals))

    scored.sort(key=lambda x: x[0], reverse=True)
    formatted_results: list[str] = []
    seen: set[tuple[str, str]] = set()
    for _, item, category, cals in scored:
        key = (item.lower(), cals)
        if key in seen:
            continue
        seen.add(key)
        formatted_results.append(f"{item.title()} ({category.title()}): {cals} calories per 100g")
        if len(formatted_results) >= max_results:
            break

    if not formatted_results:
        return f"No nutrition information found for: {query}"

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# EXA Search MCP setup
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
        "timeout": 20,
    },
    client_session_timeout_seconds=20,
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
    instructions="Check if the user is asking about food, nutrition, calories, or meals. Set only_about_food to True if it is food-related, and False otherwise.",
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
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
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


_THOUGHT_SIG_CACHE: dict[object, object] = {}


def _extract_extra_content(obj) -> object | None:
    extra = getattr(obj, "extra_content", None)
    if extra is None and getattr(obj, "model_extra", None):
        extra = obj.model_extra.get("extra_content")
    return extra


def _capture_stream_tc(
    tc,
    fallback_idx: int,
    index_to_id: dict[int, str],
    index_to_fn: dict[int, list[str]],
    pending_extra: dict[int, object],
) -> None:
    raw_idx = getattr(tc, "index", None)
    idx = fallback_idx if raw_idx is None else raw_idx
    tc_id = getattr(tc, "id", None)
    if tc_id:
        index_to_id[idx] = tc_id

    fn = getattr(tc, "function", None)
    if fn is not None:
        entry = index_to_fn.setdefault(idx, ["", ""])
        if getattr(fn, "name", None):
            entry[0] = fn.name
        if getattr(fn, "arguments", None):
            entry[1] += fn.arguments

    extra = _extract_extra_content(tc)
    if extra is not None:
        pending_extra[idx] = extra

    if idx in pending_extra:
        saved_extra = pending_extra[idx]
        if len(_THOUGHT_SIG_CACHE) > 500:
            _THOUGHT_SIG_CACHE.clear()
        resolved_id = tc_id or index_to_id.get(idx)
        if resolved_id:
            _THOUGHT_SIG_CACHE[resolved_id] = saved_extra
        if idx in index_to_fn:
            name, args = index_to_fn[idx]
            if name:
                _THOUGHT_SIG_CACHE[(name, args)] = saved_extra


class _ThoughtSigAsyncStream:
    """AsyncStream proxy that captures Gemini thought_signature extra_content on tool calls."""

    def __init__(self, stream):
        self._stream = stream
        self._index_to_id: dict[int, str] = {}
        self._index_to_fn: dict[int, list[str]] = {}
        self._pending_extra: dict[int, object] = {}

    def __aiter__(self):
        return self

    async def __anext__(self):
        chunk = await self._stream.__anext__()
        for choice in getattr(chunk, "choices", None) or ():
            delta = getattr(choice, "delta", None)
            for pos, tc in enumerate(getattr(delta, "tool_calls", None) or ()):
                _capture_stream_tc(
                    tc, pos, self._index_to_id, self._index_to_fn, self._pending_extra
                )
        return chunk

    async def __aenter__(self):
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return await self._stream.__aexit__(exc_type, exc, tb)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _inject_thought_signatures(messages) -> None:
    if not isinstance(messages, list):
        return
    for msg in messages:
        if not (isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list)):
            continue
        for tc in msg["tool_calls"]:
            if not isinstance(tc, dict) or "extra_content" in tc:
                continue
            sig = _THOUGHT_SIG_CACHE.get(tc.get("id"))
            if sig is None and isinstance(tc.get("function"), dict):
                fn = tc["function"]
                sig = _THOUGHT_SIG_CACHE.get((fn.get("name"), fn.get("arguments")))
            if sig is not None:
                tc["extra_content"] = sig


_gemini_key = _get_gemini_api_key()
_gemini_async_client = (
    AsyncOpenAI(
        api_key=_gemini_key,
        base_url=GEMINI_BASE_URL,
        max_retries=0,
        timeout=45.0,
    )
    if _gemini_key
    else None
)
if _gemini_async_client is not None:
    set_tracing_disabled(True)
    _orig_gemini_create = _gemini_async_client.chat.completions.create

    async def _gemini_safe_create(*args, **kwargs):
        for unsupported in (
            "verbosity",
            "reasoning_effort",
            "parallel_tool_calls",
            "store",
            "metadata",
        ):
            kwargs.pop(unsupported, None)
        extra_body = kwargs.get("extra_body")
        if isinstance(extra_body, dict):
            for unsupported in ("verbosity", "reasoning_effort", "parallel_tool_calls"):
                extra_body.pop(unsupported, None)

        _inject_thought_signatures(kwargs.get("messages"))
        try:
            response = await _orig_gemini_create(*args, **kwargs)
        except Exception as exc:
            if "INVALID_ARGUMENT" in str(exc):
                msgs = kwargs.get("messages") or []
                summary = [
                    (
                        m.get("role") if isinstance(m, dict) else type(m).__name__,
                        [
                            (
                                tc.get("id"),
                                (tc.get("function") or {}).get("name"),
                                "extra_content" in tc,
                            )
                            for tc in (m.get("tool_calls") or [])
                            if isinstance(tc, dict)
                        ]
                        if isinstance(m, dict) and m.get("tool_calls")
                        else None,
                    )
                    for m in msgs
                ]
                print(
                    f"[gemini 400] stream={kwargs.get('stream')} msgs={summary} err={exc}",
                    flush=True,
                )
            raise

        if kwargs.get("stream"):
            return _ThoughtSigAsyncStream(response)

        for choice in getattr(response, "choices", None) or ():
            message = getattr(choice, "message", None)
            for tc in getattr(message, "tool_calls", None) or ():
                extra = _extract_extra_content(tc)
                if extra is not None:
                    if len(_THOUGHT_SIG_CACHE) > 500:
                        _THOUGHT_SIG_CACHE.clear()
                    if getattr(tc, "id", None):
                        _THOUGHT_SIG_CACHE[tc.id] = extra
                    fn = getattr(tc, "function", None)
                    if fn is not None and getattr(fn, "name", None):
                        _THOUGHT_SIG_CACHE[(fn.name, getattr(fn, "arguments", ""))] = extra
        return response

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
                gemini_models = sorted(
                    [
                        m
                        for m in available_ids
                        if m.startswith("gemini-")
                        and not any(
                            skip in m
                            for skip in (
                                "embedding",
                                "imagen",
                                "veo",
                                "aqa",
                                "tts",
                                "image",
                                "audio",
                                "robotics",
                                "computer-use",
                                "deep-research",
                            )
                        )
                    ],
                    reverse=True,
                )
                filtered = [m for m in candidates if m in available_ids]
                for gm in gemini_models:
                    if gm not in filtered:
                        filtered.append(gm)
                if filtered:
                    return filtered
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
