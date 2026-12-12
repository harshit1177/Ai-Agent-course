import asyncio
import os
import uuid

import chainlit as cl
import dotenv
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import (
    CANDIDATE_MODELS,
    exa_search_mcp,
    nutrition_agent,
    set_all_agents_model,
)
from openai import NotFoundError, PermissionDeniedError
from openai.types.responses import ResponseTextDeltaEvent

dotenv.load_dotenv()

_mcp_connect_lock = asyncio.Lock()
_mcp_connected = False
_active_model_index = 0


def _is_model_access_error(exc: Exception) -> bool:
    if isinstance(exc, (PermissionDeniedError, NotFoundError)):
        return True
    msg_text = str(exc)
    return any(
        marker in msg_text
        for marker in (
            "model_not_found",
            "does not have access to model",
            "Error code: 503",
            "Error code: 429",
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
            "high demand",
            "overloaded",
            "timed out",
        )
    )


async def ensure_mcp_connected() -> bool:
    """Connect the shared Exa MCP server once across concurrent sessions."""
    global _mcp_connected
    if _mcp_connected:
        return True
    async with _mcp_connect_lock:
        if not _mcp_connected:
            try:
                await asyncio.wait_for(exa_search_mcp.connect(), timeout=6)
                _mcp_connected = True
            except Exception as exc:
                print(f"Failed to connect to Exa MCP server: {exc}", flush=True)
                return False
    return True


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or str(uuid.uuid4())
    session = SQLiteSession(session_id)
    cl.user_session.set("agent_session", session)
    await ensure_mcp_connected()


@cl.on_message
async def on_message(message: cl.Message):
    global _active_model_index
    session = cl.user_session.get("agent_session")
    if session is None:
        session = SQLiteSession(cl.user_session.get("id") or str(uuid.uuid4()))
        cl.user_session.set("agent_session", session)

    mcp_ready = await ensure_mcp_connected()
    nutrition_agent.mcp_servers = [exa_search_mcp] if mcp_ready else []

    models_to_try = CANDIDATE_MODELS[_active_model_index:] or [
        os.environ.get("OPENAI_DEFAULT_MODEL", "gpt-4.1-mini")
    ]

    last_model_error = None
    for offset, model_name in enumerate(models_to_try):
        set_all_agents_model(model_name)
        msg = cl.Message(content="")
        streamed_any_token = False

        try:
            print(f"[chat] Running model {model_name} (mcp_ready={mcp_ready})", flush=True)
            result = Runner.run_streamed(
                nutrition_agent,
                message.content,
                session=session,
            )

            async for event in result.stream_events():
                # Stream final message text to screen
                if event.type == "raw_response_event":
                    data = event.data
                    delta_text = None
                    if isinstance(data, ResponseTextDeltaEvent):
                        delta_text = data.delta
                    elif (
                        getattr(data, "type", None) == "response.output_text.delta"
                        and isinstance(getattr(data, "delta", None), str)
                    ):
                        delta_text = data.delta

                    if delta_text:
                        streamed_any_token = True
                        await msg.stream_token(token=delta_text)
                        print(delta_text, end="", flush=True)
                    elif (
                        hasattr(data, "item")
                        and hasattr(data.item, "type")
                        and data.item.type == "function_call"
                        and len(data.item.arguments) > 0
                    ):
                        with cl.Step(name=f"{data.item.name}", type="tool") as step:
                            step.input = data.item.arguments
                            print(
                                f"\nTool call: {data.item.name} with args: {data.item.arguments}",
                                flush=True,
                            )

            if streamed_any_token:
                await msg.update()
            elif getattr(result, "final_output", None):
                await cl.Message(content=str(result.final_output)).send()
            else:
                await cl.Message(
                    content="No output was returned by the model. Please try again."
                ).send()

            _active_model_index = min(
                _active_model_index + offset, max(len(CANDIDATE_MODELS) - 1, 0)
            )
            return
        except InputGuardrailTripwireTriggered:
            await cl.Message(
                content="I can only answer questions about food and nutrition. Try asking about a meal or ingredient!"
            ).send()
            return
        except Exception as exc:
            if not streamed_any_token and "INVALID_ARGUMENT" in str(exc):
                print(
                    f"Streaming hit INVALID_ARGUMENT on {model_name}; retrying non-streamed Runner.run...",
                    flush=True,
                )
                try:
                    run_result = await Runner.run(
                        nutrition_agent,
                        message.content,
                        session=session,
                    )
                    output_text = getattr(run_result, "final_output", None)
                    if output_text:
                        await cl.Message(content=str(output_text)).send()
                        _active_model_index = min(
                            _active_model_index + offset,
                            max(len(CANDIDATE_MODELS) - 1, 0),
                        )
                        return
                except InputGuardrailTripwireTriggered:
                    await cl.Message(
                        content="I can only answer questions about food and nutrition. Try asking about a meal or ingredient!"
                    ).send()
                    return
                except Exception as retry_exc:
                    exc = retry_exc

            if _is_model_access_error(exc):
                last_model_error = exc
                print(
                    f"Model {model_name} unavailable ({exc}); trying fallback...",
                    flush=True,
                )
                if streamed_any_token:
                    await msg.update()
                    return
                continue
            print(f"Error while running agent: {exc}", flush=True)
            await cl.Message(
                content=f"Something went wrong while running the agent: {exc}"
            ).send()
            return

    await cl.Message(
        content=f"No accessible OpenAI model was found for your API key. Last error: {last_model_error}"
    ).send()


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )
    else:
        return None
