import asyncio
import os
import uuid

import chainlit as cl
import dotenv
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent

dotenv.load_dotenv()

_mcp_connect_lock = asyncio.Lock()
_mcp_connected = False


async def ensure_mcp_connected():
    """Connect the shared Exa MCP server once across concurrent sessions."""
    global _mcp_connected
    if _mcp_connected:
        return
    async with _mcp_connect_lock:
        if not _mcp_connected:
            await exa_search_mcp.connect()
            _mcp_connected = True


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or str(uuid.uuid4())
    session = SQLiteSession(session_id)
    cl.user_session.set("agent_session", session)
    try:
        await ensure_mcp_connected()
    except Exception as exc:
        print(f"Failed to connect to Exa MCP server: {exc}", flush=True)


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")

    msg = cl.Message(content="")
    try:
        await ensure_mcp_connected()
        result = Runner.run_streamed(
            nutrition_agent,
            message.content,
            session=session,
        )

        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments
                    print(
                        f"\nTool call: {event.data.item.name} with args: {event.data.item.arguments}"
                    )

        await msg.update()
    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="I can only answer questions about food and nutrition. Try asking about a meal or ingredient!"
        ).send()
    except Exception as exc:
        print(f"Error while running agent: {exc}", flush=True)
        await cl.Message(
            content=f"Something went wrong while running the agent: {exc}"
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
