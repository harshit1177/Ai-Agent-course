import os

import chainlit as cl
import dotenv
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

dotenv.load_dotenv()

import groq_config  # noqa: E402,F401  (configures the Agents SDK to use Groq)
from nutrition_agent import exa_search_mcp, nutrition_agent  # noqa: E402

_exa_connected = False
nutrition_agent_offline = nutrition_agent.clone(mcp_servers=[])


async def ensure_exa_connected():
    """Connect the shared Exa MCP server once; keep the app usable if Exa is down."""
    global _exa_connected
    if _exa_connected:
        return
    try:
        await exa_search_mcp.connect()
        _exa_connected = True
    except Exception as e:  # noqa: BLE001
        print(f"Could not connect to Exa MCP: {e}")


@cl.on_chat_start
async def on_chat_start():
    # One conversation history per browser chat session
    session = SQLiteSession(cl.context.session.id)
    cl.user_session.set("agent_session", session)
    await ensure_exa_connected()


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")
    await ensure_exa_connected()

    msg = cl.Message(content="")
    streamed = False
    # Without Exa, drop the MCP server so the agent still answers from the calorie database
    agent = nutrition_agent if _exa_connected else nutrition_agent_offline
    try:
        result = Runner.run_streamed(
            agent,
            message.content,
            session=session,
        )

        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                streamed = True

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments
                    print(f"\nTool call: {event.data.item.name} with args: {event.data.item.arguments}")

    except InputGuardrailTripwireTriggered:
        msg.content = "Sorry, I can only help with food, nutrition and calorie questions."
    except Exception as e:  # noqa: BLE001
        print(f"Agent error: {e!r}")
        msg.content = f"Something went wrong while answering: `{e}`"

    if streamed:
        await msg.update()
    else:
        await msg.send()


# Login is enabled only when CHAINLIT_USERNAME and CHAINLIT_PASSWORD are set
# (Chainlit then also needs CHAINLIT_AUTH_SECRET).
if os.getenv("CHAINLIT_USERNAME") and os.getenv("CHAINLIT_PASSWORD"):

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
        return None
