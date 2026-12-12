#!/bin/bash
# Run from this folder so `nutrition_agent` / `groq_config` imports and .chainlit config resolve.
cd "$(dirname "$0")"
exec chainlit run agentic_chatbot.py --host 0.0.0.0 --port "${PORT:-10000}" --headless
