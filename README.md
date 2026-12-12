# 🤖 AI Agents Crash Course: Build with Python & OpenAI

## 🚦 Prerequisites

- Basic Python knowledge (functions, loops, OOP basics)
- OpenAI API key (instructions in course)
- Enthusiasm to build! 🎯

## 👨‍🏫 Your Upskilling partner & Instructors

**Certometer** - www.certometer.com
**Harshit Choudhary** - https://www.linkedin.com/in/harshit9996/

## 🚀 Deploy the multi-agent chatbot on Render (with Groq)

1. Push this repo to your GitHub, then in Render: **New → Web Service** (or **New → Blueprint** to use `render.yaml`).
2. Settings (if not using the blueprint):
   - **Build command:** `pip install -r requirements-deploy.txt -c requirements.txt`
   - **Start command:** `bash multi_agent_chatbot/run_chatbot.sh`
3. **Environment variables:**
   - `GROQ_API_KEY` = your key from console.groq.com (required)
   - `PYTHON_VERSION` = `3.13.1`
   - `ANONYMIZED_TELEMETRY` = `False`
   - `GROQ_MODEL` (optional, default `openai/gpt-oss-120b`)
   - `EXA_API_KEY` (optional – web search works without it, with lower limits)
   - Login (optional): `CHAINLIT_USERNAME`, `CHAINLIT_PASSWORD` and `CHAINLIT_AUTH_SECRET` (make one with `chainlit create-secret`)
