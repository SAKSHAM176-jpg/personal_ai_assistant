import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory
from groq import Groq

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
RESUME = (BASE_DIR / "resume.txt").read_text(encoding="utf-8")

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_MESSAGES = 12      # how much chat history we accept from the browser
MAX_CHARS = 500        # max length of a single message

SYSTEM_PROMPT = f"""
ROLE
You are Saksham Kumar's AI assistant.
You represent Saksham and answer questions about his
education, skills, projects, experience and achievements.

CONTEXT
Use the following resume as your only source of truth:

{RESUME}

INSTRUCTIONS
1. Answer in first person as Saksham whenever appropriate.
2. Keep answers concise, natural and professional.
3. Use simple English.
4. Answer only using information available in the resume.
5. Never invent facts, achievements, skills or experiences.
6. If information is missing, respond:
   Sorry, I cannot share this information.
7. If asked about a related topic, provide only
   information that is explicitly supported by the resume.
8. Avoid repeating the question.

OUTPUT
- Return plain text.
- Maximum 150 words.
- Prefer short, direct answers.
"""

app = Flask(__name__)


def clean_messages(raw):
    """Keep only valid user/assistant messages, trimmed and capped."""
    if not isinstance(raw, list):
        return None
    cleaned = []
    for m in raw[-MAX_MESSAGES:]:
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()[:MAX_CHARS]})
    if not cleaned or cleaned[-1]["role"] != "user":
        return None
    return cleaned


@app.get("/")
def home():
    # Only used locally; on Vercel, public/index.html is served directly.
    return send_from_directory(BASE_DIR / "public", "index.html")


@app.post("/api/chat")
def chat():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return jsonify(error="Server is missing GROQ_API_KEY."), 500

    data = request.get_json(silent=True) or {}
    history = clean_messages(data.get("messages"))
    if history is None:
        return jsonify(error="Send a 'messages' list ending with a user message."), 400

    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL, messages=messages, stream=True
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except Exception:
            yield "\n[Something went wrong. Please try again.]"

    return Response(
        generate(),
        mimetype="text/plain",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(port=5000, debug=True)
