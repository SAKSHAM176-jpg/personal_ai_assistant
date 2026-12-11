
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory
from groq import Groq

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables locally
load_dotenv(BASE_DIR / ".env")

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

MAX_MESSAGES = 12
MAX_CHARS = 500

app = Flask(__name__)

# Limit incoming request size to 32 KB
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024


# --------------------------------------------------
# 2. LOAD RESUME
# --------------------------------------------------

RESUME_PATH = BASE_DIR / "resume.txt"

if not RESUME_PATH.exists():
    raise FileNotFoundError(
        "resume.txt not found in project root."
    )

RESUME = RESUME_PATH.read_text(encoding="utf-8")


# --------------------------------------------------
# 3. SYSTEM PROMPT
# --------------------------------------------------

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
7. For related questions, provide only information
   explicitly supported by the resume.
8. Avoid repeating the question.

OUTPUT
- Return plain text.
- Maximum 150 words.
- Prefer short, direct answers.
"""


# --------------------------------------------------
# 4. VALIDATE CHAT HISTORY
# --------------------------------------------------

def clean_messages(raw):
    """
    Validate and clean conversation history.
    Only accepts alternating user/assistant messages.
    """

    if not isinstance(raw, list) or not raw:
        return None

    # Validate every message before trimming
    for message in raw:
        if not isinstance(message, dict):
            return None

        role = message.get("role")
        content = message.get("content")

        if role not in ("user", "assistant"):
            return None

        if not isinstance(content, str):
            return None

        if not content.strip():
            return None

        if len(content) > MAX_CHARS:
            return None

    # Keep only the latest messages
    cleaned = raw[-MAX_MESSAGES:]

    # Ensure history begins with a user message
    if cleaned[0]["role"] == "assistant":
        cleaned = cleaned[1:]

    # Check alternating roles
    for i, message in enumerate(cleaned):
        expected_role = (
            "user" if i % 2 == 0 else "assistant"
        )

        if message["role"] != expected_role:
            return None

    # Last message must be from user
    if not cleaned or cleaned[-1]["role"] != "user":
        return None

    return [
        {
            "role": message["role"],
            "content": message["content"].strip()
        }
        for message in cleaned
    ]


# --------------------------------------------------
# 5. HOME ROUTE
# --------------------------------------------------

@app.get("/")
def home():
    """
    Serve frontend locally.
    On Vercel, public/index.html is served statically.
    """

    return send_from_directory(
        BASE_DIR / "public",
        "index.html"
    )


# --------------------------------------------------
# 6. CHAT API
# --------------------------------------------------

@app.post("/api/chat")
def chat():

    # Check API key
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        app.logger.error("GROQ_API_KEY is missing.")

        return jsonify({
            "error": "Server is missing GROQ_API_KEY."
        }), 500

    # Validate request JSON
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Invalid JSON request."
        }), 400

    # Validate conversation history
    history = clean_messages(data.get("messages"))

    if history is None:
        return jsonify({
            "error": "Invalid conversation history."
        }), 400

    # Prepare Groq client
    client = Groq(api_key=api_key)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ] + history

    # --------------------------------------------------
    # 7. GROQ STREAMING RESPONSE
    # --------------------------------------------------

    try:

        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True
        )

    except Exception:
        app.logger.exception("Groq API request failed.")

        return jsonify({
            "error": "AI service is temporarily unavailable."
        }), 502

    def generate():

        try:

            for chunk in stream:

                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content

                if content:
                    yield content

        except Exception:
            app.logger.exception(
                "Error occurred during response streaming."
            )

            yield "\n[Something went wrong. Please try again.]"

    return Response(
        generate(),
        mimetype="text/plain",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no"
        }
    )


# --------------------------------------------------
# 8. LOCAL DEVELOPMENT
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
