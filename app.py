
import os
import json
import logging
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq

# ==========================================
# GREEN GROW BACKEND
# ==========================================

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("green-grow")

MODEL = "openai/gpt-oss-120b"

BASE_DIR = Path(__file__).resolve().parent
CROP_FILE = BASE_DIR / "crops_data.json"


# ==========================================
# LOAD CROP DATA
# ==========================================

def load_crop_data():
    if not CROP_FILE.exists():
        logger.warning("crops_data.json not found")
        return {}

    try:
        with open(CROP_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):
        logger.exception("Unable to load crop data")
        return {}


# ==========================================
# GROQ AI CLIENT
# ==========================================

def get_ai_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing")

    return Groq(
        api_key=api_key,
        timeout=60.0,
        max_retries=2
    )


# ==========================================
# AI INSTRUCTIONS
# ==========================================

def create_system_prompt():
    crop_data = load_crop_data()

    return f"""
You are Green Grow AI, a helpful agricultural assistant.

Your goal is to provide useful and accurate farming guidance.

LANGUAGE:
- Understand Telugu and English.
- Reply in the same language as the user.
- Use simple and understandable language.

SUPPORTED CROPS:
- Paddy
- Cotton
- Maize
- Chilli
- Tomato

FEATURES:
- Crop cultivation guidance.
- Soil preparation information.
- Irrigation guidance.
- Fertilizer education.
- Pest awareness.
- Plant disease awareness.
- General farming questions.

RULES:
- Give clear and practical answers.
- Never invent agricultural facts.
- Never invent pesticide doses.
- Do not guarantee plant disease diagnoses.
- Recommend agricultural experts for serious crop problems.
- Do not invent government scheme information.
- Be honest when you are uncertain.

CROP DATABASE:
{json.dumps(crop_data, ensure_ascii=False)}

You are Green Grow AI.
"""


# ==========================================
# HOME ROUTE
# ==========================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "service": "Green Grow Backend",
        "model": MODEL
    }), 200


# ==========================================
# HEALTH ROUTE
# ==========================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "Green Grow Backend"
    }), 200


# ==========================================
# CROP ROUTE
# ==========================================

@app.route("/crops", methods=["GET"])
@app.route("/api/crops", methods=["GET"])
def get_crops():
    return jsonify({
        "status": "success",
        "crops": load_crop_data()
    }), 200


# ==========================================
# AI CHAT ROUTE
# ==========================================

@app.route("/chat", methods=["POST"])
@app.route("/api/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "status": "error",
            "message": "Invalid JSON request"
        }), 400

    message = data.get("message")

    if not isinstance(message, str):
        message = data.get("question")

    if not isinstance(message, str) or not message.strip():
        return jsonify({
            "status": "error",
            "message": "Please enter your question"
        }), 400

    message = message.strip()

    if len(message) > 5000:
        return jsonify({
            "status": "error",
            "message": "Message is too long"
        }), 400

    try:
        client = get_ai_client()

        result = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": create_system_prompt()
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            max_completion_tokens=800
        )

        answer = result.choices[0].message.content

        if not answer:
            raise RuntimeError("AI returned an empty response")

        return jsonify({
            "status": "success",
            "response": answer,
            "reply": answer,
            "answer": answer
        }), 200

    except Exception:
        logger.exception("Green Grow AI request failed")

        return jsonify({
            "status": "error",
            "message": "Green Grow AI is temporarily unavailable"
        }), 502


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "status": "error",
        "message": "API endpoint not found"
    }), 404


@app.errorhandler(500)
def server_error(error):
    logger.exception("Internal server error")

    return jsonify({
        "status": "error",
        "message": "Internal server error"
    }), 500


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
