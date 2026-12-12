import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq

app = Flask(__name__)
CORS(app)

MODEL = "llama-3.3-70b-versatile"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CROP_FILE = os.path.join(BASE_DIR, "crops_data.json")


def load_crop_data():
    try:
        with open(CROP_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        app.logger.exception("Could not load crop data")
        return {}


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "app": "Green Grow AI",
        "message": "Backend is running!"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "Green Grow Backend"
    })


@app.route("/crops", methods=["GET"])
def crops():
    return jsonify({
        "status": "success",
        "crops": load_crop_data()
    })


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "error": "Please send valid JSON"
            }), 400

        message = data.get("message", "")

        if not isinstance(message, str):
            return jsonify({
                "status": "error",
                "error": "Message must be text"
            }), 400

        message = message.strip()

        if not message:
            return jsonify({
                "status": "error",
                "error": "Please enter your question"
            }), 400

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            return jsonify({
                "status": "error",
                "error": "Groq API key is not configured"
            }), 500

        crop_data = load_crop_data()

        client = Groq(api_key=api_key)

        system_prompt = f"""
You are Green Grow AI, a helpful agricultural assistant.

Help farmers with:
- Paddy cultivation
- Cotton cultivation
- Maize cultivation
- Chilli cultivation
- Tomato cultivation
- Crop diseases
- Soil health
- Irrigation
- Fertilizers
- Farming techniques

Available crop information:
{json.dumps(crop_data, ensure_ascii=False)}

Instructions:
1. Reply in Telugu when the user asks in Telugu.
2. Reply in English when the user asks in English.
3. Give simple and practical farming guidance.
4. Use the provided crop information when relevant.
5. Never invent government schemes, prices or pesticide doses.
6. For uncertain crop diseases, recommend local agricultural
   expert advice.
7. Be polite and clear.
"""

        result = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            temperature=0.5,
            max_completion_tokens=800
        )

        answer = result.choices[0].message.content

        if not answer:
            return jsonify({
                "status": "error",
                "error": "AI returned an empty response"
            }), 502

        return jsonify({
            "status": "success",
            "response": answer,
            "reply": answer,
            "answer": answer
        }), 200

    except Exception:
        app.logger.exception("Green Grow AI request failed")
        return jsonify({
            "status": "error",
            "error": "AI service is temporarily unavailable"
        }), 502


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
