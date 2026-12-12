
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq

app = Flask(__name__)
CORS(app)

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

SYSTEM_PROMPT = """
You are Green Grow AI, a helpful agricultural assistant.

Your purpose is to help farmers with:
1. Paddy cultivation
2. Cotton cultivation
3. Maize cultivation
4. Chilli cultivation
5. Crop diseases and prevention
6. Soil health
7. Irrigation methods
8. Fertilizers and nutrients
9. Sustainable farming
10. General farming questions

Instructions:
- Reply in Telugu if the user asks in Telugu.
- Reply in English if the user asks in English.
- Keep answers simple and easy to understand.
- Give practical, step-by-step farming guidance.
- Never invent government schemes, subsidies or prices.
- For uncertain crop disease identification,
  recommend consulting a local agricultural expert.
- Be polite, clear and helpful.
"""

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


@app.route("/chat", methods=["POST"])
def chat():

    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Please send valid JSON"
            }), 400

        message = data.get("message", "")

        if not isinstance(message, str):
            return jsonify({
                "error": "Message must be text"
            }), 400

        message = message.strip()

        if not message:
            return jsonify({
                "error": "Message cannot be empty"
            }), 400

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            return jsonify({
                "error": "Groq API key is not configured"
            }), 500

        client = Groq(api_key=api_key)

        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            temperature=0.5,
            max_completion_tokens=800
        )

        answer = completion.choices[0].message.content

        if not answer:
            return jsonify({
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
    app.run(
        host="0.0.0.0",
        port=port
    )
