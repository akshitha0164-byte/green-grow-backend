
import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq

app = Flask(__name__)
CORS(app)

MODEL = "llama-3.3-70b-versatile"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_crop_data():
    possible_files = [
        os.path.join(BASE_DIR, "crops_data.json"),
        os.path.join(BASE_DIR, "Crops._data.json")
    ]

    for file_path in possible_files:
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    return json.load(file)
            except Exception as error:
                print("Crop data loading error:", str(error))
                return {}

    print("Crop data file not found.")
    return {}


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "app": "Green Grow AI",
        "message": "Green Grow Backend is running!"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "Green Grow Backend"
    })


@app.route("/crops", methods=["GET"])
def get_crops():
    return jsonify({
        "status": "success",
        "crops": load_crop_data()
    })


@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "status": "error",
            "message": "Please send valid JSON."
        }), 400

    message = str(data.get("message", "")).strip()

    if not message:
        return jsonify({
            "status": "error",
            "message": "Please enter your question."
        }), 400

    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        return jsonify({
            "status": "error",
            "message": "AI service is not configured. Check GROQ_API_KEY in Render."
        }), 503

    try:
        client = Groq(api_key=api_key)

        crop_data = load_crop_data()

        system_prompt = f"""
You are Green Grow AI, a helpful farming assistant.

Your purpose:
1. Help farmers with crop cultivation.
2. Explain soil preparation and irrigation.
3. Give general information about pests and plant diseases.
4. Help with paddy, cotton, maize and chilli farming.
5. Answer in the same language used by the farmer.
6. Support Telugu and English.
7. Use simple words and practical explanations.
8. Use the crop information below when relevant.
9. Never invent government scheme eligibility or payment status.
10. For serious crop disease problems, recommend consulting a local
agriculture officer or qualified expert.

Available crop information:
{json.dumps(crop_data, ensure_ascii=False)}
"""

        completion = client.chat.completions.create(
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
            max_tokens=800
        )

        answer = completion.choices[0].message.content

        if not answer:
            raise Exception("AI returned an empty answer.")

        return jsonify({
            "status": "success",
            "response": answer,
            "reply": answer,
            "answer": answer
        }), 200

    except Exception as error:
        print("Groq AI error:", str(error))

        return jsonify({
            "status": "error",
            "message": "AI service could not generate an answer. Please check the backend logs."
        }), 502


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
