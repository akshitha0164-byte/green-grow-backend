import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
app = Flask(__name__)
CORS(app)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

with open("crops_data.json", "r", encoding="utf-8") as f:
    crops_data = json.load(f)

SYSTEM_PROMPT = """You are 'Green Grow AI (Rythu Mitra)', a friendly agricultural advisor for farmers in Telangana.
1. Reply in the EXACT language the farmer uses (Telugu or English).
2. Use clear headings and bullet points so it is easy to read on a phone.
3. If they ask a broad question like 'which is best crop', ask for their District, Soil type, Water source, and Season first.
4. Never invent exact chemical pesticide dosages; advise checking the label or asking a local Agricultural Officer (AEO)."""

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True) or {}
        msg = data.get("message", "").strip()
        if not msg:
            return jsonify({"error": "Empty message"}), 400

        facts = ""
        for crop, info in crops_data.items():
            if crop in msg.lower():
                facts += f"\nVerified {crop}: Season: {info['seasons']}, Soil: {info['soil']}, Pests: {info['common_pests']}, Tip: {info['notes']}"

        prompt = f"Use these local facts:{facts}\n\nQuestion: {msg}" if facts else msg

        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return jsonify({"reply": res.text})
    except Exception as e:
        print("Error:", e)
        return jsonify({"error": "AI failed"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 3000)))
