#!/usr/bin/env python3
"""
Flask Backend for Business Analysis API

Setup:
1. pip install -r requirements.txt
2. Set OPENAI_API_KEY env var (https://platform.openai.com/api-keys)
3. python BusinessOpAI_app.py

Endpoints:
- POST /analyze  -> Receives JSON with business details, returns LLM analysis
- GET  /health   -> Health check
"""

import os
import logging
from flask import Flask, request, jsonify
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

app = Flask(__name__)

try:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    if not os.getenv("OPENAI_API_KEY"):
        log.warning("OPENAI_API_KEY is not set")
except Exception as exc:
    log.error(f"OpenAI init failed: {exc}")
    client = None

SYSTEM_PROMPT = (
    "You are an advanced Business Operations & Content Strategy AI Agent. "
    "Provide comprehensive, actionable recommendations tailored to the "
    "provided business context."
)

@app.route("/health")
def health():
    return jsonify(
        {
            "status": "healthy",
            "openai": client is not None,
        }
    )

@app.route("/analyze", methods=["POST"])
def analyze():
    if not client:
        return jsonify({"error": "OpenAI client not ready"}), 500

    if not request.is_json:
        return jsonify({"error": "Expect application/json"}), 400

    required = [
        "industry",
        "product",
        "target_customer",
        "current_channels",
        "tech_stack",
    ]
    data = request.get_json()
    missing = [f for f in required if not data.get(f)]
    if missing:
        return jsonify({"error": f"Missing: {', '.join(missing)}"}), 400

    # Build LLM prompt
    user_prompt = (
        f"Business Snapshot:\n"
        f"Industry: {data['industry']}\n"
        f"Product: {data['product']}\n"
        f"Target Customer: {data['target_customer']}\n"
        f"Channels: {data['current_channels']}\n"
        f"Tech Stack: {data['tech_stack']}\n\n"
        f"Provide 3 strategic recommendations, 2 content ideas, 1 automation suggestion, "
        f"and a 2‑week rollout plan."
    )

    log.info("Calling OpenAI for analysis")
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1500,
            temperature=0.7,
        )
    except Exception as exc:
        log.error(f"OpenAI error: {exc}")
        return jsonify({"error": str(exc)}), 500

    analysis = response.choices[0].message.content.strip()
    log.info("Analysis completed")
    return jsonify({"analysis": analysis, "status": "success"}), 200

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    log.info(f"Starting server on port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
