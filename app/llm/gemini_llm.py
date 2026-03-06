from google import genai
import os
import json
import re
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3-flash-preview"


def generate_response(prompt: str, temperature: float = 0.0, max_tokens: int = 1024):
    """
    Basic LLM call for text responses.
    """

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "temperature": temperature,
                "max_output_tokens": max_tokens
            }
        )

        if response and response.text:
            return response.text.strip()

        return ""

    except Exception as e:
        print("Gemini API error:", str(e))
        return ""


def clean_json(text: str):
    """
    Remove markdown JSON fences if Gemini returns them.
    """

    text = text.strip()

    # remove ```json ``` blocks
    text = re.sub(r"```json", "", text)
    text = re.sub(r"```", "", text)

    return text.strip()


def generate_json(prompt: str):
    """
    Force Gemini to return JSON for planning / tool selection.
    """

    prompt = f"""
You must respond ONLY with valid JSON.

{prompt}
"""

    text = generate_response(prompt)

    text = clean_json(text)

    try:
        return json.loads(text)

    except Exception:
        return {
            "error": "invalid_json",
            "raw": text
        }