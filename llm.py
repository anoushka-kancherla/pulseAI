import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

def _get_api_key() -> str:
    # Local: .env file. Streamlit Cloud: secrets manager.
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            pass
    if not key:
        raise ValueError(
            "GEMINI_API_KEY not found. "
            "Add it to your .env file locally or to Streamlit Cloud secrets."
        )
    return key

_client = genai.Client(api_key=_get_api_key())


def call_llm(prompt: str) -> str:
    response = _client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text
