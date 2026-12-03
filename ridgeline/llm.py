"""Thin wrapper around Gemini. Key and model come from .env (GEMINI_API_KEY, GEMINI_MODEL)."""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel


def generate(contents: list, schema: type[BaseModel] | None = None) -> str:
    """Call Gemini at temperature 0. With a schema, the response is JSON matching it."""
    load_dotenv()
    api_key, model = os.getenv("GEMINI_API_KEY"), os.getenv("GEMINI_MODEL")
    if not api_key or not model:
        raise RuntimeError("GEMINI_API_KEY and GEMINI_MODEL must be set in .env")

    config = types.GenerateContentConfig(temperature=0)
    if schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = schema.model_json_schema()

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=contents, config=config)
    return response.text or ""
