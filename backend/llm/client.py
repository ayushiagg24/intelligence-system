"""Thin Groq wrapper. Keep all provider-specific code here."""
from dotenv import load_dotenv
load_dotenv()
import os
from functools import lru_cache

from groq import Groq

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


@lru_cache(maxsize=1)
def _client() -> Groq:
    return Groq(api_key=os.environ["GROQ_API_KEY"], timeout=20.0, max_retries=2)


def chat(system: str, user: str, temperature: float = 0.0, max_tokens: int = 1500) -> str:
    resp = _client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()
