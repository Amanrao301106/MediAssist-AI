"""Provider adapter for local Ollama and hosted Gemini generation.

Local default: Ollama + llama3:latest.
Cloud setting: AI_PROVIDER='gemini' with GEMINI_API_KEY in Streamlit secrets.
"""

from __future__ import annotations

import os
from typing import Any


class AIProviderError(RuntimeError):
    """Raised when the selected language-model provider cannot respond."""


def _read_secret(name: str, default: str | None = None) -> str | None:
    """Read a Streamlit secret when available, then fall back to environment."""
    value: Any = None
    try:
        import streamlit as st
        value = st.secrets.get(name)
    except Exception:
        value = None

    if value is None or str(value).strip() == "":
        value = os.getenv(name, default)

    return str(value).strip() if value is not None else default


def get_ai_settings() -> dict[str, str]:
    """Return sanitized provider settings without exposing the API key."""
    provider = (_read_secret("AI_PROVIDER", "ollama") or "ollama").lower()

    if provider not in {"ollama", "gemini"}:
        raise AIProviderError(
            "AI_PROVIDER must be either 'ollama' or 'gemini'."
        )

    if provider == "ollama":
        return {
            "provider": "ollama",
            "model": _read_secret("OLLAMA_MODEL", "llama3:latest") or "llama3:latest",
            "label": "Llama 3 · Local Ollama",
            "privacy_mode": "local",
        }

    api_key = _read_secret("GEMINI_API_KEY")
    if not api_key:
        raise AIProviderError(
            "Cloud AI is selected, but GEMINI_API_KEY is missing. "
            "Add it under Streamlit app Secrets."
        )

    return {
        "provider": "gemini",
        "model": _read_secret("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite",
        "api_key": api_key,
        "label": _read_secret("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite",
        "privacy_mode": "cloud",
    }


def generate_answer(
    system_instruction: str,
    user_prompt: str,
    settings: dict[str, str] | None = None,
) -> str:
    """Generate a response using the configured local or cloud provider."""
    settings = settings or get_ai_settings()
    provider = settings["provider"]

    try:
        if provider == "ollama":
            import ollama

            result = ollama.chat(
                model=settings["model"],
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": 0.1},
            )
            answer = result.get("message", {}).get("content", "")

        elif provider == "gemini":
            from google import genai

            client = genai.Client(api_key=settings["api_key"])
            interaction = client.interactions.create(
                model=settings["model"],
                system_instruction=system_instruction,
                input=user_prompt,
                generation_config={"max_output_tokens": 1200},
            )
            answer = interaction.output_text or ""

        else:  # Defensive guard; settings validation should prevent this.
            raise AIProviderError(f"Unsupported AI provider: {provider}")

    except AIProviderError:
        raise
    except Exception as exc:
        raise AIProviderError(
            f"The {provider} provider could not generate a response: {exc}"
        ) from exc

    answer = str(answer).strip()
    if not answer:
        raise AIProviderError(
            f"The {provider} provider returned an empty response. Please try again."
        )
    return answer
