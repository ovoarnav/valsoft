from __future__ import annotations

import os
import time
from typing import Any

import requests


def _clean_env(value: str | None, name: str) -> str:
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    cleaned = value.strip()
    cleaned = cleaned.strip('"').strip("'").strip("“").strip("”").strip("‘").strip("’")
    if not cleaned:
        raise RuntimeError(f"Environment variable {name} is empty after cleaning")
    return cleaned


def predict_failure_remote(note_text: str) -> dict[str, Any]:
    hf_endpoint_url = _clean_env(os.environ.get("HF_ENDPOINT_URL"), "HF_ENDPOINT_URL")
    hf_token = _clean_env(os.environ.get("HF_TOKEN"), "HF_TOKEN")

    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
        "X-Scale-Up-Timeout": "600",
    }

    payload = {"inputs": note_text}

    last_response = None
    for attempt in range(3):
        response = requests.post(
            hf_endpoint_url,
            headers=headers,
            json=payload,
            timeout=120,
        )
        last_response = response

        if response.status_code != 503:
            response.raise_for_status()
            return response.json()

        print(f"[WARN] HF endpoint returned 503 on attempt {attempt + 1}. Retrying...")
        print("Response text:", response.text)
        time.sleep(5)

    assert last_response is not None
    last_response.raise_for_status()
    return last_response.json()