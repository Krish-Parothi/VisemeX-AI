"""Optional LLM post-processing pass to polish raw lip-read transcripts."""

import json
import urllib.request


def polish_transcript_with_llm(
    transcript: str,
    *,
    api_url: str | None,
    api_key: str | None,
    model: str,
    timeout_seconds: float = 10.0,
) -> str | None:
    """Optionally clean up homophene mistakes via an OpenAI-compatible chat endpoint."""
    if not transcript.strip() or not api_url or not api_key:
        return None

    endpoint = api_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Fix minor phonetic/viseme lip-reading errors in the given English "
                    "sentence while preserving meaning and word count as closely as "
                    "possible. Return only the corrected sentence."
                ),
            },
            {"role": "user", "content": transcript},
        ],
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        cleaned = str(content).strip()
        return cleaned or None
    except Exception:
        return None
