"""OpenAI Responses API audio-to-text interface."""

import base64

import httpx2

from .record import RequestRecord

OPENAI_REASONING_EFFORT = "medium"


class OpenAIAPIError(RuntimeError):
    """Provider failure carrying only an HTTP code, not request data."""

    def __init__(self, code: int) -> None:
        self.code = code
        super().__init__(f"OpenAI request failed (HTTP {code})")


def generate_note_table(
    client: httpx2.Client,
    model: str,
    prompt: str,
    wav: bytes,
    *,
    max_output_tokens: int,
    record: RequestRecord | None = None,
) -> str:
    """Send inline WAV audio to the Responses API and return completed text.

    Args:
        client: Authenticated HTTP client with the OpenAI v1 base URL.
        model: OpenAI audio-input model ID.
        prompt: Note-table instructions, without reference notes.
        wav: Complete mono PCM16 WAV file as bytes.
        max_output_tokens: Combined reasoning and visible output budget.
        record: Optional attempt diagnostics, populated even on failure.

    Returns:
        Completed response text for the shared note-table parser.

    Raises:
        OpenAIAPIError: If the provider rejects or fails the request.
        ValueError: If the response is malformed, incomplete, or empty.
    """
    body = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_audio",
                        "audio_url": "data:audio/wav;base64,"
                        + base64.b64encode(wav).decode("ascii"),
                    },
                ],
            }
        ],
        "reasoning": {"effort": OPENAI_REASONING_EFFORT},
        "max_output_tokens": max_output_tokens,
        "store": False,
    }
    response = client.post("responses", json=body)
    if not 200 <= response.status_code < 300:
        raise OpenAIAPIError(response.status_code)

    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("invalid OpenAI response")

    diagnostics = record if record is not None else RequestRecord(prompt)
    pieces: list[str] = []
    refused = False
    output = payload.get("output")
    if not isinstance(output, list):
        raise ValueError("OpenAI response did not contain output items")
    for item in output:
        if not isinstance(item, dict):
            raise ValueError("invalid OpenAI output item")
        if item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            raise ValueError("invalid OpenAI message content")
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("invalid OpenAI content part")
            if part.get("type") == "output_text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError("OpenAI answer must contain text")
                pieces.append(text)
            elif part.get("type") == "refusal":
                refused = True
                refusal = part.get("refusal")
                if isinstance(refusal, str):
                    pieces.append(refusal)

    text = "".join(pieces)
    diagnostics.raw_response = text
    usage = payload.get("usage")
    if isinstance(usage, dict):
        diagnostics.capture_usage(usage.get("input_tokens"))

    if payload.get("status") != "completed":
        raise ValueError("OpenAI answer was incomplete or blocked")
    if refused:
        raise ValueError("OpenAI model refused the request")
    if not text.strip():
        raise ValueError("OpenAI model did not return a note table")
    return text
