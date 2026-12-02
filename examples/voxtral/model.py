"""Voxtral Mini AudioFC requests to the local vLLM server."""

import base64
from io import BytesIO

import soundfile

from audio_fc.data import audio_bytes

from .._openai import decode_tool_calls, encode_tool_calls

MODEL = "mistralai/Voxtral-Mini-3B-2507"
MAX_MODEL_LEN = 32_768
SETTINGS = {"temperature": 0.2, "top_p": 0.95, "max_tokens": 2048}
SYSTEM = "You are a helpful assistant. Use the available tools when appropriate."


def audio_content(audio):
    data = audio_bytes(audio)
    info = soundfile.info(BytesIO(data))
    audio_format = info.format.lower()
    if info.channels > 1:
        waveform, rate = soundfile.read(BytesIO(data), dtype="float32", always_2d=True)
        mono = BytesIO()
        soundfile.write(mono, waveform.mean(axis=1), rate, format="WAV")
        data, audio_format = mono.getvalue(), "wav"
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode("ascii"), "format": audio_format}}


def render_messages(messages):
    rendered = []
    for source in messages:
        message = source.copy()
        if message["role"] == "system":
            # Voxtral rejects system messages with audio and merges adjacent user messages.
            message.update(role="user", content=f"{SYSTEM}\n\n{message['content']}")
        if isinstance(message["content"], list):
            message["content"] = [
                audio_content(part["audio"]) if part["type"] == "audio" else part for part in message["content"]
            ]
        if tool_calls := message.get("tool_calls"):
            message["content"] = message["content"] or None
            message["tool_calls"] = encode_tool_calls(tool_calls)
        rendered.append(message)
    return rendered


def parse_output(response):
    choice = response.choices[0]
    finish = choice.finish_reason
    if response.usage and (
        response.usage.completion_tokens >= SETTINGS["max_tokens"] or response.usage.total_tokens >= MAX_MODEL_LEN
    ):
        finish = "length"
    metadata = {"finish_reason": finish, "model": response.model, "generation_settings": SETTINGS}
    calls = decode_tool_calls(choice.message, metadata)
    reply = choice.message.content
    if not calls and "[TOOL_CALLS]" in (reply or ""):
        metadata["invalid_tool_calls"] = [{"raw": reply}]
    return {"calls": calls, "response_text": reply, "generation_meta": metadata}


async def call(messages, tools, *, client):
    response = await client.chat.completions.create(
        model=MODEL, messages=render_messages(messages), tools=tools, tool_choice="auto", **SETTINGS
    )
    return parse_output(response)
