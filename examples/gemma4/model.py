"""Gemma 4 AudioFC requests to the local vLLM server."""

import base64
import json
from io import BytesIO

import soundfile

from audio_fc.data import audio_bytes

from .._openai import decode_tool_calls, encode_tool_calls

MAX_AUDIO_SECONDS = 30
MAX_MODEL_LEN = 32_768
SETTINGS = {
    "max_tokens": 2048,
    "temperature": 1.0,
    "top_p": 0.95,
    "extra_body": {
        "top_k": 64,
        "stop_token_ids": [1, 106, 50],
        "chat_template_kwargs": {"enable_thinking": False},
    },
}


def schema_constraints(schema):
    """Keep constraints omitted by the pinned chat template visible."""
    template_fields = {"type", "description", "required", "nullable", "enum", "properties", "items"}
    hints = {key: value for key, value in schema.items() if key not in template_fields}
    if "enum" in schema and schema.get("type") != "string":
        hints["enum"] = schema["enum"]
    for name, child in schema.get("properties", {}).items():
        if hint := schema_constraints(child):
            hints.setdefault("properties", {})[name] = hint
    if isinstance(items := schema.get("items"), dict) and (properties := schema_constraints(items).get("properties")):
        hints["items"] = {"properties": properties}
    return hints


def parse_output(response):
    choice = response.choices[0]
    finish = choice.finish_reason
    if response.usage and (
        response.usage.completion_tokens >= SETTINGS["max_tokens"] or response.usage.total_tokens >= MAX_MODEL_LEN
    ):
        finish = "length"
    metadata = {"finish_reason": finish, "model": response.model, "generation_settings": SETTINGS}
    calls = decode_tool_calls(choice.message, metadata)
    return {"calls": calls, "response_text": choice.message.content, "generation_meta": metadata}


async def call(messages, tools, *, client, model):
    rendered = []
    for source in messages:
        message = source.copy()
        if isinstance(message["content"], list):
            content = []
            for part in message["content"]:
                if part["type"] != "audio":
                    content.append(part)
                    continue
                audio = audio_bytes(part["audio"])
                duration = soundfile.info(BytesIO(audio)).duration
                if duration > MAX_AUDIO_SECONDS:
                    reason = f"Audio exceeds {MAX_AUDIO_SECONDS}s ({duration:.1f}s)."
                    return {"generation_meta": {"input_error": reason}}
                content.append(
                    {"type": "input_audio", "input_audio": {"data": base64.b64encode(audio).decode(), "format": "wav"}}
                )
            message["content"] = content
        if tool_calls := message.get("tool_calls"):
            message["tool_calls"] = encode_tool_calls(tool_calls)
            if message["content"]:
                rendered.append({"role": "assistant", "content": message["content"]})
            message["content"] = None
        rendered.append(message)
    rendered[0]["content"] = "You are a helpful assistant.\n\n" + rendered[0]["content"]

    offered = []
    for tool in tools:
        function = tool["function"].copy()
        if hints := schema_constraints(function["parameters"]):
            function["description"] += "\nAdditional parameter constraints: " + json.dumps(hints)
        offered.append({**tool, "function": function})
    response = await client.chat.completions.create(
        model=model, messages=rendered, tools=offered, tool_choice="auto", **SETTINGS
    )
    return parse_output(response)
