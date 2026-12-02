"""Qwen2.5-Omni client for an OpenAI-compatible vLLM endpoint."""

import base64
import json
from copy import deepcopy

from openai import AsyncOpenAI

from audio_fc.data import audio_bytes
from audio_fc.interaction import _Call

from .._openai import decode_tool_calls

MODEL = "Qwen/Qwen2.5-Omni-3B"
SETTINGS = {
    "temperature": 0.0,
    "max_tokens": 2048,
    "extra_body": {"skip_special_tokens": True},
}
SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating "
    "text and speech."
)
TOOLS = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n{tools}\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>'
)


def render_messages(messages, tools):
    if not messages or not tools:
        raise ValueError("Qwen function calling requires turns and tool schemas.")
    rendered = []
    for message in deepcopy(messages):
        if isinstance(message["content"], list):
            message["content"] = [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": base64.b64encode(audio_bytes(item["audio"])).decode(),
                        "format": "wav",
                    },
                }
                if item["type"] == "audio"
                else item
                for item in message["content"]
            ]
        for call in message.pop("tool_calls", []):
            function = call["function"]
            text = json.dumps(
                {"name": function["name"], "arguments": function["arguments"]},
                ensure_ascii=False,
            )
            prefix = f"{message['content']}\n" if message["content"] else ""
            message["content"] = f"{prefix}<tool_call>\n{text}\n</tool_call>"
        if message["role"] == "tool":
            message["role"] = "user"
            message.pop("tool_call_id", None)
            message["content"] = f"<tool_response>\n{message['content']}\n</tool_response>"
            if rendered[-1]["role"] == "user" and isinstance(rendered[-1]["content"], str):
                rendered[-1]["content"] += "\n" + message["content"]
                continue
        rendered.append(message)
    rendered[0]["content"] = (
        SYSTEM
        + "\n\n"
        + rendered[0]["content"]
        + "\n\n"
        + TOOLS.format(tools="\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools))
    )
    return rendered


def parse_output(choice, model):
    metadata = {
        "finish_reason": choice.finish_reason,
        "model": model,
        "generation_settings": SETTINGS,
    }
    output = {
        "calls": decode_tool_calls(choice.message, metadata),
        "response_text": choice.message.content,
        "generation_meta": metadata,
    }
    text = choice.message.content or ""
    if "<tool_call>" not in text:
        return output
    calls = []
    try:
        for chunk in text.split("<tool_call>")[1:]:
            if chunk.strip():
                call = json.loads(chunk.split("</tool_call>", 1)[0])
                calls.append(_Call(name=call["name"], arguments=call["arguments"]).model_dump())
    except (KeyError, TypeError, ValueError):
        calls = []
    if not calls:
        metadata["invalid_tool_calls"] = [{"raw": text}]
        return output
    return {**output, "calls": calls, "response_text": text.split("<tool_call>", 1)[0] or None}


client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=1800)


async def call(messages: list[dict], tools: list[dict], *, model_id: str = MODEL) -> dict:
    """Generate one response with the model's tool-message format."""
    response = await client.chat.completions.create(
        model=model_id,
        messages=render_messages(messages, tools),
        **SETTINGS,
    )
    return parse_output(response.choices[0], response.model)


async def close() -> None:
    await client.close()
