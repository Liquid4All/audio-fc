"""MOSS-Audio-8B AudioFC requests to the local vLLM server."""

import base64
from io import BytesIO

import soundfile
import torch
import torchaudio

from audio_fc.data import audio_bytes

from .._openai import decode_tool_calls, encode_tool_calls

MODEL = "OpenMOSS-Team/MOSS-Audio-8B-Instruct"
SAMPLE_RATE = 16_000
AUDIO_PLACEHOLDER = "<|audio_bos|><|AUDIO|><|audio_eos|>"
SYSTEM = (
    "Respond to the user's spoken request. When a tool is appropriate and the "
    "required information is available, emit the tool call instead of "
    "describing what you would do. Use only the supplied function names "
    "and schema-conforming JSON arguments. Do not wrap tool calls in "
    "Markdown. Ask for missing information or required confirmation, or "
    "explain that no tool applies, when the conversation rules require "
    "it. Follow the tool-feedback rules and do not repeat an acknowledged "
    "call."
    "\n\nThe following examples illustrate output format only. Their "
    "function name is fictional and is not an available tool for the "
    "actual request.\n"
    "Example user: Set the lamp brightness to twenty-five percent.\n"
    "Example assistant:\n<tool_call>\n"
    '{"name":"example_set_brightness","arguments":{"percent":25}}\n'
    "</tool_call>\n"
    "Example user: Change the brightness.\n"
    "Example assistant: What brightness level would you like?\n"
    "End of examples. For the actual request, use only the supplied tools."
)
SETTINGS = {
    "max_tokens": 1024,
    "temperature": 0.0,
    "top_p": 1.0,
    "extra_body": {
        "top_k": 0,
        "repetition_penalty": 1.0,
        "use_beam_search": False,
        "skip_special_tokens": True,
        "mm_processor_kwargs": {"enable_time_marker": True},
    },
}


def audio_content(audio):
    waveform, rate = soundfile.read(BytesIO(audio_bytes(audio)), dtype="float32", always_2d=True)
    samples = torch.from_numpy(waveform.T)
    if samples.size(0) > 1:
        samples = samples.mean(dim=0, keepdim=True)
    if rate != SAMPLE_RATE:
        samples = torchaudio.functional.resample(samples, rate, SAMPLE_RATE)
    # Float WAV avoids quantizing the resampled waveform before vLLM sees it.
    wav = BytesIO()
    soundfile.write(wav, samples.squeeze(0).numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav.getvalue()).decode(), "format": "wav"}}


def render_messages(messages):
    rendered = []
    for source in messages:
        message = source.copy()
        content = message["content"]
        if isinstance(content, list):
            audios = [audio_content(part["audio"]) for part in content if part["type"] == "audio"]
            text = "\n".join(part["text"] for part in content if part["type"] == "text")
            message["content"] = [*audios, {"type": "text", "text": AUDIO_PLACEHOLDER * len(audios) + "\n" + text}]
        elif content is None:
            message["content"] = ""
        if tool_calls := message.get("tool_calls"):
            message["tool_calls"] = encode_tool_calls(tool_calls)
        rendered.append(message)
    rendered[0]["content"] = "You are a helpful assistant.\n\n" + rendered[0]["content"] + "\n\n" + SYSTEM
    return rendered


def parse_output(response):
    choice = response.choices[0]
    finish = (
        "length" if response.usage and response.usage.completion_tokens >= SETTINGS["max_tokens"] else choice.finish_reason
    )
    metadata = {"finish_reason": finish, "model": response.model, "generation_settings": SETTINGS}
    calls = decode_tool_calls(choice.message, metadata)
    reply = choice.message.content
    if not calls and "<tool_call>" in (reply or ""):
        metadata["invalid_tool_calls"] = [{"raw": reply}]
    return {"calls": calls, "response_text": reply, "generation_meta": metadata}


async def call(messages, tools, *, client):
    response = await client.chat.completions.create(
        model=MODEL, messages=render_messages(messages), tools=tools, tool_choice="auto", **SETTINGS
    )
    return parse_output(response)
