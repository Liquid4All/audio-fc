"""Text-only LFM3 Audio client using the public model and processor."""

import json
import re
from copy import deepcopy
from io import BytesIO

from jsonschema import Draft202012Validator

from audio_fc.data import audio_bytes

MODEL = "LiquidAI/LFM3-Audio-2B"
REVISION = "2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1"
CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def parse_output(text, tools, metadata):
    """Decode the card's XML calls, preserving schema-declared string arguments."""
    functions = {tool["function"]["name"]: tool["function"] for tool in tools}
    calls = []
    try:
        for name, body in CALL.findall(text):
            arguments = {}
            parameters = functions.get(name, {}).get("parameters", {})
            fields = parameters.get("properties", {})
            tool_validator = Draft202012Validator(parameters)
            for key, value in PARAMETER.findall(body):
                if key in arguments:
                    raise ValueError("Duplicate tool argument.")
                try:
                    decoded = json.loads(value)
                except json.JSONDecodeError:
                    decoded = value
                validator = tool_validator.evolve(schema=fields.get(key, {}))
                if not validator.is_valid(decoded) and validator.is_valid(value):
                    decoded = value
                arguments[key] = decoded
            if PARAMETER.sub("", body).strip():
                raise ValueError("Malformed tool arguments.")
            calls.append({"name": name, "arguments": arguments})
        reply = CALL.sub("", text).strip()
        if any(marker in reply for marker in ("<tool_call", "</tool_call", "<function=", "<parameter=")):
            raise ValueError("Incomplete or malformed tool call.")
    except ValueError as error:
        metadata.update(invalid_tool_calls=str(error), raw_text=text)
        return {"calls": [], "response_text": None, "generation_meta": metadata}
    return {"calls": calls, "response_text": reply or None, "generation_meta": metadata}


SETTINGS = {
    "max_new_tokens": 4096,
    "do_sample": False,
    "suppress_mixed": True,
    "suppress_audio_out": True,
    "return_dict_in_generate": True,
}
model = processor = None
device = "cpu"


def load() -> None:
    """Load the pinned model once before generating predictions."""
    global model, processor, device
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=dtype,
        device_map=device,
        trust_remote_code=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)


async def call(messages: list[dict], tools: list[dict]) -> dict:
    """Generate one response from audio, conversation history and public tools."""
    if model is None or processor is None:
        raise RuntimeError("Call lfm3_audio.load() before generating predictions.")
    import librosa
    import torch

    conversation = deepcopy(messages)
    conversation[0]["content"] += "\n\nList of tools:"
    for message in conversation:
        if isinstance(message["content"], list):
            for item in message["content"]:
                if item["type"] == "audio":
                    item["audio"], _ = librosa.load(BytesIO(audio_bytes(item["audio"])), sr=16_000)
    inputs = processor.apply_chat_template(
        conversation,
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, **SETTINGS)
    tokens = outputs.sequences[0, inputs["input_ids"].shape[1] :]
    text = processor.decode(tokens, skip_special_tokens=True)
    return parse_output(
        text,
        tools,
        {
            "finish_reason": "length" if len(tokens) >= SETTINGS["max_new_tokens"] else "stop",
            "model": MODEL,
            "model_revision": REVISION,
            "generation_settings": SETTINGS,
        },
    )
