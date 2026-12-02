"""Use the pinned public MiMo runtime for audio function calling."""

import json
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlretrieve

from audio_fc.data import audio_bytes
from audio_fc.interaction import _Call

MODEL = "XiaomiMiMo/MiMo-Audio-7B-Instruct"
REVISION = "c359441c22c2a1c74be5f99a91e83392680e9cc8"
TOKENIZER = "XiaomiMiMo/MiMo-Audio-Tokenizer"
TOKENIZER_REVISION = "5df9914f72d3acda1320d7fecde7d91622edb0c1"
RUNTIME_REVISION = "d64df78ef60214666caec23afaee9a12289a141e"
MAX_TOKENS = 2048
AUDIO_PLACEHOLDER = "[audio placeholder]"
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>|```(?:json)?\s*(.*?)\s*```", re.DOTALL)
NAME_KEYS = ("name", "function", "function_name", "action")
model = None


def load() -> None:
    global model
    import torch
    from huggingface_hub import cached_assets_path, snapshot_download

    if not torch.cuda.is_available():
        raise RuntimeError("MiMo Audio requires a GPU available to PyTorch.")
    # Xiaomi's wheel omits the runtime's namespace package. Import its pinned source archive.
    cache_dir = cached_assets_path("audio-fc", namespace="mimo_audio")
    source = cache_dir / f"{RUNTIME_REVISION}.zip"
    if not source.is_file():
        with TemporaryDirectory(dir=cache_dir) as directory:
            temporary = Path(directory) / "runtime.zip"
            urlretrieve(f"https://codeload.github.com/XiaomiMiMo/MiMo-Audio-Eval/zip/{RUNTIME_REVISION}", temporary)
            temporary.replace(source)
    sys.path.insert(0, f"{source}/MiMo-Audio-Eval-{RUNTIME_REVISION}")
    from slm_eval.models.mimo_audio import MimoAudioModel

    model = MimoAudioModel(
        snapshot_download(MODEL, revision=REVISION),
        snapshot_download(TOKENIZER, revision=TOKENIZER_REVISION),
        device="cuda",
    )


def render_prompt(messages, tools, tokenizer):
    if not messages or not tools:
        raise ValueError("MiMo function calling requires turns and tool schemas.")
    rendered, audios = [], []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            audios.extend(item["audio"] for item in content)
            content = AUDIO_PLACEHOLDER * len(content)
        rendered.append({**message, "content": content or ""})
    prompt = tokenizer.apply_chat_template(rendered, tools=tools, tokenize=False, add_generation_prompt=True)
    # Prefill the assistant response with an empty thinking block.
    parts = (prompt + "<think>\n\n</think>\n").split(AUDIO_PLACEHOLDER)
    if len(parts) != len(audios) + 1:
        raise ValueError("MiMo audio placeholders do not match the supplied audio.")
    return parts, audios


def _parse_calls(value):
    if isinstance(value, dict) and set(value) in ({"tool_calls"}, {"function_calls"}):
        value = next(iter(value.values()))
    items = value if isinstance(value, list) else [value]
    if not any(isinstance(item, dict) and "arguments" in item and any(key in item for key in NAME_KEYS) for item in items):
        return None
    calls = []
    for item in items:
        if not isinstance(item, dict):
            raise TypeError("Expected a JSON tool call.")
        names = [key for key in NAME_KEYS if key in item]
        if len(names) != 1:
            raise ValueError("Expected one function name per call.")
        if set(item) - {names[0], "arguments", "id"}:
            return None
        call = _Call(name=item[names[0]], arguments=item.get("arguments", {}), id=item.get("id"))
        json.dumps(call.arguments, allow_nan=False)
        calls.append(call.model_dump())
    return calls


def parse_output(text):
    calls, remainder, end = [], [], 0
    response = None
    invalid = False
    metadata = {"raw_text": text}
    try:
        # MiMo can return calls as tags, fenced JSON, or a standalone JSON value.
        for match in CALL.finditer(text):
            payload = match[1] if match[1] is not None else match[2]
            if match[1] is None and not payload.lstrip().startswith(("{", "[")):
                continue
            parsed = _parse_calls(json.loads(payload))
            if parsed is None:
                invalid |= match[1] is not None
                continue
            calls.extend(parsed)
            remainder.append(text[end : match.start()])
            end = match.end()
        remainder.append(text[end:])
        response = "".join(remainder).strip() or None
        if not calls and text.lstrip().startswith(("{", "[")):
            parsed = _parse_calls(json.loads(text))
            if parsed is not None:
                calls, response = parsed, None
    except (ValueError, TypeError):
        invalid = True
    if invalid or any(tag in (response or "") for tag in ("<tool_call", "</tool_call")):
        calls, response = [], text
        metadata["invalid_tool_calls"] = True
    return {"calls": calls, "response_text": response, "generation_meta": metadata}


async def call(messages: list[dict], tools: list[dict]) -> dict:
    if model is None:
        raise RuntimeError("Call mimo_audio.load() before generating predictions.")
    from slm_eval.models.mimo_audio import InputSegment, MiMoStopper

    parts, audios = render_prompt(messages, tools, model.tokenizer)
    segments = []
    segment_kwargs = {"speech_zeroemb_idx": model.speech_zeroemb_idx, "text_zeroemb_idx": model.empty_token}
    for index, text in enumerate(parts):
        segments.append(InputSegment(text=text, **segment_kwargs))
        if index < len(audios):
            with NamedTemporaryFile(suffix=".wav") as audio:
                audio.write(audio_bytes(audios[index]))
                audio.flush()
                tokens = model.preprocess_input(audio.name)
            segments.append(InputSegment(audio=tokens, **segment_kwargs))

    input_ids = model.get_input_ids(segments)
    prompt_tokens = input_ids.shape[1] // model.group_size
    context_limit = model.model.config.max_position_embeddings
    max_tokens = min(MAX_TOKENS, context_limit - prompt_tokens)
    if max_tokens <= 0:
        return {
            "generation_meta": {
                "input_error": f"MiMo context limit is {context_limit}; input needs {prompt_tokens} positions before generation."
            }
        }
    stop_tokens = [model.tokenizer.eos_token_id, model.im_end_idx]
    stopper = MiMoStopper(group_size=model.group_size, audio_channels=model.audio_channels, stop_tokens=stop_tokens)
    try:
        text = model.forward(
            input_ids,
            stopping_criteria=[stopper],
            max_new_tokens=max_tokens,
            task_name="audio_understanding",
            add_history=False,
        )
        step = (model.audio_channels + 1) * model.group_size
        last_token = int(model.history[0, -step])
    finally:
        model.history = None
    output = parse_output(text)
    output["generation_meta"].update(
        prompt_tokens=prompt_tokens, max_new_tokens=max_tokens, finish_reason="stop" if last_token in stop_tokens else "length"
    )
    return output
