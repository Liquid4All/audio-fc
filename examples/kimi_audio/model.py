"""Text-only function calling with the public Kimi-Audio runtime."""

import shutil
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from audio_fc.data import audio_bytes

from .function_call import CONVERSATION_PROMPT, PROMPT, format_call, parse_output

MODEL = "moonshotai/Kimi-Audio-7B-Instruct"
REVISION = "9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b"
SETTINGS = {
    "output_type": "text",
    # A 1,024-token rerun matched all 100 sequential verdicts and generated ~2.4x as many tokens.
    "max_new_tokens": 256,
    "audio_temperature": 0.8,
    "audio_top_k": 10,
    "text_temperature": 0.0,
    "text_top_k": 5,
    "audio_repetition_penalty": 1.0,
    "audio_repetition_window_size": 64,
    "text_repetition_penalty": 1.0,
    "text_repetition_window_size": 16,
}
model = None


def _use_rocm_decode(kimi):
    from torch.nn.functional import scaled_dot_product_attention

    def attention(
        original, query_states, key_states, value_states, padding_mask, query_length, dropout=0.0, softmax_scale=None
    ):
        if query_length != 1 or padding_mask is not None or dropout:
            return original(
                query_states,
                key_states,
                value_states,
                padding_mask,
                query_length,
                dropout=dropout,
                softmax_scale=softmax_scale,
            )
        # The last query can attend to every position in the populated key and value cache.
        return scaled_dot_product_attention(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            scale=softmax_scale,
            enable_gqa=True,
        ).transpose(1, 2)

    core = kimi.alm.model
    for layer in (*core.layers, *core.mimo_layers):
        module = layer.self_attn
        module._flash_attention_forward = partial(attention, module._flash_attention_forward)


def load() -> None:
    """Load the pinned checkpoint with Transformers 4.44 compatibility fixes."""
    global model
    if model is not None:
        return

    import torch
    from huggingface_hub import snapshot_download
    from kimia_infer.api.kimia import KimiAudio
    from transformers import modeling_utils

    snapshot = Path(snapshot_download(MODEL, revision=REVISION))
    original_safe_open = modeling_utils.safe_open

    class SafeOpen:
        def __init__(self, *args, **kwargs):
            self.inner = original_safe_open(*args, **kwargs)

        def __enter__(self):
            self.inner.__enter__()
            return self

        def __exit__(self, *args):
            return self.inner.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def metadata(self):
            return self.inner.metadata() or {"format": "pt"}

    with TemporaryDirectory(prefix="kimi-audio-model-") as directory:
        model_path = Path(directory)
        for source in snapshot.iterdir():
            target = model_path / source.name
            if source.suffix == ".py":
                shutil.copy2(source, target)
            else:
                target.symlink_to(source, target_is_directory=source.is_dir())

        # Transformers' Qwen2 helper indexes cos and sin by position_ids itself.
        model_file = model_path / "modeling_moonshot_kimia.py"
        code = model_file.read_text()
        rotary = "        query_states, key_states = apply_rotary_pos_emb(\n"
        preindex = "        cos = cos[position_ids]\n        sin = sin[position_ids]\n" + rotary
        if code.count(preindex) != 1:
            raise RuntimeError("Unexpected rotary embedding code in the pinned Kimi checkpoint.")
        model_file.write_text(code.replace(preindex, rotary))

        modeling_utils.safe_open = SafeOpen
        try:
            model = KimiAudio(model_path=str(model_path), load_detokenizer=False)
        finally:
            modeling_utils.safe_open = original_safe_open

    if torch.version.hip:
        _use_rocm_decode(model)


def render_messages(messages, tools, directory):
    if not messages or not tools:
        raise ValueError("Kimi function calling requires turns and tool schemas.")
    prompt = CONVERSATION_PROMPT if any(message["role"] in {"assistant", "tool"} for message in messages) else PROMPT
    rendered = [
        {
            "role": "user",
            "message_type": "text",
            "content": prompt.format(functions=[tool["function"] for tool in tools]) + "\n\n",
        }
    ]
    calls = {}
    for index, message in enumerate(messages):
        role = "assistant" if message["role"] == "assistant" else "user"
        content = message["content"] or ""
        if isinstance(content, list):
            for part_index, part in enumerate(content):
                path = directory / f"{index}-{part_index}.wav"
                path.write_bytes(audio_bytes(part["audio"]))
                rendered.append({"role": role, "message_type": "audio", "content": str(path)})
            continue
        tool_calls = message.get("tool_calls", [])
        if tool_calls:
            labels = [format_call(call["function"]) for call in tool_calls]
            calls.update(zip((call["id"] for call in tool_calls), labels, strict=True))
            content = (content + "\n\n" if content else "") + "[" + ", ".join(labels) + "]"
        if message["role"] == "tool":
            call_id = message["tool_call_id"]
            content = f"Tool result for {calls.get(call_id, call_id)} (id={call_id}):\n{content}"
        if content:
            rendered.append({"role": role, "message_type": "text", "content": content + ("\n\n" if role == "user" else "")})
    return rendered


async def call(messages: list[dict], tools: list[dict]) -> dict:
    """Generate one response and record whether it reached the token limit."""
    if model is None:
        raise RuntimeError("Call kimi_audio.load() before generating predictions.")
    metadata = {"model": MODEL, "model_revision": REVISION, "generation_settings": SETTINGS}
    generate = model._generate_loop

    def capture_generation(**kwargs):
        prompt_tokens = kwargs["audio_input_ids"].shape[1]
        budget = min(kwargs["max_new_tokens"], model.alm.config.max_position_embeddings - prompt_tokens)
        metadata["prompt_tokens"] = prompt_tokens
        if budget <= 0:
            metadata["input_error"] = "Kimi prompt has no token budget."
            return [], []
        kwargs["max_new_tokens"] = budget
        audio, tokens = generate(**kwargs)
        metadata.update(completion_tokens=len(tokens), finish_reason="length" if len(tokens) >= budget else "stop")
        return audio, tokens

    with TemporaryDirectory(prefix="kimi-audio-input-") as directory:
        rendered = render_messages(messages, tools, Path(directory))
        model._generate_loop = capture_generation
        try:
            _, response = model.generate(rendered, **SETTINGS)
        finally:
            model._generate_loop = generate

    prediction = parse_output(str(response))
    prediction.generation_meta.update(metadata)
    return prediction.model_dump()
