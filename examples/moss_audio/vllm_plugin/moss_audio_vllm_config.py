"""Register native MOSS configuration and preserve its audio prompt spans."""

from dataclasses import asdict
from importlib import import_module


def _config_to_dict(config):
    from transformers import PretrainedConfig

    output = PretrainedConfig.to_dict(config)
    output["audio_config"] = asdict(config.audio_config)
    return output


def _canonicalize_prompt_tokens(processor, prompt_tokens):
    native_processor = processor.info.get_hf_processor()
    if native_processor.audio_start_id in prompt_tokens or native_processor.audio_end_id in prompt_tokens:
        return prompt_tokens
    # Adjacent literal spans can share a BPE token. Convert them to the native
    # processor's canonical IDs before feature-length replacement.
    prompt_text = processor.info.get_tokenizer().decode(prompt_tokens)
    return processor._apply_hf_processor_text_only(prompt_text, {})


def register():
    from transformers import AutoConfig

    moss_audio = import_module("vllm.model_executor.models.moss_audio")
    config = moss_audio.MossAudioConfig
    # vLLM 0.27.1 ships this model, whose dataclass config needs serialization.
    config.to_dict = _config_to_dict
    AutoConfig.register("moss_audio", config, exist_ok=True)
    moss_audio.MossAudioMultiModalProcessor._apply_hf_processor_tokens_only = _canonicalize_prompt_tokens
