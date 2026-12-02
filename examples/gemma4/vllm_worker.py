"""Restore audio batch padding omitted by vLLM 0.27.1."""

from torch.nn.utils.rnn import pad_sequence
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from vllm.v1.worker.gpu_worker import Worker

_process_audio = Gemma4ForConditionalGeneration._process_audio_input


def _padded_audio(self, audio_input):
    padded = {}
    for key in ("input_features_padded", "input_features_mask"):
        value = audio_input[key]
        padded[key] = pad_sequence(value, batch_first=True) if isinstance(value, list) else value
    return _process_audio(self, padded)


class Gemma4Worker(Worker):
    def init_device(self):
        super().init_device()
        Gemma4ForConditionalGeneration._process_audio_input = _padded_audio
