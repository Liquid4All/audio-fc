# AudioFC v1.0

[![Dataset on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-md.svg)](https://huggingface.co/datasets/LiquidAI/audio-fc)

AudioFC evaluates how models turn spoken requests into tool calls. The benchmark includes 1,000 English scenarios across eight tasks and six domains, covering tool selection, arguments, dependent calls, and requests that require clarification or confirmation.

Requires [uv](https://docs.astral.sh/uv/). Run from the repository root. The scorer defaults to Python 3.14. Each example selects its own Python environment.

## Prediction

Use the example name from the table. If the model uses a server, start it in another terminal on the same GPU node. For Qwen and Gemma, the prediction command uses the size selected by the server.

```sh
uv run --locked --project examples/<example> -m examples.<example>.predict
```

The prediction commands accept `--candidate-tool-count` with a value of `5`, `10`, `15`, or `20`. The default is `20`.

```sh
uv run --locked --project examples/lfm3_audio -m examples.lfm3_audio.predict --candidate-tool-count 10
```

This writes to `outputs/lfm3_audio/10-tools/predictions.jsonl`. Other models also use a `<count>-tools` subdirectory for runs with fewer than 20 tools.

| Model | Example | Server command |
| --- | --- | --- |
| LFM3-Audio-2B | `lfm3_audio` | |
| Qwen2.5-Omni-3B | `qwen25_omni` | `./examples/qwen25_omni/serve.sh` |
| Qwen2.5-Omni-7B | `qwen25_omni` | `./examples/qwen25_omni/serve.sh 7b` |
| Gemma 4 E2B IT | `gemma4` | `./examples/gemma4/serve.sh e2b` |
| Gemma 4 E4B IT | `gemma4` | `./examples/gemma4/serve.sh e4b` |
| Kimi-Audio-7B-Instruct | `kimi_audio` | |
| Voxtral Mini 3B 2507 | `voxtral` | `./examples/voxtral/serve.sh` |
| MiMo-Audio-7B-Instruct | `mimo_audio` | |
| MOSS-Audio-8B-Instruct | `moss_audio` | `./examples/moss_audio/serve.sh` |

On AMD Linux, use the following prediction commands for LFM3, Kimi, and MiMo.

```sh
uv run --locked --project examples/lfm3_audio --extra rocm -m examples.lfm3_audio.predict
./examples/kimi_audio/predict-rocm.sh
./examples/mimo_audio/predict-rocm.sh
```

The Kimi and MiMo ROCm launchers also accept `--candidate-tool-count`. They require Git and build the pinned FlashAttention and AITER sources on first use. On NVIDIA, both models need a CUDA development toolkit with `nvcc` to build FlashAttention, and Kimi also installs a Git dependency. MiMo needs FFmpeg libraries for audio decoding.

## Scoring

Scoring reads the saved candidate tool count automatically and uses GPT-5.4 as the judge. Set `OPENAI_API_KEY` and pass the prediction file.

```sh
uv run --locked -m audio_fc outputs/lfm3_audio/10-tools/predictions.jsonl
```

The scorer writes `scores.jsonl` beside the prediction file.
Checks: `make`.

## Citation

```bibtex
@article{liquidAI2026AudioFC,
    author = {Liquid AI},
    title = {AudioFC: Evaluating function calling from speech},
    journal = {Liquid AI Blog},
    year = {2026},
    note = {www.liquid.ai/blog/audio-fc-v1.0}
}
```
