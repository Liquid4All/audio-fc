"""Generate AudioFC predictions with the Qwen2.5-Omni served on localhost."""

import asyncio
from functools import partial

from audio_fc import load, predict, run
from audio_fc.__main__ import CANDIDATE_COUNT, DATASET, LIMIT, REVISION, VERSION, prediction_candidate_count, prediction_path

from .._openai import select_served_model
from . import model

OUTPUTS = {
    model.MODEL: "outputs/qwen25_omni/predictions.jsonl",
    "Qwen/Qwen2.5-Omni-7B": "outputs/qwen25_omni_7b/predictions.jsonl",
}


async def pipeline(row, call=model.call, *, candidate_count=CANDIDATE_COUNT):
    return await predict(row, call, revision=REVISION, version=VERSION, candidate_count=candidate_count)


async def script(candidate_count=CANDIDATE_COUNT):
    try:
        model_id = await select_served_model(model.client, OUTPUTS)
        call = partial(model.call, model_id=model_id)
        rows = load(DATASET, REVISION, version=VERSION, audio=True, limit=LIMIT)
        output = prediction_path(OUTPUTS[model_id], candidate_count)
        await run(rows, partial(pipeline, call=call, candidate_count=candidate_count), output, concurrency=1)
    finally:
        await model.close()


if __name__ == "__main__":
    asyncio.run(script(prediction_candidate_count(__doc__)))
