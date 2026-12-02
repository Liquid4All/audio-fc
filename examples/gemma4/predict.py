"""Generate AudioFC predictions with the Gemma 4 served on localhost."""

import asyncio
from functools import partial

from openai import AsyncOpenAI

from audio_fc import load, predict, run
from audio_fc.__main__ import CANDIDATE_COUNT, DATASET, LIMIT, REVISION, VERSION, prediction_candidate_count, prediction_path

from .._openai import select_served_model
from .model import call

MODELS = {"google/gemma-4-E2B-it", "google/gemma-4-E4B-it"}


async def pipeline(row, infer, *, candidate_count=CANDIDATE_COUNT):
    return await predict(row, infer, revision=REVISION, version=VERSION, candidate_count=candidate_count)


async def script(candidate_count=CANDIDATE_COUNT):
    async with AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=1800) as client:
        model = await select_served_model(client, MODELS)
        infer = partial(call, client=client, model=model)
        name = model.rsplit("/", 1)[-1].lower().replace("-", "_")
        rows = load(DATASET, REVISION, version=VERSION, audio=True, limit=LIMIT)
        output = prediction_path(f"outputs/{name}/predictions.jsonl", candidate_count)
        await run(rows, partial(pipeline, infer=infer, candidate_count=candidate_count), output, concurrency=1)


if __name__ == "__main__":
    asyncio.run(script(prediction_candidate_count(__doc__)))
