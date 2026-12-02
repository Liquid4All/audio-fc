"""Generate AudioFC predictions with MOSS-Audio-8B-Instruct."""

import asyncio
from functools import partial

from openai import AsyncOpenAI

from audio_fc import load, predict, run
from audio_fc.__main__ import CANDIDATE_COUNT, DATASET, LIMIT, REVISION, VERSION, prediction_candidate_count, prediction_path

from .model import call

OUTPUT = "outputs/moss_audio/predictions.jsonl"


async def pipeline(row, infer, *, candidate_count=CANDIDATE_COUNT):
    return await predict(row, infer, revision=REVISION, version=VERSION, candidate_count=candidate_count)


async def script(candidate_count=CANDIDATE_COUNT):
    async with AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=1800) as client:
        rows = load(DATASET, REVISION, version=VERSION, audio=True, limit=LIMIT)
        infer = partial(call, client=client)
        output = prediction_path(OUTPUT, candidate_count)
        await run(rows, partial(pipeline, infer=infer, candidate_count=candidate_count), output, concurrency=1)


if __name__ == "__main__":
    asyncio.run(script(prediction_candidate_count(__doc__)))
