"""Generate AudioFC predictions with MiMo-Audio-7B-Instruct."""

import asyncio
from functools import partial

from audio_fc import load, predict, run
from audio_fc.__main__ import CANDIDATE_COUNT, DATASET, LIMIT, REVISION, VERSION, prediction_candidate_count, prediction_path

from . import model

OUTPUT = "outputs/mimo_audio_7b_instruct/predictions.jsonl"


async def pipeline(row, *, candidate_count=CANDIDATE_COUNT):
    return await predict(row, model.call, revision=REVISION, version=VERSION, candidate_count=candidate_count)


async def script(candidate_count=CANDIDATE_COUNT):
    model.load()
    rows = load(DATASET, REVISION, version=VERSION, audio=True, limit=LIMIT)
    output = prediction_path(OUTPUT, candidate_count)
    await run(rows, partial(pipeline, candidate_count=candidate_count), output, concurrency=1)


if __name__ == "__main__":
    asyncio.run(script(prediction_candidate_count(__doc__)))
