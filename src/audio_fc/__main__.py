"""Score a saved prediction file."""

import argparse
import asyncio
import json
import sys
from functools import partial
from pathlib import Path

from openai import AsyncOpenAI

from audio_fc import aggregate, load, match, read, run, score

DATASET = "LiquidAI/audio-fc"
REVISION = "960a9181620488a1770e61376643aef218ee9f41"
VERSION = "v1.0"
CANDIDATE_COUNT = 20
CANDIDATE_TOOL_COUNTS = (5, 10, 15, 20)
LIMIT = None
JUDGE_MODEL = "gpt-5.4"
SCORING_CONCURRENCY = 32
judge: AsyncOpenAI


def prediction_candidate_count(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--candidate-tool-count",
        type=int,
        choices=CANDIDATE_TOOL_COUNTS,
        default=CANDIDATE_COUNT,
        help="Number of tools offered per scenario (default: %(default)s).",
    )
    return parser.parse_args().candidate_tool_count


def prediction_path(output, candidate_count):
    path = Path(output)
    return path if candidate_count == CANDIDATE_COUNT else path.parent / f"{candidate_count}-tools" / path.name


def saved_candidate_count(predictions):
    counts = set()
    for prediction in predictions:
        metadata = prediction.get("generation_meta")
        if isinstance(metadata, dict) and "candidate_count" in metadata:
            count = metadata["candidate_count"]
            if not isinstance(count, int) or count not in CANDIDATE_TOOL_COUNTS:
                raise ValueError(f"Invalid saved candidate tool count {count!r}. Expected one of {CANDIDATE_TOOL_COUNTS}.")
            counts.add(count)
    if len(counts) > 1:
        raise ValueError("A prediction file must use a single candidate tool count.")
    return counts.pop() if counts else CANDIDATE_COUNT


async def pipeline(sample, *, candidate_count=CANDIDATE_COUNT):
    row, prediction = sample
    return await score(
        row, prediction, client=judge, model=JUDGE_MODEL, revision=REVISION, version=VERSION, candidate_count=candidate_count
    )


async def script(predictions: Path):
    global judge
    saved = read(predictions)
    candidate_count = saved_candidate_count(saved)
    judge = AsyncOpenAI(timeout=120)
    try:
        rows = load(DATASET, REVISION, version=VERSION, limit=LIMIT)
        samples = match(rows, saved, revision=REVISION, version=VERSION, candidate_count=candidate_count)
        records = await run(
            samples,
            partial(pipeline, candidate_count=candidate_count),
            predictions.with_name("scores.jsonl"),
            concurrency=SCORING_CONCURRENCY,
        )
        print(json.dumps(aggregate(records), indent=2))
    finally:
        await judge.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m audio_fc <predictions.jsonl>")
    asyncio.run(script(Path(sys.argv[1])))
