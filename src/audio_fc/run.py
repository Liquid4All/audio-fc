"""Run a row function in bounded batches and write its results to JSONL."""

import asyncio
import json
from itertools import batched
from pathlib import Path


async def run(rows, pipeline, path, concurrency=8):
    if concurrency < 1:
        raise ValueError("concurrency must be positive.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with path.open("x") as output:  # noqa: ASYNC230 - Small local JSONL writes.
        for batch in batched(rows, concurrency):
            async with asyncio.TaskGroup() as tasks:
                pending = [tasks.create_task(pipeline(row)) for row in batch]
            for task in pending:
                result = task.result()
                for record in result if isinstance(result, list) else [result]:
                    output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    records.append(record)
            output.flush()
    return records
