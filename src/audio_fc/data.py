"""Load benchmark rows and match saved predictions by ID."""

import json
from itertools import islice
from pathlib import Path

from audio_fc.interaction import _Prediction


def load(dataset, revision, *, version="v1.0", audio=False, limit=None):
    from datasets import load_dataset

    columns = ["id", "task", "domain", "context", "turns", "tools", "tool_sets", "expected_outputs", "mock_world"]
    rows = load_dataset(
        dataset,
        name=version,
        split="test",
        revision=revision,
        streaming=True,
        batch_size=32,
        columns=None if audio else columns,
    )
    return islice(rows.decode(False), limit)


def read(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source]


def audio_bytes(audio):
    return audio["bytes"] if audio.get("bytes") is not None else Path(audio["path"]).read_bytes()


def _index(records):
    indexed = {}
    for record in records:
        identifier = record["id"]
        if identifier in indexed:
            raise ValueError(f"Duplicate example ID: {identifier!r}.")
        indexed[identifier] = record
    return indexed


def match(rows, predictions, *, revision, version="v1.0", candidate_count=20):
    rows, predictions = _index(rows), _index(predictions)
    if not rows or rows.keys() != predictions.keys():
        raise ValueError("Predictions must match the dataset IDs exactly.")
    expected = {"dataset_revision": revision, "dataset_version": version, "candidate_count": candidate_count}
    for identifier, prediction in predictions.items():
        output = _Prediction.model_validate({k: v for k, v in prediction.items() if k != "id"})
        if any(k in output.generation_meta and output.generation_meta[k] != v for k, v in expected.items()):
            raise ValueError(f"Prediction configuration does not match scoring at id={identifier!r}.")
    return [(row, predictions[identifier]) for identifier, row in rows.items()]
