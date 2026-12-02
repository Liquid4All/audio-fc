"""Shared helpers for examples using OpenAI-compatible servers."""

import json

from audio_fc.interaction import _Call


async def select_served_model(client, supported):
    served = {entry.id for entry in (await client.models.list()).data}
    matches = served.intersection(supported)
    if len(matches) != 1:
        raise ValueError(f"Expected one of {sorted(supported)!r}, server reported {sorted(served)!r}.")
    (model_id,) = matches
    return model_id


def encode_tool_calls(calls):
    return [
        {**call, "function": {**call["function"], "arguments": json.dumps(call["function"]["arguments"])}} for call in calls
    ]


def decode_tool_calls(message, metadata):
    raw_calls = message.tool_calls or []
    calls = []
    try:
        for call in raw_calls:
            if call.type != "function":
                raise TypeError("Unsupported tool call type.")
            calls.append(
                _Call(name=call.function.name, arguments=json.loads(call.function.arguments), id=call.id).model_dump()
            )
    except (ValueError, TypeError):
        metadata["invalid_tool_calls"] = [call.model_dump() for call in raw_calls]
        return []
    return calls
