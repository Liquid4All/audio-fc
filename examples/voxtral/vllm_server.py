"""Keep malformed Voxtral tool calls visible to AudioFC scoring."""

from vllm.entrypoints.cli.main import main
from vllm.entrypoints.openai.engine.protocol import ExtractedToolCallInformation
from vllm.parser.mistral import MistralParser


def preserve_invalid_tool_calls():
    extract = MistralParser._legacy_extract_tool_calls

    def extract_or_raw(self, model_output, request):
        try:
            result = extract(self, model_output, request)
        except (KeyError, TypeError, ValueError):
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        if not result.tools_called and self.bot_token in model_output:
            result.content = model_output
        return result

    MistralParser._legacy_extract_tool_calls = extract_or_raw


if __name__ == "__main__":
    preserve_invalid_tool_calls()
    main()
