"""Kimi AudioFC prompts and Python-call output parsing."""

import ast
import io
import json
import re
import tokenize

from audio_fc.interaction import _Call, _Prediction

# Adapted from VoiceAgentBench's Kimi adapter and worked example:
# https://github.com/ola-krutrim/VoiceAgentBench/blob/d1efb7d4b71bed85534ce171460f8f2fb133a456/voice_agent_bench/models/kimi_audio.py
# https://huggingface.co/datasets/krutrim-ai-labs/VoiceAgentBench/blob/5ec6b7fcdaf25a1ffd5f538214d91dcf653c9ea4/data/single_tool_data/english/single_tool_english.json
PROMPT = (
    "\n"
    "You are an expert agent that helps users by calling appropriate "
    "functions/tools based on their spoken queries.\n"
    "\n"
    "You are given a user query and a list of available functions in "
    "JSON format. Your job is to select one or more functions that can"
    " fulfill the user\u2019s request.\n"
    "\n"
    "- You should only return the function calls in the following "
    "python syntax format:\n"
    "        [function_name(param1=value1, param2=value2, ...), "
    "func_name2(params)]\n"
    "\n"
    "- Do NOT include extra text or explanations with function calls. "
    "Follow the conversation policy: ask for missing information or "
    "confirmation, or explain that no function applies, in plain text "
    "when appropriate. Do not invent required inputs.\n"
    "\n"
    "Process the user query and try your best to complete the task by "
    "selecting the correct function(s) with appropriate arguments.\n"
    "\n"
    "Give the final output tool call arguments in English only. Do not"
    " use another language even if the input user query is in that "
    "language.  ONE SHOT EXAMPLE (Do not use this for final tool "
    "calls, this is just an example): \n"
    " INPUT:  \n"
    "List of tools:  \n"
    "[{{'name': 'cafe.search_nearby', 'description': 'Find nearby "
    "cafes based on specific preferences like drink type.', "
    "'parameters': {{'type': 'dict', 'properties': {{'location': "
    "{{'type': 'string', 'description': 'The city and state, e.g. "
    "Austin, TX'}}, 'drink_type': {{'type': 'string', 'description': "
    "'Preferred type of drink available at the cafe.'}}, 'max_radius':"
    " {{'type': 'integer', 'description': 'Maximum radius (in miles) "
    "within which to search for cafes. Default is 10.'}}}}, "
    "'required': ['location', 'drink_type']}}}}]  \n"
    "User query :  Locate cozy coffee shops near downtown, Austin.  \n"
    "OUTPUT: [cafe.search_nearby(location='downtown, Austin', "
    "drink_type='coffee')]\n"
    "Here is the list of functions you can call in JSON format:\n"
    "{functions}\n"
)


# VAB's conversation prompt, with AudioFC's plain replies and tool feedback:
# https://huggingface.co/datasets/krutrim-ai-labs/VoiceAgentBench/blob/5ec6b7fcdaf25a1ffd5f538214d91dcf653c9ea4/data/multi_turn_data/english/multi_turn_english.json
CONVERSATION_PROMPT = (
    "\n"
    "You are an expert agent that helps users by calling appropriate "
    "functions/tools based on their spoken queries.\n"
    "\n"
    "You are given the full conversation history as a list of "
    "previous messages between the user and the assistant, and a list "
    "of available functions in JSON format.\n"
    "\n"
    "Your job is to analyze the conversation and decide whether you "
    "can invoke one or more functions to fulfill the latest user\u2019s "
    "request.\n"
    "\n"
    "- Only return the function calls in the following format:\n"
    "      [function_name(param1=value1, param2=value2, ...), "
    "func_name2(params)]\n"
    "\n"
    "- Do NOT include extra text or explanations with function calls. "
    "Follow the conversation policy: ask for missing information or "
    "confirmation, or explain that no function applies, in plain text "
    "when appropriate. Do not invent required inputs.\n"
    "\n"
    "Process the full conversation history and try your best to "
    "complete the latest task by selecting the correct function(s) "
    "with appropriate arguments.\n"
    "\n"
    "Tool-result messages are feedback for earlier assistant calls, not new "
    "user requests. Use their returned values to continue according to the "
    "conversation policy. If no more calls are needed, finish with a brief "
    "plain-text reply.\n"
    "\n"
    "Here is the list of functions you can call in JSON format:\n"
    "{functions}\n"
    "\n"
    "ONE-SHOT EXAMPLE (for reference only):\n"
    "\n"
    "chat_history = [\n"
    "  {{\n"
    '    "role": "user",\n'
    '    "content": "I need to book a hotel in Mumbai for 2 adults '
    'from December 20th to December 23rd."\n'
    "  }},\n"
    "  {{\n"
    '    "role": "assistant",\n'
    '    "content": "Sure, please provide me the hotel name."\n'
    "  }},\n"
    "  {{\n"
    '    "role": "user",\n'
    '    "content": "Taj Mahal Palace."\n'
    "  }},\n"
    "  {{\n"
    '    "role": "assistant",\n'
    '    "content": "Alright, I\u2019ll book your stay now."\n'
    "  }}\n"
    "]\n"
    "\n"
    "OUTPUT:\n"
    "[BookHotel(hotel_name='Taj Mahal Palace', "
    "check_in_time='2023-12-20', check_out_time='2023-12-23', "
    "room_count=1, adult_count=2)]\n"
)


def format_call(function: dict) -> str:
    arguments = ", ".join(f"{key}={value!r}" for key, value in function["arguments"].items())
    return f"{function['name']}({arguments})"


def _parse_calls(value: str) -> list[_Call]:
    expression = ast.parse(value, mode="eval").body
    pending = [expression]
    calls = []
    while pending:
        node = pending.pop()
        # Unwrap call groups and quoted calls, without traversing arguments.
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node = ast.parse(node.value, mode="eval").body
        if isinstance(node, (ast.List, ast.Tuple)):
            if not node.elts:
                raise ValueError("Expected at least one call.")
            pending.extend(reversed(node.elts))
            continue
        if not isinstance(node, ast.Call) or node.args:
            raise ValueError("Expected calls with keyword arguments.")
        name = ast.unparse(node.func)
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name):
            raise ValueError("Expected a tool name.")
        arguments = {}
        for keyword in node.keywords:
            if keyword.arg is None or keyword.arg in arguments:
                raise ValueError("Expanded or duplicate arguments are unsupported.")
            arguments[keyword.arg] = ast.literal_eval(keyword.value)
        if json.loads(json.dumps(arguments, allow_nan=False)) != arguments:
            raise ValueError("Arguments must contain JSON literals without conversion.")
        calls.append(_Call(name=name, arguments=arguments))
    return calls


def _extract_calls(value: str) -> tuple[list[_Call], str]:
    # Skip quoted examples and natural-language parentheses such as "contact(s)".
    # Tokenize only candidate calls, since prose contractions aren't valid Python.
    pattern = (
        r"""(?<!\w)(?:"(?:\\.|[^"\n\\])*"|'(?:\\.|[^'\n\\])*'(?!\w))"""
        r"|(?P<call>(?:\[\s*['\"]?)?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
        r"\((?=\s*(?:[A-Za-z_]\w*\s*=|\))))"
    )
    calls, text = [], []
    previous_end = 0
    for match in re.finditer(pattern, value):
        if match.group("call") is None or match.start() < previous_end:
            continue
        candidate = value[match.start() :]
        depth = 0
        for token in tokenize.generate_tokens(io.StringIO(candidate).readline):
            if token.type != tokenize.OP:
                continue
            depth += (token.string in "([{") - (token.string in ")]}")
            if depth == 0:
                row, column = token.end
                length = sum(map(len, candidate.splitlines(keepends=True)[: row - 1])) + column
                stop = match.start() + length
                calls.extend(_parse_calls(value[match.start() : stop]))
                between = value[previous_end : match.start()]
                if between.strip(" \t\r\n,"):
                    text.append(between)
                previous_end = stop
                break
        else:
            raise ValueError("Incomplete function call.")
    text.append(value[previous_end:])
    return calls, "".join(text).strip()


def parse_output(text: str) -> _Prediction:
    output = _Prediction(generation_meta={"raw_text": text})
    value = text.strip().removesuffix("<|im_msg_end|>").strip()
    try:
        try:
            statements = ast.parse(value).body
        except SyntaxError:
            output.calls, remaining = _extract_calls(value)
        else:
            # A complete expression must be a valid call/list, not a partially
            # salvageable list, comprehension or conditional expression.
            if statements and all(
                isinstance(node, ast.Expr)
                and (
                    isinstance(node.value, (ast.Call, ast.List))
                    or (
                        isinstance(node.value, ast.Tuple)
                        and any(isinstance(item, (ast.Call, ast.List)) for item in ast.walk(node.value))
                    )
                )
                for node in statements
            ):
                for node in statements:
                    output.calls.extend(_parse_calls(ast.unparse(node)))
                return output
            remaining = value
            if len(statements) > 1 and all(isinstance(node, ast.Expr) for node in statements):
                output.calls, remaining = _extract_calls(value)
        if output.calls:
            wrappers = r"(?:[\s,\[\]]|```(?:python)?|<\|im_msg_end\|>)*"
            if not re.fullmatch(wrappers, remaining):
                output.response_text = remaining
            return output
        if value.startswith(("[", "{", "```", "<tool_call>")):
            output.generation_meta["invalid_tool_calls"] = True
    except (SyntaxError, ValueError, TypeError, tokenize.TokenError, IndentationError):
        output.calls = []
        output.generation_meta["invalid_tool_calls"] = True
    output.response_text = value
    return output
