"""Golden prompts for the Swift rendering of the Qwen4 chat template.

Renders a set of conversations with Transformers' own Jinja rendering of the
pinned pack's chat_template.jinja and writes them with their inputs as JSON.
Usage (reference environment, see README):

    python -I chat_template_golden.py TEMPLATE OUTPUT

`effort` is the TurboFieldfare level name; `qwen4Effort` the template value it
maps to (Qwen4ReasoningEffort). A user message with images has `parts`, each a
string or null for an image, instead of `content`. Tool parameters use sorted keys at every level
and tool-call arguments keep their JSON member order, matching what the Swift
renderer can reproduce.
"""

import json
import sys

from transformers.utils.chat_template_utils import render_jinja_template

QWEN4_EFFORT = {
    "none": "off", "minimal": "low", "low": "low", "medium": "high",
    "high": "high", "xhigh": "xhigh", "max": "xhigh",
}


def sorted_keys(value):
    if isinstance(value, dict):
        return {k: sorted_keys(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [sorted_keys(v) for v in value]
    return value


WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.\nUse metric units.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name, e.g. \"Zürich\""},
            "days": {"type": "integer", "minimum": 1},
            "units": {"type": "string", "enum": ["metric", "imperial"]},
        },
        "required": ["city"],
    },
}
SEARCH = {
    "name": "search",
    "description": "Web search.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
}


def call(id_, name, arguments_json):
    return {"id": id_, "name": name, "arguments_json": arguments_json}


CASES = [
    {
        "name": "single-user-default-effort",
        "effort": "high",
        "messages": [{"role": "user", "content": "The capital of France is"}],
    },
    {
        "name": "system-and-effort-off",
        "effort": "none",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "  Hi there!\n"},
        ],
    },
    {
        "name": "developer-role-low-effort",
        "effort": "minimal",
        "messages": [
            {"role": "developer", "content": "Answer in German."},
            {"role": "user", "content": "What is 2+2?"},
        ],
    },
    {
        "name": "multi-turn-preserves-reasoning",
        "effort": "max",
        "messages": [
            {"role": "user", "content": "Name a prime."},
            {"role": "assistant", "content": "\n\n7 is prime.\n",
             "reasoning": "\nThe user wants a prime. 7 works.\n"},
            {"role": "user", "content": "Another one?"},
            {"role": "assistant", "content": "11."},
            {"role": "user", "content": "And one more."},
        ],
    },
    {
        "name": "history-reasoning-with-effort-off",
        "effort": "none",
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning": "Greet back."},
            {"role": "user", "content": "Bye"},
        ],
    },
    {
        "name": "tools-declared",
        "effort": "medium",
        "tools": [WEATHER, SEARCH],
        "messages": [{"role": "user", "content": "Weather in Zürich?"}],
    },
    {
        "name": "tool-calls-and-sorted-results",
        "effort": "high",
        "tools": [WEATHER, SEARCH],
        "messages": [
            {"role": "user", "content": "Weather in Bern and news?"},
            {"role": "assistant", "content": "", "reasoning": "Two calls.",
             "tool_calls": [
                 call("call_a", "get_weather",
                      '{"units": "metric", "city": "Bern", "days": 2, "extra": {"z": 1, "a": [true, null, 1.5]}}'),
                 call("call_b", "search", '{"query": "Bern news \\u00e9\\n"}'),
             ]},
            {"role": "tool", "tool_call_id": "call_b", "content": "No news."},
            {"role": "tool", "tool_call_id": "call_a", "content": "{\"temp\": 3}"},
            {"role": "user", "content": "Thanks."},
        ],
    },
    {
        "name": "unresolved-tool-result-keeps-order",
        "effort": "low",
        "tools": [SEARCH],
        "messages": [
            {"role": "user", "content": "Search twice."},
            {"role": "assistant", "content": "Searching.",
             "tool_calls": [call("c1", "search", '{"query": "a"}'),
                            call("c2", "search", '{"query": "b"}')]},
            {"role": "tool", "tool_call_id": "c2", "content": "B"},
            {"role": "tool", "tool_call_id": "zz", "content": "?"},
            {"role": "tool", "tool_call_id": "c1", "content": "A"},
        ],
    },
    {
        "name": "image-before-text",
        "effort": "high",
        "messages": [{"role": "user", "parts": [None, "What is this?"]}],
    },
    {
        "name": "images-between-text-off",
        "effort": "none",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "parts": ["Compare ", None, " with\n", None, None, ""]},
            {"role": "assistant", "content": "Same."},
            {"role": "user", "content": "Sure?"},
        ],
    },
    {
        "name": "images-in-two-turns-with-reasoning-and-tools",
        "effort": "low",
        "tools": [SEARCH],
        "messages": [
            {"role": "user", "parts": [None]},
            {"role": "assistant", "content": "A cat.", "reasoning": "Fur, ears.",
             "tool_calls": [call("c1", "search", '{"query": "cat"}')]},
            {"role": "tool", "tool_call_id": "c1", "content": "Cats."},
            {"role": "user", "parts": [" And ", None, "?\n"]},
        ],
    },
]


def hf_message(m):
    out = {"role": m["role"], "content": m.get("content")}
    if "parts" in m:
        out["content"] = [{"type": "image"} if p is None else {"type": "text", "text": p}
                          for p in m["parts"]]
    if "reasoning" in m:
        out["reasoning_content"] = m["reasoning"]
    if "tool_call_id" in m:
        out["tool_call_id"] = m["tool_call_id"]
    if "tool_calls" in m:
        out["tool_calls"] = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": json.loads(c["arguments_json"])}}
            for c in m["tool_calls"]
        ]
    return out


def main():
    template_path, output_path = sys.argv[1], sys.argv[2]
    template = open(template_path, encoding="utf-8").read()
    cases = []
    for case in CASES:
        tools = [sorted_keys(t) for t in case.get("tools", [])]
        # The tool spec as clients send it: type, function{name, description, parameters}.
        hf_tools = [{"type": "function",
                     "function": {"name": t["name"], "description": t["description"],
                                  "parameters": t["parameters"]}} for t in tools]
        effort = QWEN4_EFFORT[case["effort"]]
        rendered, _ = render_jinja_template(
            conversations=[[hf_message(m) for m in case["messages"]]],
            tools=hf_tools or None,
            chat_template=template,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        cases.append({**case, "tools": tools, "qwen4Effort": effort, "rendered": rendered[0]})
        print("ok", case["name"], len(rendered[0]))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"template": "mlx-community/Qwen4-35B-A3B-4bit-text@a273992c chat_template.jinja",
                   "cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
