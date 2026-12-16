# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the MLC LLM project
"""Qwen3 Hermes-style (JSON-inside-<tool_call>) tool parser for MLC LLM."""

import json
import re
import uuid
from typing import List, Optional, Union

from mlc_llm.protocol.openai_api_protocol import (
    ChatCompletionRequest,
    ChatFunctionCall,
    ChatCompletionMessage,
    ChatTool,
    ChatToolCall,
)
from mlc_llm.serve.tool_parsers.abstract_tool_parser import (
    ToolParser,
    ToolParserManager,
    ExtractedToolCallInformation,
)
from mlc_llm.support import logging
from mlc_llm.tokenizers import Tokenizer

logger = logging.getLogger(__name__)


@ToolParserManager.register_module("qwen3_json")
class Qwen3JsonToolParser(ToolParser):
    """Parser for Qwen3 Instruct Hermes-style tool calls.

    Format:
        <tool_call>
        {"name": "fn", "arguments": {...}}
        </tool_call>
    Multiple calls are allowed. Content before the first <tool_call> is preserved.
    """

    def __init__(self, tokenizer: Tokenizer):
        super().__init__(tokenizer)
        self.tool_call_start = "<tool_call>"
        self.tool_call_end = "</tool_call>"
        self.tool_call_regex = re.compile(
            r"<tool_call>\s*(.*?)\s*</tool_call>",
            re.DOTALL | re.IGNORECASE,
        )
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._emitted_calls: List[dict] = []
        self._emitted_args: List[str] = []

    def _generate_tool_call_id(self) -> str:
        return f"call_{uuid.uuid4().hex[:24]}"

    def render_tools(self, tools: Optional[List[ChatTool]] = None) -> str:
        if not tools:
            return ""
        schemas = []
        for tool in tools:
            fn = getattr(tool, "function", None)
            if fn is None:
                continue
            schema = {
                "name": getattr(fn, "name", "") or "",
                "description": getattr(fn, "description", "") or "",
                "parameters": getattr(fn, "parameters", None) or {},
            }
            schemas.append(json.dumps(schema, ensure_ascii=False))
        return "<tools>\n" + "\n".join(schemas) + "\n</tools>"

    def render_tool_calls(self, tool_calls: List[ChatToolCall]) -> str:
        parts = []
        for tc in tool_calls:
            fn = tc.function
            name = getattr(fn, "name", "") or ""
            args = getattr(fn, "arguments", {}) or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            payload = {"name": name, "arguments": args}
            parts.append(
                f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"
            )
        return "\n".join(parts)

    def _parse_calls(self, text: str) -> List[dict]:
        calls = []
        for m in self.tool_call_regex.findall(text):
            body = m.strip()
            if not body:
                continue
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and "name" in obj:
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            pass
                    calls.append({"name": obj["name"], "arguments": args})
            except json.JSONDecodeError:
                continue
        return calls

    def extract_tool_calls(
        self,
        model_output: str,
        request: Optional[ChatCompletionRequest] = None,
    ) -> ExtractedToolCallInformation:
        if self.tool_call_start not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        try:
            raw = self._parse_calls(model_output)
            if not raw:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )
            tool_calls = [
                ChatToolCall(
                    type="function",
                    id=self._generate_tool_call_id(),
                    function=ChatFunctionCall(
                        name=c["name"],
                        arguments=json.dumps(c["arguments"], ensure_ascii=False),
                    ),
                )
                for c in raw
            ]
            idx = model_output.find(self.tool_call_start)
            content = model_output[:idx].strip() if idx >= 0 else ""
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content=content or None
            )
        except Exception as e:
            logger.warning("Qwen3Hermes extract_tool_calls failed: %s", e)
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: List[int],
        current_token_ids: List[int],
        delta_token_ids: List[int],
        request: Optional[ChatCompletionRequest] = None,
    ) -> Union[ChatCompletionMessage, None]:
        if not previous_text:
            self._reset_streaming_state()
        if not delta_text:
            return None
        if not request or not request.tools or getattr(request, "tool_choice", None) == "none":
            return ChatCompletionMessage(content=delta_text, role="assistant")
        if self.tool_call_start not in current_text:
            return ChatCompletionMessage(content=delta_text, role="assistant")

        current_calls = self._parse_calls(current_text)
        if not current_calls:
            return None

        deltas = []
        for i, call in enumerate(current_calls):
            args_json = json.dumps(call["arguments"], ensure_ascii=False)
            if i >= len(self._emitted_calls):
                deltas.append(
                    ChatToolCall(
                        type="function",
                        index=i,
                        id=self._generate_tool_call_id(),
                        function=ChatFunctionCall(name=call["name"], arguments=args_json),
                    )
                )
                self._emitted_calls.append(call)
                self._emitted_args.append(args_json)
            else:
                prev_args = self._emitted_args[i]
                if args_json != prev_args and args_json.startswith(prev_args):
                    deltas.append(
                        ChatToolCall(
                            type="function",
                            index=i,
                            function=ChatFunctionCall(
                                name=None,
                                arguments=args_json[len(prev_args):],
                            ),
                        )
                    )
                    self._emitted_args[i] = args_json
                    self._emitted_calls[i] = call

        if not deltas:
            return None
        return ChatCompletionMessage(
            role="assistant",
            content=None,
            tool_calls=deltas,
        )
