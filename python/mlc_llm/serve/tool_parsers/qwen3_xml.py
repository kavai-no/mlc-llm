# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the MLC LLM project
"""Qwen3 Coder tool parser for MLC LLM (trimmed streaming)."""

import json
import re
import uuid
from typing import Any, List, Optional, Union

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


@ToolParserManager.register_module("qwen3_xml")
class Qwen3XmlToolParser(ToolParser):
    """Trimmed Qwen3 Coder XML tool parser.

    Non-streaming extraction uses regex. Streaming re-parses the accumulated
    text on each delta and emits only the incremental tool-call delta.
    """

    def __init__(self, tokenizer: Tokenizer):
        super().__init__(tokenizer)
        self.tool_call_start_token = "<tool_call>"
        self.tool_call_end_token = "</tool_call>"
        self.tool_call_prefix = "<function="
        self.function_end_token = "</function>"
        self.parameter_prefix = "<parameter="
        self.parameter_end_token = "</parameter>"

        self.tool_call_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)$",
            re.DOTALL | re.IGNORECASE,
        )
        self.function_regex = re.compile(
            r"<function=([^>]+?)>(.*?)</function>|<function=(.*)$",
            re.DOTALL | re.IGNORECASE,
        )
        self.param_regex = re.compile(
            r"<parameter=([^>]+?)>(.*?)</parameter>",
            re.DOTALL | re.IGNORECASE,
        )

        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._emitted_calls: List[dict] = []  # already-sent full calls
        self._emitted_args: List[str] = []    # already-sent argument JSON per call

    def _generate_tool_call_id(self) -> str:
        return f"call_{uuid.uuid4().hex[:24]}"

    def render_tools(self, tools: Optional[List[ChatTool]] = None) -> str:
        if not tools:
            return ""
        parts = []
        for tool in tools:
            fn = getattr(tool, "function", None)
            if fn is None:
                continue
            name = getattr(fn, "name", "") or ""
            desc = getattr(fn, "description", "") or ""
            params = getattr(fn, "parameters", None)
            parts.append(f'<function>\n<name>{name}</name>\n<description>{desc}</description>\n')
            if params:
                parts.append(f'<parameters>\n{json.dumps(params, ensure_ascii=False)}\n</parameters>\n')
            parts.append('</function>\n')
        return "".join(parts)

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
            parts.append(f'<tool_call>\n<function={name}>\n')
            for k, v in args.items():
                parts.append(f'<parameter={k}>{json.dumps(v, ensure_ascii=False)}</parameter>\n')
            parts.append('</function>\n</tool_call>\n')
        return "".join(parts)

    def _parse_calls(self, text: str) -> List[dict]:
        """Return list of {name, arguments} dicts from XML text."""
        calls = []
        for m in self.tool_call_regex.findall(text):
            body = m[0] or m[1] or ""
            for fm in self.function_regex.findall(body):
                name = fm[0] or fm[2] or ""
                content = fm[1] or ""
                if not name:
                    continue
                args = {}
                for pm in self.param_regex.findall(content):
                    k, v = pm
                    try:
                        args[k] = json.loads(v)
                    except Exception:
                        args[k] = v
                calls.append({"name": name, "arguments": args})
        return calls

    def extract_tool_calls(
        self,
        model_output: str,
        request: Optional[ChatCompletionRequest] = None,
    ) -> ExtractedToolCallInformation:
        if self.tool_call_prefix not in model_output and self.tool_call_start_token not in model_output:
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
                    function=ChatFunctionCall(
                        name=c["name"],
                        arguments=json.dumps(c["arguments"], ensure_ascii=False),
                    ),
                    id=self._generate_tool_call_id(),
                )
                for c in raw
            ]
            # content is everything before the first tool_call tag
            idx = model_output.find(self.tool_call_start_token)
            content = model_output[:idx].strip() if idx >= 0 else ""
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content=content or None
            )
        except Exception as e:
            logger.warning("Qwen extract_tool_calls failed: %s", e)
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
        """Incremental streaming: re-parse accumulated text, emit only new deltas."""
        if not previous_text:
            self._reset_streaming_state()

        if not delta_text:
            return None

        # No tools requested -> plain content
        if not request or not request.tools or getattr(request, "tool_choice", None) == "none":
            return ChatCompletionMessage(content=delta_text, role="assistant")

        # If we have not yet seen a tool-call marker, just stream content
        if self.tool_call_start_token not in current_text and self.tool_call_prefix not in current_text:
            return ChatCompletionMessage(content=delta_text, role="assistant")

        # Re-parse the full accumulated text
        current_calls = self._parse_calls(current_text)
        if not current_calls:
            # Inside a tool-call tag but not yet parseable
            return None

        # Emit only the newly completed or grown calls
        deltas = []
        for i, call in enumerate(current_calls):
            args_json = json.dumps(call["arguments"], ensure_ascii=False)
            if i >= len(self._emitted_calls):
                # brand-new call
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
                    # argument growth
                    deltas.append(
                        ChatToolCall(
                            type="function",
                            index=i,
                            function=ChatFunctionCall(
                                name=None,  # already sent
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
