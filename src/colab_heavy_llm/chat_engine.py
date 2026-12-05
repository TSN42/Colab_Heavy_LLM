"""Streaming OpenAI-compatible chat engine with Web Search (Tool Calling & Pre-search) and auto-save."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from .storage import ConversationStore
from .web_search import (
    WEB_TOOLS_SCHEMA,
    WebSearchClient,
    WebSearchResult,
    format_search_results_markdown,
)

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>(.*?)</(?:think|thought)>", re.DOTALL | re.IGNORECASE)


@dataclass
class ChatTurnResult:
    """Structured result of one completed assistant turn."""

    user_message: str
    assistant_content: str
    reasoning_content: str
    sources: list[dict[str, str]] = field(default_factory=list)
    tool_logs: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    prompt_tok_per_sec: float = 0.0
    gen_tok_per_sec: float = 0.0
    saved_paths: dict[str, str] = field(default_factory=dict)


def split_reasoning_and_content(
    content: str,
    explicit_reasoning: str = "",
) -> tuple[str, str]:
    """Separate `<think>...</think>` reasoning blocks from final visible answer."""
    extracted: list[str] = []
    if explicit_reasoning.strip():
        extracted.append(explicit_reasoning.strip())

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            extracted.append(inner)
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, content)

    # Handle an unclosed <think> tag if generation was truncated or stopped early
    open_match = re.search(r"<(?:think|thought)>", cleaned, re.IGNORECASE)
    if open_match:
        before = cleaned[: open_match.start()]
        after = cleaned[open_match.end() :].strip()
        if after:
            extracted.append(after)
        cleaned = before

    reasoning = "\n\n".join(extracted).strip()
    return reasoning, cleaned.strip()


class ServerResponseError(RuntimeError):
    """Raised when llama-server returns a non-2xx HTTP response."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class ChatEngine:
    """Talks to local `llama-server` with streaming, web search, cancellation, and auto-save."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        system_prompt: str = (
            "You are a deeply analytical, accurate, and helpful AI assistant running locally on high-memory hardware. "
            "Prioritize depth, clarity, and factual precision over brevity. "
            "When web search results are available, cite sources clearly with URLs and distinguish verified facts from assumptions."
        ),
        web_client: Optional[WebSearchClient] = None,
        store: Optional[ConversationStore] = None,
        session_metadata: Optional[dict[str, Any]] = None,
        read_timeout: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.web_client = web_client or WebSearchClient()
        self.store = store
        self.session_metadata = dict(session_metadata or {})
        self.read_timeout = read_timeout

        self.messages: list[dict[str, Any]] = []
        self.turns: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.messages.clear()
        self.turns.clear()

    def _execute_tool(
        self,
        name: str,
        arguments_json: str,
        collected_sources: list[dict[str, str]],
        tool_logs: list[str],
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> str:
        try:
            args = json.loads(arguments_json) if arguments_json.strip() else {}
        except json.JSONDecodeError:
            args = {}

        if name == "web_search":
            query = str(args.get("query", "")).strip()
            max_results = int(args.get("max_results", 5) or 5)
            timelimit = args.get("timelimit") or None
            msg = f"Searching web: `{query}`"
            tool_logs.append(msg)
            if on_event:
                on_event({"type": "status", "text": msg})

            try:
                results = self.web_client.search(query=query, max_results=max_results, timelimit=timelimit)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"Web search error: {exc}"
                tool_logs.append(err_msg)
                return err_msg

            for res in results:
                entry = {"title": res.title, "url": res.url, "snippet": res.snippet}
                if entry["url"] not in {s["url"] for s in collected_sources}:
                    collected_sources.append(entry)
            return format_search_results_markdown(query, results)

        if name == "fetch_webpage":
            url = str(args.get("url", "")).strip()
            max_chars = int(args.get("max_chars", 6000) or 6000)
            msg = f"Reading webpage: {url}"
            tool_logs.append(msg)
            if on_event:
                on_event({"type": "status", "text": msg})
            return self.web_client.fetch_webpage(url=url, max_chars=max_chars)

        return f"Unknown tool: {name}"

    def _stream_completion(
        self,
        payload: dict[str, Any],
        stop_event: Optional[threading.Event] = None,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        """Call `/v1/chat/completions` with SSE streaming and assemble content, reasoning, and tool calls."""
        import httpx

        timeout = httpx.Timeout(connect=15.0, read=self.read_timeout, write=30.0, pool=15.0)
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        finish_reason: Optional[str] = None

        with httpx.Client(timeout=timeout) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json={**payload, "stream": True, "stream_options": {"include_usage": True}},
            ) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise ServerResponseError(
                        resp.status_code,
                        f"llama-server returned {resp.status_code}: {body[:500]}",
                    )

                for raw_line in resp.iter_lines():
                    if stop_event and stop_event.is_set():
                        finish_reason = "cancelled"
                        break
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    if isinstance(chunk.get("timings"), dict):
                        timings = chunk["timings"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

                    delta = choice.get("delta") or {}

                    r_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if r_delta:
                        reasoning_parts.append(r_delta)
                        if on_event:
                            on_event({"type": "reasoning_delta", "text": r_delta})

                    c_delta = delta.get("content") or ""
                    if c_delta:
                        content_parts.append(c_delta)
                        if on_event:
                            on_event({"type": "content_delta", "text": c_delta})

                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{idx}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]

        ordered_tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
        return {
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": ordered_tool_calls,
            "finish_reason": finish_reason,
            "usage": usage,
            "timings": timings,
        }

    def send(
        self,
        user_message: str,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        web_search_mode: str = "tool_calling",  # "off" | "tool_calling" | "pre_search"
        max_tool_rounds: int = 3,
        auto_save: bool = True,
        mirror_to_drive: bool = True,
        stop_event: Optional[threading.Event] = None,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> ChatTurnResult:
        """Send a user message, run optional web search loop, stream output, and auto-save."""
        start_ts = time.monotonic()
        collected_sources: list[dict[str, str]] = []
        tool_logs: list[str] = []

        # Build working message sequence
        working_messages: list[dict[str, Any]] = []
        if self.system_prompt.strip():
            working_messages.append({"role": "system", "content": self.system_prompt.strip()})
        working_messages.extend(self.messages)

        user_prompt_for_model = user_message.strip()

        # Pre-search mode: guaranteed web grounding even for models without native tool calling
        if web_search_mode == "pre_search":
            if on_event:
                on_event({"type": "status", "text": f"Pre-searching web: `{user_prompt_for_model[:80]}`"})
            try:
                results: list[WebSearchResult] = self.web_client.search(user_prompt_for_model, max_results=5)
                for res in results:
                    collected_sources.append({"title": res.title, "url": res.url, "snippet": res.snippet})
                tool_logs.append(f"Pre-search returned {len(results)} result(s).")
                search_context = format_search_results_markdown(user_prompt_for_model, results)
                user_prompt_for_model = (
                    f"{user_prompt_for_model}\n\n"
                    f"---\n"
                    f"Reference web search results retrieved right now:\n{search_context}\n"
                    f"---\n"
                    f"Use these results when relevant and include source URLs."
                )
            except Exception as exc:  # noqa: BLE001
                tool_logs.append(f"Pre-search skipped due to error: {exc}")

        working_messages.append({"role": "user", "content": user_prompt_for_model})

        all_reasoning: list[str] = []
        final_content = ""
        total_completion_tokens = 0
        total_prompt_tokens = 0
        prompt_tok_per_sec = 0.0
        gen_tok_per_sec = 0.0

        use_tools = web_search_mode == "tool_calling"
        rounds = (max_tool_rounds + 1) if use_tools else 1

        for round_idx in range(rounds):
            payload: dict[str, Any] = {
                "messages": working_messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
            if use_tools and round_idx < max_tool_rounds:
                payload["tools"] = WEB_TOOLS_SCHEMA
                payload["tool_choice"] = "auto"

            try:
                res = self._stream_completion(payload, stop_event=stop_event, on_event=on_event)
            except ServerResponseError as exc:
                # Some GGUF chat templates reject `tools`; gracefully fall back to pre-search once.
                if use_tools and round_idx == 0 and exc.status_code in {400, 422, 500}:
                    tool_logs.append("Model template rejected native tool calling; falling back to pre-search.")
                    if on_event:
                        on_event({"type": "status", "text": "Tool calling unsupported by template; falling back to pre-search..."})
                    return self.send(
                        user_message=user_message,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        web_search_mode="pre_search",
                        max_tool_rounds=0,
                        auto_save=auto_save,
                        mirror_to_drive=mirror_to_drive,
                        stop_event=stop_event,
                        on_event=on_event,
                    )
                raise

            usage = res.get("usage") or {}
            timings = res.get("timings") or {}
            total_completion_tokens += int(usage.get("completion_tokens", 0) or timings.get("predicted_n", 0) or 0)
            total_prompt_tokens += int(usage.get("prompt_tokens", 0) or timings.get("prompt_n", 0) or 0)
            if timings.get("prompt_per_second"):
                prompt_tok_per_sec = float(timings["prompt_per_second"])
            if timings.get("predicted_per_second"):
                gen_tok_per_sec = float(timings["predicted_per_second"])

            r_part, c_part = split_reasoning_and_content(res["content"], res["reasoning"])
            if r_part:
                all_reasoning.append(r_part)

            tool_calls = res.get("tool_calls") or []
            if use_tools and tool_calls and round_idx < max_tool_rounds and not (stop_event and stop_event.is_set()):
                working_messages.append(
                    {
                        "role": "assistant",
                        "content": res["content"] or None,
                        "tool_calls": tool_calls,
                    }
                )
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tool_output = self._execute_tool(
                        name=fn.get("name", ""),
                        arguments_json=fn.get("arguments", "{}"),
                        collected_sources=collected_sources,
                        tool_logs=tool_logs,
                        on_event=on_event,
                    )
                    working_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_0"),
                            "content": tool_output,
                        }
                    )
                continue

            final_content = c_part
            break

        elapsed = round(time.monotonic() - start_ts, 2)
        if gen_tok_per_sec <= 0 and total_completion_tokens > 0 and elapsed > 0:
            gen_tok_per_sec = round(total_completion_tokens / elapsed, 2)

        full_reasoning = "\n\n---\n\n".join(all_reasoning).strip()

        # Append clean conversation turn to history (without bulky raw search snippets)
        self.messages.append({"role": "user", "content": user_message.strip()})
        self.messages.append({"role": "assistant", "content": final_content})

        turn_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user": user_message.strip(),
            "reasoning": full_reasoning,
            "assistant": final_content,
            "sources": collected_sources,
            "tool_logs": tool_logs,
            "stats": {
                "elapsed_sec": elapsed,
                "completion_tokens": total_completion_tokens,
                "prompt_tokens": total_prompt_tokens,
                "prompt_tok_per_sec": round(prompt_tok_per_sec, 2),
                "gen_tok_per_sec": round(gen_tok_per_sec, 2),
            },
        }
        self.turns.append(turn_record)

        saved_paths: dict[str, str] = {}
        if auto_save and self.store is not None:
            saved_paths = self.store.save(
                turns=self.turns,
                metadata=self.session_metadata,
                mirror_to_drive=mirror_to_drive,
            )

        return ChatTurnResult(
            user_message=user_message.strip(),
            assistant_content=final_content,
            reasoning_content=full_reasoning,
            sources=collected_sources,
            tool_logs=tool_logs,
            elapsed_sec=elapsed,
            completion_tokens=total_completion_tokens,
            prompt_tokens=total_prompt_tokens,
            prompt_tok_per_sec=round(prompt_tok_per_sec, 2),
            gen_tok_per_sec=round(gen_tok_per_sec, 2),
            saved_paths=saved_paths,
        )
