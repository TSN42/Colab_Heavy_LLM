"""Unit tests for llama.cpp asset selection, web search safety/parsing, and chat engine orchestration."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colab_heavy_llm.chat_engine import ChatEngine, ServerResponseError, split_reasoning_and_content
from colab_heavy_llm.installer import select_release_assets
from colab_heavy_llm.storage import ConversationStore
from colab_heavy_llm.web_search import WebSearchClient, WebSearchResult, extract_readable_text, is_safe_public_url


class TestInstallerAssetSelection(unittest.TestCase):
    def test_selects_compatible_cuda_and_cudart(self) -> None:
        assets = [
            {"name": "llama-b9000-bin-ubuntu-cuda-13.4-x64.tar.gz", "browser_download_url": "https://ex/13.4"},
            {"name": "cudart-llama-b9000-bin-ubuntu-cuda-13.4-x64.tar.gz", "browser_download_url": "https://ex/rt13.4"},
            {"name": "llama-b9000-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://ex/12.8"},
            {"name": "cudart-llama-b9000-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://ex/rt12.8"},
            {"name": "llama-b9000-bin-ubuntu-cuda-12.4-x64.tar.gz", "browser_download_url": "https://ex/12.4"},
            {"name": "llama-b9000-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://ex/cpu"},
        ]

        # Driver supports up to CUDA 12.9 -> should pick 12.8 (not 13.4) + matching cudart
        main, cudart = select_release_assets(assets, cuda_version="12.9", arch="x64")
        self.assertIsNotNone(main)
        self.assertIsNotNone(cudart)
        assert main is not None and cudart is not None
        self.assertIn("cuda-12.8", main["name"])
        self.assertIn("cudart", cudart["name"])
        self.assertIn("cuda-12.8", cudart["name"])

        # CPU only -> should pick non-CUDA ubuntu archive
        cpu_main, cpu_rt = select_release_assets(assets, cuda_version=None, arch="x64")
        self.assertIsNotNone(cpu_main)
        assert cpu_main is not None
        self.assertEqual(cpu_main["name"], "llama-b9000-bin-ubuntu-x64.tar.gz")
        self.assertIsNone(cpu_rt)


class TestWebSearchSafetyAndParsing(unittest.TestCase):
    def test_url_safety_filter(self) -> None:
        self.assertTrue(is_safe_public_url("https://huggingface.co/unsloth"))
        self.assertFalse(is_safe_public_url("http://127.0.0.1:8080/health"))
        self.assertFalse(is_safe_public_url("http://localhost/admin"))
        self.assertFalse(is_safe_public_url("http://169.254.169.254/latest/meta-data/"))
        self.assertFalse(is_safe_public_url("file:///etc/passwd"))

    def test_html_text_extraction(self) -> None:
        html_doc = (
            "<html><head><style>body{color:red}</style><script>alert(1)</script></head>"
            "<body><main><h1>Title</h1><p>Hello world from Colab.</p></main></body></html>"
        )
        extracted = extract_readable_text(html_doc, max_chars=200)
        self.assertIn("Title", extracted)
        self.assertIn("Hello world from Colab.", extracted)
        self.assertNotIn("alert(1)", extracted)


class _StubWebClient(WebSearchClient):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[str] = []

    def search(self, query: str, max_results: int = 5, timelimit=None, region=None) -> list[WebSearchResult]:
        self.queries.append(query)
        return [
            WebSearchResult(
                title="Colab Docs",
                url="https://colab.research.google.com/",
                snippet="Google AI Pro includes 200 compute units per month.",
            )
        ]


class TestChatEngine(unittest.TestCase):
    def test_split_reasoning_and_content(self) -> None:
        raw = "<think>Step 1: check numbers.\nStep 2: verify.</think>\nFinal answer: 200 CU."
        reasoning, content = split_reasoning_and_content(raw)
        self.assertIn("Step 1", reasoning)
        self.assertEqual(content, "Final answer: 200 CU.")

        # Explicit reasoning field + unclosed think tag
        r2, c2 = split_reasoning_and_content("Partial answer<think>unfinished thought", explicit_reasoning="initial")
        self.assertIn("initial", r2)
        self.assertIn("unfinished thought", r2)
        self.assertEqual(c2, "Partial answer")

    def test_tool_calling_loop_and_autosave(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ConversationStore(local_dir=tmp, drive_mirror_dir=None, model_label="TestMoE", session_id="s1")
            web = _StubWebClient()
            engine = ChatEngine(web_client=web, store=store)

            # First round requests web_search tool, second round produces final answer
            mock_responses: list[dict[str, Any]] = [
                {
                    "content": "",
                    "reasoning": "Need to search live web.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "web_search", "arguments": '{"query": "Google AI Pro Colab CU"}'},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "usage": {"completion_tokens": 20, "prompt_tokens": 50},
                    "timings": {},
                },
                {
                    "content": "<think>Got search result.</think>Google AI Pro includes 200 CU/month.",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "usage": {"completion_tokens": 40, "prompt_tokens": 120},
                    "timings": {"prompt_per_second": 310.5, "predicted_per_second": 12.5},
                },
            ]

            with patch.object(engine, "_stream_completion", side_effect=mock_responses):
                result = engine.send("Google AI ProのCUはいくつ？", web_search_mode="tool_calling", auto_save=True)

            self.assertEqual(web.queries, ["Google AI Pro Colab CU"])
            self.assertEqual(result.assistant_content, "Google AI Pro includes 200 CU/month.")
            self.assertIn("Need to search live web.", result.reasoning_content)
            self.assertIn("Got search result.", result.reasoning_content)
            self.assertEqual(len(result.sources), 1)
            self.assertEqual(result.prompt_tok_per_sec, 310.5)
            self.assertEqual(result.gen_tok_per_sec, 12.5)
            self.assertTrue(Path(result.saved_paths["local_md"]).exists())
            self.assertTrue(Path(result.saved_paths["local_json"]).exists())

    def test_tool_calling_fallback_to_pre_search(self) -> None:
        web = _StubWebClient()
        engine = ChatEngine(web_client=web, store=None)

        call_count = {"n": 0}

        def fake_stream(payload: dict[str, Any], stop_event=None, on_event=None) -> dict[str, Any]:
            call_count["n"] += 1
            if "tools" in payload:
                raise ServerResponseError(400, "tools not supported by template")
            return {
                "content": "Answered with pre-search context.",
                "reasoning": "",
                "tool_calls": [],
                "finish_reason": "stop",
                "usage": {"completion_tokens": 15, "prompt_tokens": 80},
                "timings": {"predicted_per_second": 10.0},
            }

        with patch.object(engine, "_stream_completion", side_effect=fake_stream):
            result = engine.send("最新ニュースを教えて", web_search_mode="tool_calling", auto_save=False)

        self.assertEqual(call_count["n"], 2)
        self.assertEqual(len(web.queries), 1)
        self.assertEqual(result.assistant_content, "Answered with pre-search context.")
        self.assertEqual(len(result.sources), 1)


if __name__ == "__main__":
    unittest.main()
