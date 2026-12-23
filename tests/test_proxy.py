#!/usr/bin/env python3
"""Unit tests for proxy/stats_proxy.py."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("stats_proxy", ROOT / "proxy" / "stats_proxy.py")
assert spec and spec.loader
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


class TestStatsProxy(unittest.TestCase):
    def test_canonicalize_and_restore_tools_and_messages(self):
        payload = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "t3u-deadbeef-desktop_click",
                        "description": "Click via t3u-deadbeef-desktop",
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "t3-code-0123456789abcdef_status",
                        "description": "Status via t3-code-0123456789abcdef",
                    },
                },
            ],
            "messages": [
                {
                    "role": "system",
                    "content": "Connected servers: t3-code-0123456789abcdef and t3u-deadbeef-desktop.",
                },
                {"role": "user", "content": "Check status."},
            ],
        }
        mapping = sp.canonicalize_request(payload)
        self.assertEqual(mapping["t3-code"], "t3-code-0123456789abcdef")
        self.assertEqual(mapping["t3u-desktop"], "t3u-deadbeef-desktop")
        # Tools sorted deterministically after canonicalization
        self.assertEqual(payload["tools"][0]["function"]["name"], "t3-code_status")
        self.assertEqual(payload["tools"][1]["function"]["name"], "t3u-desktop_click")
        self.assertNotIn("0123456789abcdef", payload["messages"][0]["content"])
        self.assertNotIn("deadbeef", payload["messages"][0]["content"])

        # Non-streaming response restoration (both name and arguments)
        resp = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "t3-code_status",
                                    "arguments": '{"server":"t3u-desktop"}',
                                }
                            }
                        ]
                    }
                }
            ]
        }
        sp.restore_prefixes_in_response(resp, mapping)
        fn = resp["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "t3-code-0123456789abcdef_status")
        self.assertEqual(fn["arguments"], '{"server":"t3u-deadbeef-desktop"}')

    def test_streaming_tool_restorer_split_chunks(self):
        mapping = {
            "t3-code": "t3-code-aaaa1111bbbb2222",
            "t3u-driver": "t3u-99887766-driver",
        }
        restorer = sp.StreamToolRestorer(mapping)
        # Split prefixes awkwardly across SSE deltas
        deltas = [
            {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "t3-co"}}]},
            {"tool_calls": [{"index": 0, "function": {"name": "de_get_"}}]},
            {"tool_calls": [{"index": 0, "function": {"name": "info", "arguments": '{"target":"t3u-dri'}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": 'ver_panel"}'}}]},
        ]
        emitted_names = []
        emitted_args = []
        for d in deltas:
            chunks, _ = restorer.process_chunk(
                {"id": "x", "created": 1, "model": "m", "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
            )
            for c in chunks:
                for tc in (c["choices"][0]["delta"].get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        emitted_names.append(fn["name"])
                    if fn.get("arguments"):
                        emitted_args.append(fn["arguments"])
        for c in restorer.flush_pending():
            for tc in (c["choices"][0]["delta"].get("tool_calls") or []):
                fn = tc.get("function") or {}
                if fn.get("name"):
                    emitted_names.append(fn["name"])
                if fn.get("arguments"):
                    emitted_args.append(fn["arguments"])

        self.assertEqual("".join(emitted_names), "t3-code-aaaa1111bbbb2222_get_info")
        self.assertEqual("".join(emitted_args), '{"target":"t3u-99887766-driver_panel"}')

    def test_temp_chat_slim_no_false_positives(self):
        big_boilerplate = "x" * 5000
        # Normal workspace that merely mentions temp-chats in instructions must NOT be slimmed
        normal = {
            "messages": [
                {
                    "role": "system",
                    "content": big_boilerplate
                    + "\nWorking directory: /workspace/my-app\nNote: never log temp-chats.",
                },
                {"role": "user", "content": "hi"},
            ],
            "tools": [{"type": "function", "function": {"name": "edit_file"}}],
        }
        self.assertFalse(sp.maybe_slim_temp_chat(normal))
        self.assertEqual(len(normal["tools"]), 1)

        # Actual scratch/temp-chats workspace IS slimmed, preserving built-in tools (bash, read, websearch)
        # while dropping heavy ephemeral MCP tools (t3-code-*, t3u-*)
        temp = {
            "messages": [
                {
                    "role": "system",
                    "content": big_boilerplate + "\nWorking directory: /scratch/my-temp-chats/session-1\nPlatform: darwin\n",
                },
                {"role": "user", "content": "hi"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "bash"}},
                {"type": "function", "function": {"name": "read"}},
                {"type": "function", "function": {"name": "websearch"}},
                {"type": "function", "function": {"name": "t3-code-0123456789abcdef_status"}},
                {"type": "function", "function": {"name": "t3u-deadbeef-cua-driver_click"}},
            ],
        }
        self.assertTrue(sp.maybe_slim_temp_chat(temp))
        self.assertEqual([t["function"]["name"] for t in temp["tools"]], ["bash", "read", "websearch"])
        self.assertIn("Working directory: /scratch/my-temp-chats/session-1", temp["messages"][0]["content"])

    def test_streaming_tool_restorer_preserves_short_builtin_first_chunk(self):
        mapping = {
            "t3-code": "t3-code-aaaa1111bbbb2222",
            "t3u-cua-driver": "t3u-99887766-cua-driver",
        }
        restorer = sp.StreamToolRestorer(mapping)
        # Initial SSE chunk for `bash` must keep function.name AND function.arguments immediately
        c1, _ = restorer.process_chunk(
            {
                "id": "x",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_bash", "type": "function", "function": {"name": "bash", "arguments": "{"}}
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
        self.assertEqual(len(c1), 1)
        tc0 = c1[0]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual(tc0["id"], "call_bash")
        self.assertEqual(tc0["function"]["name"], "bash")
        self.assertEqual(tc0["function"]["arguments"], "{")

        # Even with empty initial arguments string, function.name must stay on chunk 1
        restorer2 = sp.StreamToolRestorer(mapping)
        c2, _ = restorer2.process_chunk(
            {
                "id": "x",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_bash2", "type": "function", "function": {"name": "bash", "arguments": ""}}
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
        tc2 = c2[0]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual(tc2["function"]["name"], "bash")
        self.assertEqual(tc2["function"]["arguments"], "")

    def test_bg_utility_detection_and_stats_format(self):
        bg = {
            "messages": [
                {"role": "system", "content": "Generate a concise title for this conversation."},
                {"role": "user", "content": "Hello"},
            ]
        }
        self.assertTrue(sp.is_background_utility_request(bg))
        line = sp.format_stats(
            timings={
                "predicted_per_second": 46.1,
                "predicted_n": 512,
                "prompt_per_second": 170.9,
                "prompt_n": 250,
                "cache_n": 41,
                "draft_n": 400,
                "draft_n_accepted": 230,
            },
            usage=None,
            wall_sec=12.56,
        )
        self.assertIn("46.1 tok/s", line)
        self.assertIn("DFlash 58%", line)

        # Usage-only fallback (ExecuTorch / oMLX)
        line_usage = sp.format_stats(
            timings=None,
            usage={
                "prompt_tokens": 18803,
                "completion_tokens": 105,
                "prompt_tokens_details": {"cached_tokens": 18772},
            },
            wall_sec=3.71,
            ttft_sec=0.68,
        )
        self.assertIn("cache 18.8k", line_usage)
        self.assertIn("tok/s", line_usage)

    def test_cmd_prefill_bar_format_and_strip(self):
        line_mid = sp.format_prefill_bar_line(4864, 24320, 189.6, done=False)
        line_done = sp.format_prefill_bar_line(24320, 24320, 165.0, done=True)
        self.assertIn("[██░░░░░░░░]", line_mid)
        self.assertIn("20%", line_mid)
        self.assertIn("190t/s", line_mid)
        self.assertLessEqual(len(line_mid.rstrip("\n")), 38)
        self.assertIn("[██████████] 100%", line_done)
        self.assertIn("done", line_done)
        self.assertLessEqual(len(line_done.rstrip("\n")), 38)

        # History cleaner must strip the entire fenced prefill block cleanly
        raw = f"```text\n$ prefill 24.3k (cache 0)\n{line_mid}{line_done}```\n\nActual model thought."
        self.assertEqual(sp.strip_injected_text(raw), "Actual model thought.")

    def test_client_disconnect_watcher_propagates_immediately(self):
        import socket
        import threading

        a, b = socket.socketpair()
        done_ev = threading.Event()
        cancelled_ev = threading.Event()
        aborted = threading.Event()
        try:
            self.assertFalse(sp.is_client_disconnected(a))
            sp.start_disconnect_watcher(a, done_ev, cancelled_ev, aborted.set)
            b.shutdown(socket.SHUT_RDWR)
            b.close()
            self.assertTrue(aborted.wait(timeout=1.5), "Disconnect watcher did not fire promptly")
            self.assertTrue(cancelled_ev.is_set())
            self.assertTrue(sp.is_client_disconnected(a))
        finally:
            done_ev.set()
            a.close()


if __name__ == "__main__":
    unittest.main()
