#!/usr/bin/env python3
"""Lightweight transparent OpenAI-compatible proxy for local Muse Glimmer (llama-server & oMLX).

Features:
- Temporary Chat Slim Mode (`MUSE_TEMP_CHAT_SLIM=1`): detects temporary/scratch chats
  matching `MUSE_SLIM_DIR_MATCH` (`Working directory: .../<pattern>`), trims the
  ~21k-token OpenCode agent/skills/codemode boilerplate down to a concise
  system prompt (preserving `websearch` / `webfetch` tools), turning cold
  148s prefills into ~2s.
- Default sampling (`MUSE_DEFAULT_TEMP=0.55`): applies optimal temperature for
  high DFlash-2 acceptance on Japanese + Code when the client omits it.
- Full-message + tools bidirectional canonicalization of ephemeral coding-agent
  MCP/codemode session IDs (`t3-code-<hex>`, `t3u-<hex>-<server>`), restoring
  both `tool_calls[].function.name` and `arguments` across SSE chunks.
- Serializes background utility calls (`bg=True`, e.g. OpenCode title-gen)
  behind active main requests so they never compete for GPU or evict caches.
- Works seamlessly with BOTH `llama-server` and `oMLX` backends (model name
  mapping, `chat_template_kwargs.reasoning_effort`, live prefill progress on
  llama-server, and fallback SSE Tok/s telemetry from `usage` on oMLX).
"""

import http.client
import json
import os
import queue
import re
import select
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

UPSTREAM_HOST = os.environ.get("MUSE_UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("MUSE_UPSTREAM_PORT", "8080"))
LISTEN_HOST = os.environ.get("MUSE_PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("MUSE_PROXY_PORT", "8081"))
UPSTREAM_ENGINE = os.environ.get("MUSE_ENGINE", "llama").strip().lower()
UPSTREAM_MODEL = os.environ.get("MUSE_UPSTREAM_MODEL", "").strip()
DEFAULT_EFFORT = os.environ.get("MUSE_DEFAULT_EFFORT", "low")
DEFAULT_TEMP_RAW = os.environ.get("MUSE_DEFAULT_TEMP", "0.55").strip()
DEFAULT_TEMP = float(DEFAULT_TEMP_RAW) if DEFAULT_TEMP_RAW else None
PREFILL_DELAY_SEC = float(os.environ.get("MUSE_PREFILL_DELAY", "3.5"))
PREFILL_POLL_SEC = float(os.environ.get("MUSE_PREFILL_POLL", "2.0"))
PREFILL_EMIT_STEP_PCT = int(os.environ.get("MUSE_PREFILL_STEP_PCT", "12"))
PREFILL_EMIT_MAX_GAP_SEC = float(os.environ.get("MUSE_PREFILL_MAX_GAP", "12.0"))
SERVER_LOG_PATH = os.environ.get(
    "MUSE_SERVER_LOG",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.log"),
)
BG_MAX_TOKENS = int(os.environ.get("MUSE_BG_MAX_TOKENS", "96"))
BG_TEMP = float(os.environ.get("MUSE_BG_TEMP", "0.2"))
CANON_TOOLS = os.environ.get("MUSE_CANON_TOOLS", "1") != "0"
TEMP_CHAT_SLIM = os.environ.get("MUSE_TEMP_CHAT_SLIM", "1") != "0"
SLIM_DIR_MATCH = os.environ.get("MUSE_SLIM_DIR_MATCH", "temp-chats").strip()

# Patterns for cleaning previously injected status lines/blocks from history
_FOOTER_RE = re.compile(r"\n*(?:---\n)?\*?⚡ [^\n]*\*?\s*$")
_PREFILL_BLOCK_RE = re.compile(r"```text\n\$ prefill[\s\S]*?```\n*", re.MULTILINE)
_PREFILL_LINE_RE = re.compile(r"^(?:⏳ Prefill:[^\n]*|✅ Prefill done[^\n]*)\n?", re.MULTILINE)
_SERVER_PROGRESS_RE = re.compile(
    r"task\s+(\d+)\s*\|\s*prompt processing,\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([0-9.]+),\s*t\s*=\s*([0-9.]+)\s*s\s*/\s*([0-9.]+)"
)

# Ephemeral coding-agent per-session MCP & codemode server prefixes
_EPHEMERAL_T3_CODE_RE = re.compile(r"(?<![A-Za-z0-9_-])(t3-code)-([0-9a-f]{8,32})(?![0-9a-fA-F-])")
_EPHEMERAL_T3U_RE = re.compile(r"(?<![A-Za-z0-9_-])(t3u)-([0-9a-f]{6,16})-([a-zA-Z][a-zA-Z0-9-]*)")

# Exact detection of ephemeral scratch/temporary chat environment block (never false-triggers on AGENTS.md mention)
_TEMP_CHAT_ENV_RE = (
    re.compile(
        r"(?:Working directory|Workspace root folder)\s*:\s*[^\n]*" + re.escape(SLIM_DIR_MATCH),
        re.IGNORECASE,
    )
    if SLIM_DIR_MATCH
    else None
)

_SLIM_TEMP_CHAT_SYSTEM = (
    "You are a fast, direct, accurate local AI assistant in a private temporary chat.\n"
    "- Respond in concise, direct Japanese (skip filler) unless the user asks for another language.\n"
    "- You have local tools including terminal execution (`bash`), file tools (`read`, `write`, `edit`, `glob`, `grep`), and web lookup (`websearch`, `webfetch`). Use `bash` directly whenever running commands, scripts, or local CLI tools helps answer the request.\n"
    "- When recommending or researching products, tools, or articles, include clickable links.\n"
    "- Privacy: this is a temporary chat — never write to persistent memory or search past transcripts."
)
_SLIM_DROP_TOOL_PREFIXES = ("t3-code-", "t3-code_", "t3u-")
_ENV_LINE_RE = re.compile(
    r"^(?:Working directory|Workspace root folder|Platform|Is directory a git repo)\s*:[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)

# Serialization gate so background title-gen never steals GPU from active main requests
_MAIN_COND = threading.Condition()
_ACTIVE_MAIN_REQS = 0


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    sys.stderr.write(f"[{ts}] {msg}\n")
    sys.stderr.flush()


def is_client_disconnected(sock) -> bool:
    """Non-blocking check for client TCP FIN/RST without consuming valid data."""
    if sock is None:
        return True
    try:
        r, _, x = select.select([sock], [], [sock], 0.0)
    except (OSError, ValueError):
        return True
    if x:
        return True
    if r:
        try:
            data = sock.recv(1, socket.MSG_PEEK)
            return data == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True
    return False


def force_abort_upstream(conn, sock_holder: list, resp_holder: list | None = None) -> None:
    """Immediately send TCP FIN/RST to upstream even while another thread blocks in read()."""
    s = sock_holder[0] if sock_holder else None
    if s is None:
        s = getattr(conn, "sock", None)
    if s is not None:
        try:
            s.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            s.close()
        except Exception:
            pass
    if resp_holder and resp_holder[0] is not None:
        try:
            resp_holder[0].close()
        except Exception:
            pass
    try:
        conn.close()
    except Exception:
        pass


def start_disconnect_watcher(
    client_sock,
    done_ev: threading.Event,
    cancelled_ev: threading.Event,
    on_cancel,
) -> threading.Thread:
    """Watch client_sock via select() and invoke on_cancel() immediately on client close."""

    def _watch():
        while not done_ev.is_set():
            if client_sock is None:
                cancelled_ev.set()
                on_cancel()
                return
            try:
                r, _, x = select.select([client_sock], [], [client_sock], 0.15)
            except (OSError, ValueError):
                if not done_ev.is_set():
                    cancelled_ev.set()
                    on_cancel()
                return
            if done_ev.is_set():
                return
            if x:
                cancelled_ev.set()
                on_cancel()
                return
            if r:
                try:
                    data = client_sock.recv(1, socket.MSG_PEEK)
                    if data == b"":
                        cancelled_ev.set()
                        on_cancel()
                        return
                    # Unexpected unread bytes; avoid busy-loop
                    done_ev.wait(0.15)
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    cancelled_ev.set()
                    on_cancel()
                    return

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return t


def strip_injected_text(text: str) -> str:
    if not text:
        return text
    cleaned = _PREFILL_BLOCK_RE.sub("", text)
    cleaned = _PREFILL_LINE_RE.sub("", cleaned)
    cleaned = _FOOTER_RE.sub("", cleaned)
    return cleaned.strip() if cleaned != text and not text.startswith(" ") else cleaned


def clean_messages(messages) -> None:
    if not isinstance(messages, list):
        return
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "assistant":
            continue
        if isinstance(msg.get("content"), str):
            msg["content"] = strip_injected_text(msg["content"])
        elif isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    part["text"] = strip_injected_text(part["text"])
        if isinstance(msg.get("reasoning_content"), str):
            msg["reasoning_content"] = strip_injected_text(msg["reasoning_content"])


def _get_tool_name(tool: dict) -> str:
    if not isinstance(tool, dict):
        return ""
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    if isinstance(tool.get("name"), str):
        return tool["name"]
    return ""


def _set_tool_name(tool: dict, new_name: str) -> None:
    if not isinstance(tool, dict):
        return
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        fn["name"] = new_name
    elif isinstance(tool.get("name"), str):
        tool["name"] = new_name


def _extract_msg_text(msg: dict) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            p.get("text", "")
            for p in c
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def maybe_slim_temp_chat(payload: dict) -> bool:
    """In ephemeral scratch/temporary chats, replace ~21k OpenCode agent boilerplate with a slim prompt."""
    if not TEMP_CHAT_SLIM:
        return False
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return False

    sys_indices = [
        i for i, m in enumerate(messages)
        if isinstance(m, dict) and m.get("role") in ("system", "developer")
    ]
    if not sys_indices:
        return False

    combined_sys = "\n".join(_extract_msg_text(messages[i]) for i in sys_indices)
    # Only slim large OpenCode temporary-chat system prompts
    if _TEMP_CHAT_ENV_RE is None or len(combined_sys) < 4000 or not _TEMP_CHAT_ENV_RE.search(combined_sys):
        return False

    # Keep only the first system message with slim instructions + workspace metadata; drop extra system chunks
    env_lines = [m.group(0).strip() for m in _ENV_LINE_RE.finditer(combined_sys)]
    slim_sys = _SLIM_TEMP_CHAT_SYSTEM
    if env_lines:
        seen_env = list(dict.fromkeys(env_lines))
        slim_sys = slim_sys + "\n\nEnvironment:\n" + "\n".join(seen_env)
    first_idx = sys_indices[0]
    messages[first_idx] = {"role": "system", "content": slim_sys}
    for idx in reversed(sys_indices[1:]):
        messages.pop(idx)

    # Keep all core built-in tools (bash, read, write, edit, glob, grep, websearch, webfetch, etc.)
    # and strip only heavy ephemeral MCP server tools (t3-code-*, t3u-*) that bloat prefill.
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        kept = [
            t
            for t in tools
            if not _get_tool_name(t).lower().startswith(_SLIM_DROP_TOOL_PREFIXES)
        ]
        if kept:
            payload["tools"] = kept
        else:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)

    return True


def _collect_ephemeral_prefixes(text: str, canon_to_orig: dict, collisions: set) -> None:
    if not text or ("t3-code-" not in text and "t3u-" not in text):
        return
    for m in _EPHEMERAL_T3_CODE_RE.finditer(text):
        orig = f"{m.group(1)}-{m.group(2)}"
        canon = m.group(1)
        prev = canon_to_orig.get(canon)
        if prev is not None and prev != orig:
            collisions.add(canon)
        else:
            canon_to_orig[canon] = orig
    for m in _EPHEMERAL_T3U_RE.finditer(text):
        orig = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        canon = f"{m.group(1)}-{m.group(3)}"
        prev = canon_to_orig.get(canon)
        if prev is not None and prev != orig:
            collisions.add(canon)
        else:
            canon_to_orig[canon] = orig


def _replace_orig_with_canon(text: str, orig_to_canon_sorted: list[tuple[str, str]]) -> str:
    if not text or not orig_to_canon_sorted:
        return text
    if "t3-code-" not in text and "t3u-" not in text:
        return text
    for orig, canon in orig_to_canon_sorted:
        if orig in text:
            text = text.replace(orig, canon)
    return text


def _build_restore_regex(canon_to_orig: dict[str, str]):
    if not canon_to_orig:
        return None
    keys = sorted(canon_to_orig.keys(), key=len, reverse=True)
    pat = r"(?<![A-Za-z0-9_-])(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z0-9-])"
    return re.compile(pat)


def restore_prefixes_in_text(text: str, canon_to_orig: dict[str, str], restore_re=None) -> str:
    if not text or not canon_to_orig:
        return text
    if "t3-code" not in text and "t3u-" not in text:
        return text
    rx = restore_re or _build_restore_regex(canon_to_orig)
    if rx is None:
        return text
    return rx.sub(lambda m: canon_to_orig[m.group(1)], text)


def canonicalize_request(payload: dict) -> dict[str, str]:
    """Strip ephemeral session hex IDs across tools & messages and sort tools deterministically."""
    if not CANON_TOOLS:
        return {}

    canon_to_orig: dict[str, str] = {}
    collisions: set[str] = set()

    tools = payload.get("tools")
    if isinstance(tools, list):
        for tool in tools:
            _collect_ephemeral_prefixes(_get_tool_name(tool), canon_to_orig, collisions)
            if isinstance(tool, dict):
                fn = tool.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("description"), str):
                    _collect_ephemeral_prefixes(fn["description"], canon_to_orig, collisions)

    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            c = msg.get("content")
            if isinstance(c, str):
                _collect_ephemeral_prefixes(c, canon_to_orig, collisions)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        _collect_ephemeral_prefixes(part["text"], canon_to_orig, collisions)
            if isinstance(msg.get("reasoning_content"), str):
                _collect_ephemeral_prefixes(msg["reasoning_content"], canon_to_orig, collisions)
            if isinstance(msg.get("name"), str):
                _collect_ephemeral_prefixes(msg["name"], canon_to_orig, collisions)
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if isinstance(fn.get("name"), str):
                            _collect_ephemeral_prefixes(fn["name"], canon_to_orig, collisions)
                        if isinstance(fn.get("arguments"), str):
                            _collect_ephemeral_prefixes(fn["arguments"], canon_to_orig, collisions)

    for k in collisions:
        canon_to_orig.pop(k, None)

    orig_to_canon_sorted = sorted(
        [(orig, canon) for canon, orig in canon_to_orig.items()],
        key=lambda kv: -len(kv[0]),
    )

    if isinstance(tools, list) and tools:
        if orig_to_canon_sorted:
            for tool in tools:
                orig_name = _get_tool_name(tool)
                if orig_name:
                    new_name = _replace_orig_with_canon(orig_name, orig_to_canon_sorted)
                    if new_name != orig_name:
                        _set_tool_name(tool, new_name)
                if isinstance(tool, dict):
                    fn = tool.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("description"), str):
                        fn["description"] = _replace_orig_with_canon(fn["description"], orig_to_canon_sorted)
        tools.sort(key=lambda t: (str(t.get("type", "")) if isinstance(t, dict) else "", _get_tool_name(t)))

    if not orig_to_canon_sorted:
        return {}

    tc_opt = payload.get("tool_choice")
    if isinstance(tc_opt, dict):
        fn = tc_opt.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            fn["name"] = _replace_orig_with_canon(fn["name"], orig_to_canon_sorted)
        elif isinstance(tc_opt.get("name"), str):
            tc_opt["name"] = _replace_orig_with_canon(tc_opt["name"], orig_to_canon_sorted)

    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            c = msg.get("content")
            if isinstance(c, str):
                msg["content"] = _replace_orig_with_canon(c, orig_to_canon_sorted)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"] = _replace_orig_with_canon(part["text"], orig_to_canon_sorted)
            if isinstance(msg.get("reasoning_content"), str):
                msg["reasoning_content"] = _replace_orig_with_canon(msg["reasoning_content"], orig_to_canon_sorted)
            if isinstance(msg.get("name"), str):
                msg["name"] = _replace_orig_with_canon(msg["name"], orig_to_canon_sorted)
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if isinstance(fn.get("name"), str):
                            fn["name"] = _replace_orig_with_canon(fn["name"], orig_to_canon_sorted)
                        if isinstance(fn.get("arguments"), str):
                            fn["arguments"] = _replace_orig_with_canon(fn["arguments"], orig_to_canon_sorted)

    return canon_to_orig


def restore_prefixes_in_response(obj: dict, canon_to_orig: dict[str, str]) -> None:
    if not canon_to_orig or not isinstance(obj, dict):
        return
    rx = _build_restore_regex(canon_to_orig)
    for ch in obj.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str):
                    fn["name"] = restore_prefixes_in_text(fn["name"], canon_to_orig, rx)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = restore_prefixes_in_text(fn["arguments"], canon_to_orig, rx)


class _BoundedStreamReplacer:
    """Streaming boundary-safe text replacer with prefix-aware tail buffering.

    Only holds trailing characters that could actually be the start (or middle) of a
    canonicalized prefix key (e.g. `t3-code`, `t3u-...`), so ordinary tool names like
    `bash` and normal JSON arguments stream through immediately with zero buffering.
    """

    def __init__(self, canon_to_orig: dict[str, str], restore_re):
        self.canon_to_orig = canon_to_orig
        self.restore_re = restore_re
        self.keys = sorted(canon_to_orig.keys(), key=len, reverse=True)
        self.max_key_len = max((len(k) for k in self.keys), default=0)
        self.buf = ""

    def _safe_cut(self, text: str) -> int:
        if not self.keys or not text:
            return len(text)
        max_check = min(len(text), self.max_key_len + 1)
        for keep in range(max_check, 0, -1):
            tail = text[-keep:]
            if any(k.startswith(tail) for k in self.keys):
                return len(text) - keep
            if tail in self.canon_to_orig:
                return len(text) - keep
        return len(text)

    def feed(self, piece: str) -> str:
        if not piece:
            return ""
        self.buf += piece
        cut = self._safe_cut(self.buf)
        if cut <= 0:
            return ""
        safe = self.buf[:cut]
        self.buf = self.buf[cut:]
        return restore_prefixes_in_text(safe, self.canon_to_orig, self.restore_re)

    def flush(self) -> str:
        if not self.buf:
            return ""
        out = restore_prefixes_in_text(self.buf, self.canon_to_orig, self.restore_re)
        self.buf = ""
        return out


class StreamToolRestorer:
    """Restores canonicalized MCP/codemode prefixes in SSE tool_calls (both name and arguments)."""

    def __init__(self, canon_to_orig: dict[str, str]):
        self.canon_to_orig = canon_to_orig
        self.restore_re = _build_restore_regex(canon_to_orig)
        self.name_replacers: dict[int, _BoundedStreamReplacer] = {}
        self.arg_replacers: dict[int, _BoundedStreamReplacer] = {}
        self.last_template: dict | None = None

    def _make_flush_chunks(self) -> list[dict]:
        if not self.last_template:
            self.name_replacers.clear()
            self.arg_replacers.clear()
            return []
        tcs = []
        all_indices = sorted(set(self.name_replacers.keys()) | set(self.arg_replacers.keys()))
        for idx in all_indices:
            fn = {}
            nr = self.name_replacers.get(idx)
            if nr:
                rem_n = nr.flush()
                if rem_n:
                    fn["name"] = rem_n
            ar = self.arg_replacers.get(idx)
            if ar:
                rem_a = ar.flush()
                if rem_a:
                    fn["arguments"] = rem_a
            if fn:
                tcs.append({"index": idx, "function": fn})
        self.name_replacers.clear()
        self.arg_replacers.clear()
        if not tcs:
            return []
        wrapper = {
            "id": self.last_template.get("id", f"chatcmpl-proxy-{int(time.time())}"),
            "object": "chat.completion.chunk",
            "created": self.last_template.get("created", int(time.time())),
            "model": self.last_template.get("model", "muse-glimmer-1.5-30b"),
            "choices": [{"index": 0, "delta": {"tool_calls": tcs}, "finish_reason": None}],
        }
        return [wrapper]

    def process_chunk(self, obj: dict) -> tuple[list[dict], bool]:
        if not self.canon_to_orig:
            return [obj], False

        choices = obj.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            flushed = self._make_flush_chunks()
            return flushed + [obj], bool(flushed)

        self.last_template = obj
        ch0 = choices[0]
        delta = ch0.get("delta")
        if not isinstance(delta, dict):
            flushed = self._make_flush_chunks()
            return flushed + [obj], bool(flushed)

        tcs = delta.get("tool_calls")
        if not isinstance(tcs, list) or not tcs:
            if ch0.get("finish_reason") is not None:
                flushed = self._make_flush_chunks()
                return flushed + [obj], bool(flushed)
            return [obj], False

        modified = False
        keep_tcs = []

        for tc in tcs:
            if not isinstance(tc, dict):
                keep_tcs.append(tc)
                continue
            idx = int(tc.get("index", 0))
            fn = tc.get("function")
            if not isinstance(fn, dict):
                keep_tcs.append(tc)
                continue

            has_id_or_type = bool(tc.get("id") or tc.get("type"))
            name_piece = fn.get("name")
            args_piece = fn.get("arguments")

            if isinstance(name_piece, str) and name_piece:
                if has_id_or_type and not any(k.startswith(name_piece) and k != name_piece for k in self.canon_to_orig):
                    out_name = restore_prefixes_in_text(name_piece, self.canon_to_orig, self.restore_re)
                else:
                    nr = self.name_replacers.setdefault(idx, _BoundedStreamReplacer(self.canon_to_orig, self.restore_re))
                    out_name = nr.feed(name_piece)
                    if isinstance(args_piece, str) and args_piece != "":
                        out_name += nr.flush()
                if out_name != name_piece:
                    modified = True
                if out_name:
                    fn["name"] = out_name
                else:
                    del fn["name"]
            elif isinstance(args_piece, str) and args_piece != "" and idx in self.name_replacers:
                out_name = self.name_replacers[idx].flush()
                if out_name:
                    fn["name"] = out_name
                    modified = True

            if isinstance(args_piece, str) and args_piece != "":
                ar = self.arg_replacers.setdefault(idx, _BoundedStreamReplacer(self.canon_to_orig, self.restore_re))
                out_args = ar.feed(args_piece)
                if out_args != args_piece:
                    modified = True
                if out_args:
                    fn["arguments"] = out_args
                elif has_id_or_type:
                    fn["arguments"] = ""
                else:
                    del fn["arguments"]

            if fn or has_id_or_type:
                keep_tcs.append(tc)
            else:
                modified = True

        ready: list[dict] = []
        if keep_tcs:
            delta["tool_calls"] = keep_tcs
            ready.append(obj)
        elif ch0.get("finish_reason") is not None:
            delta.pop("tool_calls", None)
            ready.extend(self._make_flush_chunks())
            ready.append(obj)
            modified = True
            return ready, modified

        if ch0.get("finish_reason") is not None:
            flushed = self._make_flush_chunks()
            if flushed:
                ready = flushed + ready
                modified = True

        return ready, modified

    def flush_pending(self) -> list[dict]:
        return self._make_flush_chunks()


def is_background_utility_request(payload: dict) -> bool:
    """Detect OpenCode background title/summary generation requests."""
    if payload.get("tools"):
        return False
    messages = payload.get("messages") or []
    if not messages:
        return False
    sys_texts = []
    for m in messages[:2]:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        sys_texts.append(_extract_msg_text(m))
    joined = "\n".join(sys_texts).lower()
    markers = (
        "title",
        "headline",
        "summarize this conversation",
        "brief summary",
    )
    return any(k in joined for k in markers)


def fmt_k(n: int) -> str:
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def fmt_eta(sec: float) -> str:
    s = max(0, int(round(sec)))
    if s >= 60:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s}s"


def read_task_progress_from_log(task_id: int) -> tuple[float, float] | None:
    """Read latest (progress, avg_tps) for llama-server task_id from server.log tail."""
    if not task_id or not SERVER_LOG_PATH:
        return None
    try:
        with open(SERVER_LOG_PATH, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 8192))
            chunk = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    found = None
    for m in _SERVER_PROGRESS_RE.finditer(chunk):
        if int(m.group(1)) == task_id:
            found = (float(m.group(3)), float(m.group(5)))
    return found


def format_prefill_bar_line(
    proc: int,
    total_new: int | None,
    tps: float | None,
    done: bool = False,
) -> str:
    """Format a compact <=36-char monospace cmd progress line (never wraps on mobile)."""
    tps_s = f"{int(round(tps)):3d}t/s" if (tps is not None and tps > 0) else "   -- "
    if total_new and total_new > 0:
        ratio = 1.0 if done else max(0.0, min(0.99, proc / total_new))
        pct = 100 if done else int(round(ratio * 100))
        filled = 10 if done else min(10, int(round(ratio * 10)))
        bar = "█" * filled + "░" * (10 - filled)
        tok_s = f"{fmt_k(total_new if done else proc):>5s}"
        if done:
            tail = "  done"
        elif tps and tps > 1.0:
            tail = f"{fmt_eta((total_new - proc) / tps):>6s}"
        else:
            tail = "    --"
        return f"[{bar}] {pct:3d}% {tok_s} {tps_s}{tail}\n"
    tok_s = f"{fmt_k(proc):>5s}"
    tail = "  done" if done else ""
    return f"  {tok_s} tok  {tps_s}{tail}\n"


def format_stats(
    timings: dict | None,
    usage: dict | None,
    wall_sec: float,
    ttft_sec: float | None = None,
    slimmed: bool = False,
) -> str:
    parts = []
    if isinstance(timings, dict) and timings:
        pred_tps = timings.get("predicted_per_second")
        pred_n = int(timings.get("predicted_n") or 0)
        prompt_tps = timings.get("prompt_per_second")
        prompt_n = int(timings.get("prompt_n") or 0)
        cache_n = int(timings.get("cache_n") or 0)
        draft_n = int(timings.get("draft_n") or 0)
        draft_acc = int(timings.get("draft_n_accepted") or 0)

        if isinstance(pred_tps, (int, float)) and pred_n > 0:
            parts.append(f"{pred_tps:.1f} tok/s ({pred_n} tok)")
        elif pred_n > 0:
            parts.append(f"{pred_n} tok")

        if isinstance(prompt_tps, (int, float)) and prompt_n > 0:
            if cache_n > 0:
                parts.append(f"prefill {prompt_tps:.0f} tok/s (cache {fmt_k(cache_n)} + new {fmt_k(prompt_n)})")
            else:
                parts.append(f"prefill {prompt_tps:.0f} tok/s ({fmt_k(prompt_n)} tok)")
        elif cache_n > 0:
            parts.append(f"cache {fmt_k(cache_n)}")

        if draft_n > 0:
            pct = 100.0 * draft_acc / draft_n
            parts.append(f"DFlash {pct:.0f}%")
    elif isinstance(usage, dict) and usage:
        comp_n = int(usage.get("completion_tokens") or 0)
        prompt_tot = int(usage.get("prompt_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cache_n = int(details.get("cached_tokens") or 0)
        new_n = max(0, prompt_tot - cache_n)

        # Direct tok/s if engine supplies it, else derive from measured decode span
        gen_tps = (
            usage.get("generation_tokens_per_second")
            or usage.get("generation_tps")
            or usage.get("completion_tokens_per_second")
        )
        if not isinstance(gen_tps, (int, float)) and comp_n > 0:
            dec_sec = (wall_sec - ttft_sec) if (ttft_sec is not None and wall_sec > ttft_sec + 0.05) else wall_sec
            if dec_sec > 0.05:
                gen_tps = comp_n / dec_sec
        if isinstance(gen_tps, (int, float)) and comp_n > 0:
            parts.append(f"{gen_tps:.1f} tok/s ({comp_n} tok)")
        elif comp_n > 0:
            parts.append(f"{comp_n} tok")

        if prompt_tot > 0:
            pp_tps = usage.get("prompt_tps") or usage.get("prompt_tokens_per_second")
            if not isinstance(pp_tps, (int, float)) and ttft_sec and ttft_sec > 0.05 and new_n > 0:
                pp_tps = new_n / ttft_sec
            if cache_n > 0:
                if isinstance(pp_tps, (int, float)) and new_n > 0:
                    parts.append(f"prefill {pp_tps:.0f} tok/s (cache {fmt_k(cache_n)} + new {fmt_k(new_n)})")
                else:
                    parts.append(f"cache {fmt_k(cache_n)} + new {fmt_k(new_n)}")
            elif isinstance(pp_tps, (int, float)):
                parts.append(f"prefill {pp_tps:.0f} tok/s ({fmt_k(prompt_tot)} tok)")
            else:
                parts.append(f"prompt {fmt_k(prompt_tot)} tok")

    if slimmed:
        parts.append("temp-slim")

    if wall_sec >= 0.5 and parts:
        parts.append(f"{wall_sec:.1f}s")

    if not parts:
        return ""
    return "⚡ " + " · ".join(parts)


def query_slots():
    if UPSTREAM_ENGINE != "llama":
        return None
    conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=2.0)
    try:
        conn.request("GET", "/slots")
        resp = conn.getresponse()
        if resp.status == 200:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        pass
    finally:
        conn.close()
    return None


def make_sse_chunk(template: dict, delta: dict) -> bytes:
    chunk = {
        "id": template.get("id", f"chatcmpl-proxy-{int(time.time())}"),
        "object": "chat.completion.chunk",
        "created": template.get("created", int(time.time())),
        "model": template.get("model", "muse-glimmer-1.5-30b"),
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _safe_send_bytes(self, status: int, reason: str, headers_list: list, data: bytes) -> None:
        self.close_connection = True
        try:
            self.send_response(status, reason)
            for k, v in headers_list:
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _forward_raw(self, method: str):
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length > 0 else None
        headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in ("host", "content-length", "connection", "accept-encoding")
        }
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=600)
        try:
            conn.request(method, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            hdrs = [
                (k, v)
                for k, v in resp.getheaders()
                if k.lower() not in ("transfer-encoding", "connection", "content-length")
            ]
            self._safe_send_bytes(resp.status, resp.reason, hdrs, data)
        except Exception as e:
            err = json.dumps({"error": {"message": f"upstream error: {e}"}}).encode("utf-8")
            self._safe_send_bytes(502, "Bad Gateway", [("Content-Type", "application/json")], err)
        finally:
            conn.close()

    def do_GET(self):
        if self.path == "/proxy-health":
            data = json.dumps(
                {
                    "status": "ok",
                    "engine": UPSTREAM_ENGINE,
                    "upstream": f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}",
                    "upstream_model": UPSTREAM_MODEL or None,
                    "canon_tools": CANON_TOOLS,
                    "temp_chat_slim": TEMP_CHAT_SLIM,
                    "default_temp": DEFAULT_TEMP,
                }
            ).encode()
            self._safe_send_bytes(200, "OK", [("Content-Type", "application/json")], data)
            return
        self._forward_raw("GET")

    def do_OPTIONS(self):
        self._forward_raw("OPTIONS")

    def do_POST(self):
        global _ACTIVE_MAIN_REQS
        path_only = urlsplit(self.path).path
        if path_only not in ("/v1/chat/completions", "/chat/completions"):
            self._forward_raw("POST")
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._forward_raw("POST")
            return

        client_model = payload.get("model", "muse-glimmer-1.5-30b")
        clean_messages(payload.get("messages"))
        slimmed = maybe_slim_temp_chat(payload)
        canon_to_orig = canonicalize_request(payload)

        # Normalize reasoningEffort -> reasoning_effort
        if "reasoningEffort" in payload and "reasoning_effort" not in payload:
            payload["reasoning_effort"] = payload.pop("reasoningEffort")
        else:
            payload.pop("reasoningEffort", None)

        bg_utility = is_background_utility_request(payload)
        if bg_utility:
            payload["reasoning_effort"] = "low"
            if UPSTREAM_ENGINE == "llama":
                payload["cache_prompt"] = False
            payload["temperature"] = BG_TEMP
            cur_max = payload.get("max_tokens")
            if not isinstance(cur_max, int) or cur_max <= 0 or cur_max > BG_MAX_TOKENS:
                payload["max_tokens"] = BG_MAX_TOKENS
        else:
            if not payload.get("reasoning_effort"):
                payload["reasoning_effort"] = DEFAULT_EFFORT
            if payload.get("temperature") is None and DEFAULT_TEMP is not None:
                payload["temperature"] = DEFAULT_TEMP
            if payload.get("top_p") is None:
                payload["top_p"] = 0.95
            if payload.get("top_k") is None:
                payload["top_k"] = 64

        # Backend-specific adaptations
        if UPSTREAM_MODEL:
            payload["model"] = UPSTREAM_MODEL
        if UPSTREAM_ENGINE == "omlx":
            effort_val = payload.get("reasoning_effort") or DEFAULT_EFFORT
            ctk = payload.get("chat_template_kwargs")
            if not isinstance(ctk, dict):
                ctk = {}
            ctk.setdefault("reasoning_effort", effort_val)
            payload["chat_template_kwargs"] = ctk
        if UPSTREAM_ENGINE in ("omlx", "muse"):
            if payload.get("stream"):
                sopt = payload.get("stream_options")
                if not isinstance(sopt, dict):
                    sopt = {}
                sopt.setdefault("include_usage", True)
                payload["stream_options"] = sopt

        is_stream = bool(payload.get("stream"))
        effort = payload.get("reasoning_effort")
        temp_val = payload.get("temperature")
        n_msgs = len(payload.get("messages") or [])
        tools_list = payload.get("tools") or []
        n_tools = len(tools_list) if isinstance(tools_list, list) else 0
        log(
            f"REQ engine={UPSTREAM_ENGINE} stream={is_stream} effort={effort} temp={temp_val} "
            f"msgs={n_msgs} tools={n_tools} canon={len(canon_to_orig)} slim={slimmed} bg={bg_utility}"
        )

        # Defer background utility calls (title-gen) while a main request is active
        if bg_utility:
            with _MAIN_COND:
                waited = False
                while _ACTIVE_MAIN_REQS > 0:
                    if is_client_disconnected(self.connection):
                        log("BG cancelled by client while waiting")
                        return
                    if not waited:
                        log("BG deferred until active main request finishes")
                        waited = True
                    _MAIN_COND.wait(timeout=0.25)
            if is_client_disconnected(self.connection):
                log("BG cancelled by client before dispatch")
                return
        else:
            with _MAIN_COND:
                _ACTIVE_MAIN_REQS += 1

        try:
            out_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in ("host", "content-length", "connection", "accept-encoding")
            }
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(out_body))
            headers["Connection"] = "close"

            if not is_stream:
                self._handle_non_stream(out_body, headers, bg_utility, canon_to_orig, client_model, slimmed)
            else:
                self._handle_stream(
                    out_body,
                    headers,
                    bg_utility,
                    client_model,
                    canon_to_orig,
                    slimmed,
                )
        finally:
            if not bg_utility:
                with _MAIN_COND:
                    _ACTIVE_MAIN_REQS = max(0, _ACTIVE_MAIN_REQS - 1)
                    if _ACTIVE_MAIN_REQS == 0:
                        _MAIN_COND.notify_all()

    def _handle_non_stream(
        self,
        out_body: bytes,
        headers: dict,
        bg_utility: bool,
        canon_to_orig: dict,
        client_model: str,
        slimmed: bool,
    ):
        t0 = time.monotonic()
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=1200)
        sock_holder: list = [None]
        resp_holder: list = [None]
        done_ev = threading.Event()
        cancelled_ev = threading.Event()

        def abort_now():
            force_abort_upstream(conn, sock_holder, resp_holder)

        try:
            conn.connect()
            sock_holder[0] = conn.sock
            start_disconnect_watcher(self.connection, done_ev, cancelled_ev, abort_now)
            conn.request("POST", self.path, body=out_body, headers=headers)
            resp = conn.getresponse()
            resp_holder[0] = resp
            data = resp.read()
            if cancelled_ev.is_set():
                log(f"CANCELLED (non-stream) by client after {time.monotonic() - t0:.1f}s")
                return
            if resp.status == 200:
                try:
                    obj = json.loads(data.decode("utf-8"))
                    changed = False
                    if UPSTREAM_MODEL and obj.get("model") != client_model:
                        obj["model"] = client_model
                        changed = True
                    if canon_to_orig:
                        restore_prefixes_in_response(obj, canon_to_orig)
                        changed = True
                    if not bg_utility:
                        stats = format_stats(
                            obj.get("timings"),
                            obj.get("usage"),
                            time.monotonic() - t0,
                            slimmed=slimmed,
                        )
                        choices = obj.get("choices") or []
                        if stats and choices:
                            ch = choices[0]
                            msg = ch.get("message") or {}
                            if ch.get("finish_reason") == "tool_calls":
                                rc = msg.get("reasoning_content") or ""
                                msg["reasoning_content"] = (rc + "\n\n" + stats).lstrip("\n")
                            else:
                                ct = msg.get("content") or ""
                                msg["content"] = (ct + f"\n\n---\n*{stats}*").lstrip("\n")
                            changed = True
                    if changed:
                        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                except Exception:
                    pass
            hdrs = [
                (k, v)
                for k, v in resp.getheaders()
                if k.lower() not in ("transfer-encoding", "connection", "content-length")
            ]
            self._safe_send_bytes(resp.status, resp.reason, hdrs, data)
        except Exception as e:
            if cancelled_ev.is_set():
                log(f"CANCELLED (non-stream) by client after {time.monotonic() - t0:.1f}s")
                return
            err = json.dumps({"error": {"message": f"upstream error: {e}"}}).encode("utf-8")
            self._safe_send_bytes(502, "Bad Gateway", [("Content-Type", "application/json")], err)
        finally:
            done_ev.set()
            abort_now()

    def _handle_stream(
        self,
        out_body: bytes,
        headers: dict,
        bg_utility: bool,
        model_name: str,
        canon_to_orig: dict,
        slimmed: bool,
    ):
        t0 = time.monotonic()
        ttft_sec: float | None = None
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=1200)
        sock_holder: list = [None]
        resp_holder: list = [None]
        ev_q: "queue.Queue[object]" = queue.Queue()
        stop_ev = threading.Event()
        cancelled_ev = threading.Event()

        def abort_now():
            stop_ev.set()
            force_abort_upstream(conn, sock_holder, resp_holder)
            ev_q.put(("cancelled", None))

        try:
            conn.connect()
            sock_holder[0] = conn.sock
            start_disconnect_watcher(self.connection, stop_ev, cancelled_ev, abort_now)
            conn.request("POST", self.path, body=out_body, headers=headers)
            resp = conn.getresponse()
            resp_holder[0] = resp
        except Exception as e:
            stop_ev.set()
            force_abort_upstream(conn, sock_holder, resp_holder)
            if cancelled_ev.is_set():
                log(f"CANCELLED during prefill after {time.monotonic() - t0:.1f}s")
                return
            err = json.dumps({"error": {"message": f"upstream error: {e}"}}).encode("utf-8")
            self._safe_send_bytes(502, "Bad Gateway", [("Content-Type", "application/json")], err)
            return

        if cancelled_ev.is_set():
            stop_ev.set()
            force_abort_upstream(conn, sock_holder, resp_holder)
            log(f"CANCELLED during prefill after {time.monotonic() - t0:.1f}s")
            return

        if resp.status != 200:
            data = resp.read()
            stop_ev.set()
            force_abort_upstream(conn, sock_holder, resp_holder)
            self._safe_send_bytes(
                resp.status,
                resp.reason,
                [("Content-Type", resp.getheader("Content-Type", "application/json"))],
                data,
            )
            return

        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, OSError):
            cancelled_ev.set()
            stop_ev.set()
            force_abort_upstream(conn, sock_holder, resp_holder)
            log(f"CANCELLED before stream headers after {time.monotonic() - t0:.1f}s")
            return

        first_token_ev = threading.Event()
        sent_role_lock = threading.Lock()
        state = {
            "sent_role": False,
            "emitted_prefill": False,
            "prefill_fence_open": False,
            "prefill_last_proc": 0,
            "prefill_last_total_new": None,
            "prefill_last_tps": None,
            "template": {
                "id": f"chatcmpl-local-{int(time.time())}",
                "created": int(time.time()),
                "model": model_name,
            },
        }
        tc_restorer = StreamToolRestorer(canon_to_orig)

        def upstream_reader():
            try:
                while True:
                    line = resp.fp.readline()
                    if not line:
                        break
                    ev_q.put(("line", line))
            except Exception as exc:
                ev_q.put(("err", exc))
            finally:
                ev_q.put(("eof", None))

        def prefill_watcher():
            if bg_utility or UPSTREAM_ENGINE != "llama":
                return
            if stop_ev.wait(PREFILL_DELAY_SEC):
                return
            last_proc = -1
            last_emitted_pct = -999
            last_emit_t = 0.0
            header_emitted = False
            prev_proc = 0
            prev_t = time.monotonic()
            while not stop_ev.is_set() and not first_token_ev.is_set():
                slots = query_slots()
                if slots:
                    candidates = [
                        s for s in slots
                        if s.get("is_processing")
                        and int(s.get("n_prompt_tokens") or 0) > 0
                        and int(s.get("n_prompt_tokens_processed") or 0) < int(s.get("n_prompt_tokens") or 0)
                    ]
                    if candidates:
                        s = max(candidates, key=lambda x: int(x.get("n_prompt_tokens") or 0))
                        proc = int(s.get("n_prompt_tokens_processed") or 0)
                        cache = int(s.get("n_prompt_tokens_cache") or 0)
                        task_id = int(s.get("id_task") or 0)
                        if proc != last_proc and proc > 0:
                            now = time.monotonic()
                            dt = max(now - prev_t, 0.1)
                            inst_tps = (proc - prev_proc) / dt if (prev_proc > 0 and proc > prev_proc) else None
                            total_new: int | None = None
                            avg_tps: float | None = inst_tps
                            prog_info = read_task_progress_from_log(task_id)
                            if prog_info:
                                f_prog, log_tps = prog_info
                                if log_tps > 0:
                                    avg_tps = log_tps
                                if 0.005 < f_prog <= 1.0:
                                    est_total = max(cache + proc, int(round((cache + proc) / f_prog)))
                                    total_new = max(proc, est_total - cache)

                            # Wait briefly for llama-server's first 3s progress log so line 1 already has total/bar/ETA
                            if not header_emitted and total_new is None and (now - t0) < (PREFILL_DELAY_SEC + 3.0):
                                last_proc = proc
                                prev_proc = proc
                                prev_t = now
                                continue

                            pct = int(round(100.0 * proc / total_new)) if (total_new and total_new > 0) else None
                            should_emit = (
                                not header_emitted
                                or (pct is not None and pct - last_emitted_pct >= PREFILL_EMIT_STEP_PCT)
                                or (now - last_emit_t >= PREFILL_EMIT_MAX_GAP_SEC)
                            )
                            if should_emit:
                                prefix = ""
                                if not header_emitted:
                                    if total_new:
                                        hdr = (
                                            f"$ prefill +{fmt_k(total_new)} (cache {fmt_k(cache)})"
                                            if cache > 0
                                            else f"$ prefill {fmt_k(total_new)} (cache 0)"
                                        )
                                    else:
                                        hdr = f"$ prefill (cache {fmt_k(cache)})" if cache > 0 else "$ prefill"
                                    prefix = f"```text\n{hdr}\n"
                                    header_emitted = True
                                line = format_prefill_bar_line(proc, total_new, avg_tps, done=False)
                                ev_q.put(("prefill", (prefix + line, proc, total_new, avg_tps)))
                                last_emit_t = now
                                if pct is not None:
                                    last_emitted_pct = pct
                            last_proc = proc
                            prev_proc = proc
                            prev_t = now
                if stop_ev.wait(PREFILL_POLL_SEC):
                    return

        t_read = threading.Thread(target=upstream_reader, daemon=True)
        t_poll = threading.Thread(target=prefill_watcher, daemon=True)
        t_read.start()
        t_poll.start()

        buffered_finish_raw = None
        buffered_finish_reason = None
        saw_tool_calls = False
        stats_injected = False
        latest_timings = None
        latest_usage = None

        def write_raw(raw: bytes) -> bool:
            if cancelled_ev.is_set():
                return False
            try:
                self.wfile.write(raw)
                self.wfile.flush()
                return True
            except Exception:
                cancelled_ev.set()
                abort_now()
                return False

        def close_prefill_fence() -> bool:
            if not state["prefill_fence_open"]:
                return True
            state["prefill_fence_open"] = False
            done_line = format_prefill_bar_line(
                state["prefill_last_proc"],
                state["prefill_last_total_new"],
                state["prefill_last_tps"],
                done=True,
            )
            return write_raw(make_sse_chunk(state["template"], {"reasoning_content": done_line + "```\n\n"}))

        def flush_finish_with_stats():
            nonlocal buffered_finish_raw, stats_injected
            if not close_prefill_fence():
                return False
            for pending_obj in tc_restorer.flush_pending():
                if not write_raw(f"data: {json.dumps(pending_obj, ensure_ascii=False)}\n\n".encode("utf-8")):
                    return False
            if buffered_finish_raw is None:
                return True
            if not bg_utility and not stats_injected and (latest_timings or latest_usage):
                stats_str = format_stats(
                    latest_timings,
                    latest_usage,
                    time.monotonic() - t0,
                    ttft_sec=ttft_sec,
                    slimmed=slimmed,
                )
                if stats_str:
                    log(f"DONE {stats_str}")
                    if buffered_finish_reason == "tool_calls" or saw_tool_calls:
                        delta = {"reasoning_content": f"\n\n{stats_str}"}
                    else:
                        delta = {"content": f"\n\n---\n*{stats_str}*"}
                    if not write_raw(make_sse_chunk(state["template"], delta)):
                        return False
                    stats_injected = True
            ok = write_raw(buffered_finish_raw)
            buffered_finish_raw = None
            return ok

        try:
            while True:
                kind, val = ev_q.get()
                if kind == "cancelled":
                    break
                if kind == "eof":
                    if not cancelled_ev.is_set():
                        flush_finish_with_stats()
                    break
                if kind == "err":
                    break
                if kind == "prefill":
                    if first_token_ev.is_set():
                        continue
                    msg_txt, p_proc, p_tot, p_tps = val
                    with sent_role_lock:
                        if not state["sent_role"]:
                            if not write_raw(make_sse_chunk(state["template"], {"role": "assistant", "content": None})):
                                break
                            state["sent_role"] = True
                        state["emitted_prefill"] = True
                        state["prefill_fence_open"] = True
                        state["prefill_last_proc"] = p_proc
                        if p_tot:
                            state["prefill_last_total_new"] = p_tot
                        if p_tps:
                            state["prefill_last_tps"] = p_tps
                    if not write_raw(make_sse_chunk(state["template"], {"reasoning_content": msg_txt})):
                        break
                    continue

                line: bytes = val
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped == b"data: [DONE]":
                    if not flush_finish_with_stats():
                        break
                    write_raw(b"data: [DONE]\n\n")
                    break
                if not stripped.startswith(b"data: "):
                    if not write_raw(line):
                        break
                    continue

                payload_bytes = stripped[6:]
                try:
                    obj = json.loads(payload_bytes.decode("utf-8"))
                except Exception:
                    if not write_raw(stripped + b"\n\n"):
                        break
                    continue

                remapped_model = False
                if UPSTREAM_MODEL and obj.get("model") != model_name:
                    obj["model"] = model_name
                    remapped_model = True

                if obj.get("id"):
                    state["template"]["id"] = obj["id"]
                if obj.get("created"):
                    state["template"]["created"] = obj["created"]
                if obj.get("model"):
                    state["template"]["model"] = obj["model"]

                if isinstance(obj.get("timings"), dict):
                    latest_timings = obj["timings"]
                if isinstance(obj.get("usage"), dict):
                    latest_usage = obj["usage"]

                ready_objs, was_modified = tc_restorer.process_chunk(obj)
                if remapped_model:
                    was_modified = True
                failed = False

                for cur_obj in ready_objs:
                    cur_raw = (
                        f"data: {json.dumps(cur_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                        if was_modified or len(ready_objs) > 1
                        else stripped + b"\n\n"
                    )
                    choices = cur_obj.get("choices") or []
                    if choices:
                        ch0 = choices[0]
                        delta = ch0.get("delta") or {}
                        finish = ch0.get("finish_reason")

                        if delta.get("tool_calls"):
                            saw_tool_calls = True

                        has_real_delta = bool(
                            delta.get("content")
                            or delta.get("reasoning_content")
                            or delta.get("tool_calls")
                        )

                        if delta.get("role") == "assistant" and not has_real_delta and finish is None:
                            with sent_role_lock:
                                if state["sent_role"]:
                                    continue
                                state["sent_role"] = True
                            if not write_raw(cur_raw):
                                failed = True
                                break
                            continue

                        if has_real_delta and not first_token_ev.is_set():
                            ttft_sec = time.monotonic() - t0
                            first_token_ev.set()
                            if state["prefill_fence_open"]:
                                if not close_prefill_fence():
                                    failed = True
                                    break

                        if finish is not None:
                            first_token_ev.set()
                            buffered_finish_reason = finish
                            buffered_finish_raw = cur_raw
                            if latest_timings is not None:
                                if not flush_finish_with_stats():
                                    failed = True
                                    break
                            continue

                        if not write_raw(cur_raw):
                            failed = True
                            break
                    else:
                        # Usage-only final chunk (e.g. oMLX / OpenAI include_usage) arrives after finish_reason
                        if not flush_finish_with_stats():
                            failed = True
                            break
                        if not write_raw(cur_raw):
                            failed = True
                            break

                if failed:
                    break
        finally:
            stop_ev.set()
            first_token_ev.set()
            force_abort_upstream(conn, sock_holder, resp_holder)
            if cancelled_ev.is_set():
                log(f"CANCELLED during stream after {time.monotonic() - t0:.1f}s")


def main():
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)

    def handle_sig(signum, frame):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)
    log(
        f"muse-glimmer stats_proxy listening on http://{LISTEN_HOST}:{LISTEN_PORT} "
        f"-> http://{UPSTREAM_HOST}:{UPSTREAM_PORT} "
        f"(engine={UPSTREAM_ENGINE}, effort={DEFAULT_EFFORT}, temp={DEFAULT_TEMP}, "
        f"canon={CANON_TOOLS}, temp_slim={TEMP_CHAT_SLIM})"
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
