#!/usr/bin/env python3
"""Unified OpenAI-compatible benchmark suite for Muse Glimmer 1.5 30B engines.

Measures cold/warm TTFT, prefill speed, decode throughput, DFlash acceptance,
and total wall time across 5 standardized workloads:
  1. jp_prose   (Japanese explanation, low reasoning, 256 tok)
  2. jp_math    (Japanese reasoning/math, medium reasoning, 512 tok)
  3. py_code    (Python implementation, low reasoning, 384 tok)
  4. tool_call  (OpenAI function calling, low reasoning, 256 tok)
  5. ctx_16k    (~15k-token context: cold Turn 1 + cached Turn 2)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path


def make_long_context_doc() -> str:
    chunk = (
        "### Module Specification Section {i}\n"
        "このモジュールは Apple Silicon 上のユニファイドメモリ（400 GB/s）における "
        "量子化行列積（Q4_K / Q4_0 / Q8_0）と Speculative Decoding（DFlash-2）の "
        "スケジューリングを管理する。バッチサイズ M=1..8 は単一の 8x8 simdgroup MMA タイル "
        "(rt=1) で処理され、M=9..16 では 2 タイル (rt=2) に切り替わる。\n"
        "```python\n"
        "def schedule_block_{i}(probs: list[float], t_tile1_ms: float = 91.7, t_tile2_ms: float = 138.0) -> int:\n"
        "    surv = 1.0\n"
        "    e7 = 1.0\n"
        "    e15 = 1.0\n"
        "    for idx, p in enumerate(probs[:15]):\n"
        "        surv *= p\n"
        "        if idx < 7:\n"
        "            e7 += surv\n"
        "        e15 += surv\n"
        "    return 15 if (e15 / t_tile2_ms) > (e7 / t_tile1_ms) else 7\n"
        "```\n\n"
    )
    return "".join(chunk.format(i=i) for i in range(1, 76))


def build_cases(include_long: bool = True) -> list[dict]:
    cases = [
        {
            "name": "jp_prose",
            "payload": {
                "temperature": 0.55,
                "top_p": 0.95,
                "seed": 42,
                "max_tokens": 256,
                "reasoning_effort": "low",
                "messages": [
                    {"role": "system", "content": "あなたは簡潔で正確な日本語の技術ライターです。"},
                    {"role": "user", "content": "Apple Silicon のユニファイドメモリがローカル LLM の推論速度に有利な理由と、逆に長文の Prefill が重くなる理由を、初心者にも分かりやすく 3 段落で説明してください。"},
                ],
            },
        },
        {
            "name": "jp_math",
            "payload": {
                "temperature": 0.55,
                "top_p": 0.95,
                "seed": 42,
                "max_tokens": 512,
                "reasoning_effort": "medium",
                "messages": [
                    {"role": "system", "content": "段階的に正確に計算して日本語で答えてください。"},
                    {"role": "user", "content": "ある GPU のメモリ帯域が 400 GB/s、モデルサイズが 15.7 GB とします。バッチサイズ 8 の検証に 91.7 ms、バッチサイズ 16 の検証に 138.0 ms、ドラフト生成に 12.0 ms かかる場合、ドラフト 7 個検証して平均 3.2 個採用されるケースと、ドラフト 15 個検証して平均 5.5 個採用されるケースの実効 tok/s をそれぞれ小数点第 1 位まで求め、どちらが何%速いか比較してください。"},
                ],
            },
        },
        {
            "name": "py_code",
            "payload": {
                "temperature": 0.55,
                "top_p": 0.95,
                "seed": 42,
                "max_tokens": 384,
                "reasoning_effort": "low",
                "messages": [
                    {"role": "system", "content": "You write clean, idiomatic, typed Python 3.12 code with no fluff."},
                    {"role": "user", "content": "Write a thread-safe TTL + LRU cache class in Python 3.12 using collections.OrderedDict and threading.RLock, supporting get, put, delete, stats (hits/misses/evictions), and a short self-test under if __name__ == '__main__'."},
                ],
            },
        },
        {
            "name": "tool_call",
            "payload": {
                "temperature": 0.55,
                "top_p": 0.95,
                "seed": 42,
                "max_tokens": 256,
                "reasoning_effort": "low",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_gpu_metrics",
                            "description": "Fetch current Apple Silicon GPU utilization, memory pressure, and power mode.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "include_thermals": {"type": "boolean", "description": "Include SMC temperature sensors"},
                                    "sample_ms": {"type": "integer", "description": "Sampling window in milliseconds"},
                                },
                                "required": ["include_thermals"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "restart_inference_server",
                            "description": "Restart the local inference server with updated parameters.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "engine": {"type": "string", "enum": ["llama", "muse", "omlx"]},
                                    "draft_n_max": {"type": "integer"},
                                },
                                "required": ["engine"],
                            },
                        },
                    },
                ],
                "messages": [
                    {"role": "system", "content": "Use tools directly whenever asked for live metrics."},
                    {"role": "user", "content": "GPUの使用率と温度センサーを含めて 500ms 窓で計測して。"},
                ],
            },
        },
    ]
    if include_long:
        doc = make_long_context_doc()
        cases.append(
            {
                "name": "ctx_16k_cold",
                "payload": {
                    "temperature": 0.55,
                    "top_p": 0.95,
                    "seed": 42,
                    "max_tokens": 192,
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "system", "content": "以下の設計ドキュメントを正確に参照し、日本語で簡潔に回答してください。\n\n" + doc},
                        {"role": "user", "content": "このドキュメントの最終セクション番号と、schedule_block 関数が 15 を返す数式条件を 2 行で要約してください。"},
                    ],
                },
            }
        )
        cases.append(
            {
                "name": "ctx_16k_warm",
                "payload": {
                    "temperature": 0.55,
                    "top_p": 0.95,
                    "seed": 42,
                    "max_tokens": 192,
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "system", "content": "以下の設計ドキュメントを正確に参照し、日本語で簡潔に回答してください。\n\n" + doc},
                        {"role": "user", "content": "このドキュメントで説明されている M=1..8 と M=9..16 のタイルの違いを 2 行で答えてください。"},
                    ],
                },
            }
        )
    return cases


def run_one(url: str, model: str, case: dict, engine_hint: str, timeout: int) -> dict:
    payload = dict(case["payload"])
    payload["model"] = model
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    if engine_hint == "omlx":
        eff = payload.pop("reasoning_effort", "low")
        payload["chat_template_kwargs"] = {"reasoning_effort": eff}
    elif engine_hint == "muse":
        # muse-inference accepts standard OpenAI fields; pass reasoning_effort if supported
        pass

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Connection": "close"},
    )
    t0 = time.monotonic()
    t_first = None
    content_parts: list[str] = []
    reason_parts: list[str] = []
    tool_calls: list[dict] = []
    timings: dict = {}
    usage: dict = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            chunks += 1
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                tc = delta.get("tool_calls")
                if (c or r or tc) and t_first is None:
                    t_first = time.monotonic() - t0
                if c:
                    content_parts.append(c)
                if r:
                    reason_parts.append(r)
                if tc:
                    tool_calls.extend(tc)

    wall_s = time.monotonic() - t0
    ttft_s = t_first if t_first is not None else wall_s
    decode_s = max(wall_s - ttft_s, 1e-6)

    prompt_tok = usage.get("prompt_tokens") or (timings.get("cache_n", 0) + timings.get("prompt_n", 0))
    comp_tok = usage.get("completion_tokens") or timings.get("predicted_n", 0)
    pp_tps = timings.get("prompt_per_second")
    if pp_tps is None and prompt_tok and ttft_s > 0:
        pp_tps = prompt_tok / ttft_s
    tg_tps = timings.get("predicted_per_second")
    if tg_tps is None and comp_tok > 1:
        tg_tps = (comp_tok - 1) / decode_s
    draft_n = timings.get("draft_n", 0)
    draft_acc = timings.get("draft_n_accepted", 0)
    acc_pct = (100.0 * draft_acc / draft_n) if draft_n else None

    return {
        "name": case["name"],
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3),
        "prompt_tokens": prompt_tok,
        "cache_n": timings.get("cache_n"),
        "prompt_n": timings.get("prompt_n"),
        "completion_tokens": comp_tok,
        "pp_tps": round(pp_tps, 2) if pp_tps is not None else None,
        "tg_tps": round(tg_tps, 2) if tg_tps is not None else None,
        "eff_tps": round(comp_tok / wall_s, 2) if wall_s > 0 else 0.0,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "dflash_acc_pct": round(acc_pct, 1) if acc_pct is not None else None,
        "tool_call_count": len(tool_calls),
        "preview": ("".join(content_parts) or "".join(reason_parts))[:120].replace("\n", " "),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--engine", default="llama", choices=["llama", "muse", "omlx"])
    ap.add_argument("--label", default="run")
    ap.add_argument("--no-long", action="store_true")
    ap.add_argument("--cases", default="", help="Comma-separated subset of case names")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases = build_cases(include_long=not args.no_long)
    if args.cases:
        want = set(args.cases.split(","))
        cases = [c for c in cases if c["name"] in want]

    results = []
    print(f"=== {args.label} ({args.engine} @ {args.url}) ===")
    for c in cases:
        try:
            r = run_one(args.url, args.model, c, args.engine, args.timeout)
        except Exception as e:
            r = {"name": c["name"], "error": str(e)}
        results.append(r)
        if "error" in r:
            print(f"  {r['name']:13s} ERROR: {r['error']}")
        else:
            acc = f"{r['dflash_acc_pct']:4.1f}%" if r["dflash_acc_pct"] is not None else "  n/a"
            pp = f"{r['pp_tps']:6.1f}" if r["pp_tps"] is not None else "   n/a"
            tg = f"{r['tg_tps']:5.1f}" if r["tg_tps"] is not None else "  n/a"
            print(
                f"  {r['name']:13s} wall={r['wall_s']:6.2f}s ttft={r['ttft_s']:5.2f}s "
                f"pp={pp} t/s tg={tg} t/s acc={acc} "
                f"tok={r['completion_tokens']:4d} (cache={r['cache_n']}/new={r['prompt_n']})"
            )

    total_wall = sum(r.get("wall_s", 0.0) for r in results if "error" not in r)
    total_tok = sum(r.get("completion_tokens", 0) for r in results if "error" not in r)
    summary = {
        "label": args.label,
        "engine": args.engine,
        "total_wall_s": round(total_wall, 3),
        "total_completion_tokens": total_tok,
        "results": results,
    }
    print(f"  TOTAL: wall={total_wall:.2f}s, completion_tokens={total_tok}")
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
