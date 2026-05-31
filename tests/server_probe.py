"""
Server-side validation probe for the FP8 KV-cache vLLM server.

Sends greedy (temperature=0) completions to a running vLLM server and reports
the generated text, token count, and timing. Used for:
- V5 functional check (coherent output)
- V6 BF16-vs-FP8 comparison (run against two servers / two ports, diff the text)
- V7 MTP sanity (output coherent with speculative decoding active)

Usage:
    python tests/server_probe.py --port 8008 [--max-tokens 128]
"""
import argparse
import json
import time
import urllib.request

PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the nth Fibonacci number.",
    "What is 17 * 23? Show your reasoning step by step.",
]


def complete(host, port, prompt, max_tokens):
    url = f"http://{host}:{port}/v1/chat/completions"
    body = json.dumps({
        "model": "Qwen/Qwen3.6-27B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": 0,
    }).encode()
    req = urllib.request.Request(url, data=body,
                                headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    dt = time.time() - t0
    choice = resp["choices"][0]["message"]
    text = choice.get("content") or choice.get("reasoning_content") or ""
    usage = resp.get("usage", {})
    return text, usage, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    for i, p in enumerate(PROMPTS):
        text, usage, dt = complete(args.host, args.port, p, args.max_tokens)
        ct = usage.get("completion_tokens", 0)
        tps = ct / dt if dt > 0 else 0
        print(f"\n=== PROMPT {i+1}: {p}")
        print(f"--- OUTPUT ({ct} tok, {dt:.2f}s, {tps:.1f} tok/s):")
        print(text[:800])
    print("\nDONE")


if __name__ == "__main__":
    main()
