"""
Capture greedy (temperature=0) generations + decode latency from a running vLLM
server, for BF16-vs-FP8 comparison (V6) and a simple latency probe (V9).

Usage:
    python tests/compare_capture.py --port 8008 --out /tmp/fp8.json [--max-tokens 200]
    # ... restart server in the other dtype ...
    python tests/compare_capture.py --port 8008 --out /tmp/bf16.json
    python tests/compare_capture.py --diff /tmp/bf16.json /tmp/fp8.json
"""
import argparse
import json
import time
import urllib.request

PROMPTS = [
    "What is 17 * 23? Reply with just the number, nothing else.",
    "Name the capital of France. One word.",
    "Complete the sequence: 2, 4, 8, 16,",
    "Write the first line of a haiku about winter.",
    "What is the chemical symbol for gold? One word.",
    "List the first 5 prime numbers, comma separated.",
]


def gen(host, port, prompt, max_tokens):
    url = f"http://{host}:{port}/v1/chat/completions"
    body = json.dumps({
        "model": "Qwen/Qwen3.6-27B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": max_tokens, "seed": 0,
        # Disable qwen3 "thinking" so greedy outputs are short and directly comparable.
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(url, data=body,
                                headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    dt = time.time() - t0
    m = resp["choices"][0]["message"]
    text = (m.get("content") or "") + (m.get("reasoning_content") or "")
    ct = resp.get("usage", {}).get("completion_tokens", 0)
    return {"text": text, "completion_tokens": ct,
            "latency_s": round(dt, 3),
            "tok_per_s": round(ct / dt, 2) if dt > 0 else 0}


def capture(host, port, out, max_tokens):
    results = {}
    for p in PROMPTS:
        results[p] = gen(host, port, p, max_tokens)
        print(f"[{results[p]['tok_per_s']:.1f} tok/s, {results[p]['completion_tokens']} tok] {p[:50]}")
        print(f"    -> {results[p]['text'][:120]!r}")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    avg = sum(r["tok_per_s"] for r in results.values()) / len(results)
    print(f"\nSaved {out}. Avg {avg:.1f} tok/s")


def diff(a_path, b_path):
    a = json.load(open(a_path))
    b = json.load(open(b_path))
    print(f"\n=== Comparing {a_path} (A) vs {b_path} (B) ===")
    n_exact = 0
    for p in a:
        ta, tb = a[p]["text"], b[p]["text"]
        exact = ta == tb
        n_exact += exact
        print(f"\n[{'MATCH' if exact else 'DIFFER'}] {p[:60]}")
        if not exact:
            print(f"  A: {ta[:150]!r}")
            print(f"  B: {tb[:150]!r}")
    print(f"\n{n_exact}/{len(a)} prompts produced identical greedy text.")
    avg_a = sum(r["tok_per_s"] for r in a.values()) / len(a)
    avg_b = sum(r["tok_per_s"] for r in b.values()) / len(b)
    print(f"Avg throughput: A={avg_a:.1f} tok/s, B={avg_b:.1f} tok/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--out")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--diff", nargs=2)
    args = ap.parse_args()
    if args.diff:
        diff(*args.diff)
    else:
        capture(args.host, args.port, args.out, args.max_tokens)


if __name__ == "__main__":
    main()
