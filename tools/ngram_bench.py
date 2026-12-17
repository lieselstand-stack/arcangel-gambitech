#!/usr/bin/env python3
"""Cold vs warm external n-gram cache test against a running ArcAngel server (the copy).

Sends the same tasks twice (temperature 0, fixed seed). Round 1 populates the external cache;
round 2 should show ngram_steps > 0 and a better acceptance rate, because the draft index from
round 1 is now proposed before DFlash2.

    python3 tools/ngram_bench.py --port 5002 --rounds 2
"""
import argparse
import json
import statistics
import time
import urllib.request

PARAGRAPH = (
    "ZXQ-4417 protocol: the amber falcon crosses the silent river at dawn, carrying seventeen copper keys "
    "and a folded map of the northern district. No one speaks of the ledger after sunset; the archivist burns "
    "every third page and salts the ashes. When the bell rings twice, close the eastern gate and wait for the "
    "courier in the blue coat."
)

CODE = '''\
import math


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def scale(v, k):
    return [x * k for x in v]


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def unit(v):
    n = norm(v)
    return [x / n for x in v]
'''

TASKS = [
    ("copy-paragraph", "Repeat the paragraph below exactly, word for word, with no introduction:\n\n" + PARAGRAPH),
    ("write-module",
     "Write a Python module with a dataclass Point (x, y), __add__, __sub__, distance_to, and a main that "
     "prints three examples. Code only."),
    ("edit-module",
     "Add type hints and docstrings to every function in this module, returning the complete file:\n\n" + CODE),
]


def post(port, prompt, max_tokens):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "seed": 1234}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return d, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5002)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    rows = []
    for rnd in range(1, args.rounds + 1):
        for name, prompt in TASKS:
            d, wall = post(args.port, prompt, args.max_tokens)
            t = d.get("timings", {})
            row = {
                "round": rnd, "task": name,
                "tok_s": t.get("gen_tok_s"), "wall_s": round(wall, 2),
                "spec_steps": t.get("spec_steps", 0),
                "spec_drafted": t.get("spec_drafted", 0),
                "spec_accepted": t.get("spec_accepted", 0),
                "ngram_steps": t.get("ngram_steps", 0),
                "ngram_drafted": t.get("ngram_drafted", 0),
                "ngram_accepted": t.get("ngram_accepted", 0),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    print("\n--- resumo ---")
    for rnd in range(1, args.rounds + 1):
        rs = [r for r in rows if r["round"] == rnd]
        tok = [r["tok_s"] for r in rs if r["tok_s"]]
        drafted = sum(r["spec_drafted"] for r in rs)
        accepted = sum(r["spec_accepted"] for r in rs)
        ng_d = sum(r["ngram_drafted"] for r in rs)
        ng_a = sum(r["ngram_accepted"] for r in rs)
        print(f"round {rnd}: media {statistics.mean(tok):.1f} tok/s | spec {accepted}/{drafted} "
              f"({100 * accepted / max(1, drafted):.1f}%) | ngram {ng_a}/{ng_d} "
              f"({100 * ng_a / max(1, ng_d):.1f}%) em {sum(r['ngram_steps'] for r in rs)} checks")


if __name__ == "__main__":
    main()
