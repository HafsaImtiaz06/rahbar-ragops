"""F5 load generator (stdlib only). Questions are read from any file with `question:` / "question": entries
(your golden yaml/jsonl), or one question per line.
    kubectl -n rahbar port-forward deploy/api 18000:8000 &
    python scripts/load_test.py --questions eval/golden.yaml --n 60 --c 4
The semantic cache answers any question whose embedding is within cosine 0.95 of a cached one, so "--bust" (a
suffix on the question) does NOT reliably bypass it. For the UNCACHED path, empty the cache first and send every
question once (no repeats):
    kubectl -n rahbar exec deploy/redis -- redis-cli FLUSHALL
    python scripts/load_test.py --questions eval/golden.jsonl --n 33 --c 2
For the CACHED path, run the same command again straight afterwards (every question is now a cache hit).
Check the split in the trace summary: scripts/trace_metrics.py prints the cache hit rate."""
import argparse
import itertools
import json
import re
import statistics
import threading
import time
import urllib.request


def load_questions(path):
    txt = open(path, encoding="utf-8").read()
    qs = [m.group(1).strip().strip('"\'') for m in re.finditer(r'["\']?question["\']?\s*:\s*(.+)', txt)]
    qs = [q.rstrip(",").strip('"\'') for q in qs]
    return qs or [ln.strip() for ln in txt.splitlines() if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:18000/api/ask")
    ap.add_argument("--questions", default="eval/golden.yaml")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--c", type=int, default=4)
    ap.add_argument("--bust", action="store_true", help="append a token to every question (does NOT reliably defeat the semantic cache; see the docstring)")
    a = ap.parse_args()
    pool = itertools.cycle(load_questions(a.questions))
    lock, lat, errs, left = threading.Lock(), [], [0], [a.n]

    def worker():
        while True:
            with lock:
                if left[0] <= 0:
                    return
                left[0] -= 1
                q = next(pool)
                i = a.n - left[0]
            if a.bust:
                q = f"{q} (ref {i})"
            req = urllib.request.Request(a.url, json.dumps({"question": q}).encode(), {"Content-Type": "application/json"})
            t = time.perf_counter()
            try:
                urllib.request.urlopen(req, timeout=900).read()
                with lock:
                    lat.append((time.perf_counter() - t) * 1000)
            except Exception:
                with lock:
                    errs[0] += 1

    ts = [threading.Thread(target=worker) for _ in range(a.c)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    lat.sort()
    if lat:
        print(f"ok={len(lat)} errors={errs[0]} p50={statistics.median(lat):.0f}ms p95={lat[int(.95 * (len(lat) - 1))]:.0f}ms")
    else:
        print(f"no successful requests, errors={errs[0]}")


if __name__ == "__main__":
    main()
