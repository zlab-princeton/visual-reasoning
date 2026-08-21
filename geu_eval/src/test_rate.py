#!/usr/bin/env python3
"""
Find Vertex AI actual RPM limit by gradually increasing concurrency.

Usage:
    export GOOGLE_APPLICATION_CREDENTIALS=config/service-account.json
    python test_vertex_ratelimit.py \
        --project your-project-id \
        --model gemini-3-flash-preview

The script sends requests in waves of increasing size and reports
at what point 429s start appearing.
"""

import argparse
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple


def single_call(client, model: str, idx: int) -> Tuple[int, float, str]:
    """Returns (idx, latency_sec, 'ok' | error_str)."""
    t0 = time.monotonic()
    try:
        resp = client.models.generate_content(
            model=model,
            contents="Reply with one word: hello",
        )
        latency = time.monotonic() - t0
        return idx, latency, "ok"
    except Exception as e:
        latency = time.monotonic() - t0
        msg = str(e)[:120]
        return idx, latency, msg


def run_wave(client, model: str, n: int, label: str) -> dict:
    """Fire n concurrent requests, return stats."""
    print(f"\n  {label}: {n} concurrent requests...", flush=True)
    t0 = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=n) as pool:
        futs = [pool.submit(single_call, client, model, i) for i in range(n)]
        for fut in as_completed(futs):
            results.append(fut.result())
    elapsed = time.monotonic() - t0

    ok      = [r for r in results if r[2] == "ok"]
    errors  = [r for r in results if r[2] != "ok"]
    rate429 = [r for r in errors if "429" in r[2] or "RESOURCE_EXHAUSTED" in r[2]]
    rate503 = [r for r in errors if "503" in r[2] or "unavailable" in r[2].lower()]
    other   = [r for r in errors if r not in rate429 and r not in rate503]

    latencies = [r[1] for r in ok]
    avg_lat = sum(latencies) / len(latencies) if latencies else 0

    print(f"    ✓ ok={len(ok)}  429={len(rate429)}  503={len(rate503)}  other={len(other)}")
    print(f"    elapsed={elapsed:.1f}s  avg_latency={avg_lat:.2f}s")
    if errors:
        print(f"    first error: {errors[0][2][:100]}")

    return {
        "n": n, "ok": len(ok), "429": len(rate429),
        "503": len(rate503), "other": len(other),
        "elapsed": elapsed, "avg_latency": avg_lat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project",     required=True)
    ap.add_argument("--location",    default="global")
    ap.add_argument("--credentials", default="",
                    help="Path to service account JSON. If empty uses env var.")
    ap.add_argument("--model",       default="gemini-3-flash-preview")
    ap.add_argument("--max_wave",    type=int, default=64,
                    help="Max concurrent requests in final wave")
    ap.add_argument("--pause",       type=float, default=5.0,
                    help="Seconds to wait between waves (let rate limit reset)")
    args = ap.parse_args()

    if args.credentials:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = args.credentials

    from google import genai
    client = genai.Client(
        vertexai=True,
        project=args.project,
        location=args.location,
    )

    print(f"Testing Vertex AI rate limits")
    print(f"  project : {args.project} / {args.location}")
    print(f"  model   : {args.model}")
    print(f"  strategy: doubling waves (1→2→4→8→...→{args.max_wave})")
    print(f"  pause between waves: {args.pause}s\n")

    # Warm up
    print("Warm-up: 1 request...", flush=True)
    idx, lat, status = single_call(client, args.model, 0)
    print(f"  {status} ({lat:.2f}s)")
    if status != "ok":
        print("ERROR: warm-up failed, check credentials/project/model.")
        return

    time.sleep(args.pause)

    # Doubling waves
    stats = []
    n = 1
    while n <= args.max_wave:
        s = run_wave(client, args.model, n, f"Wave n={n}")
        stats.append(s)
        if s["429"] > 0:
            print(f"\n  ⚠️  429s appeared at n={n} — found the limit!")
            # One more wave at half to confirm safe zone
            if n > 1:
                time.sleep(args.pause * 2)
                s2 = run_wave(client, args.model, n // 2, f"Confirm safe n={n//2}")
                stats.append(s2)
            break
        time.sleep(args.pause)
        n *= 2

    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"{'n':>6}  {'ok':>4}  {'429':>4}  {'503':>4}  {'avg_lat':>8}  {'elapsed':>8}")
    for s in stats:
        print(f"{s['n']:>6}  {s['ok']:>4}  {s['429']:>4}  {s['503']:>4}  "
              f"{s['avg_latency']:>7.2f}s  {s['elapsed']:>7.1f}s")

    safe = [s for s in stats if s["429"] == 0]
    if safe:
        best = safe[-1]
        # Estimate RPM: n concurrent calls, avg_latency seconds each
        # RPM ≈ n / avg_latency * 60
        rpm_est = best["n"] / max(best["avg_latency"], 0.1) * 60
        print(f"\n✓ Safe concurrency: {best['n']}  (estimated ~{rpm_est:.0f} RPM)")
        print(f"  Recommended settings:")
        print(f"    VLM_RPM={int(rpm_est * 0.8):.0f}  VLM_CONCURRENCY={best['n']}")
    else:
        print("\n✗ Even n=1 got 429 — check quota or credentials")


if __name__ == "__main__":
    main()