"""Measure where native generation spends wall-clock time on one model.

Example (Windows, explicit NPU):
  .venv\\Scripts\\python.exe scripts\\profile_native.py `
    --model models/Qwen3-1.7B-int8-ov --device NPU --runs 3 --max-tokens 12

The phase values come from steady_clock timestamps inside jingshe_kernel. They
are host-observed wall times, not NPU hardware counters or CPU-thread time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from jingshe.config import ModelConfig  # noqa: E402
from jingshe.engine.base import GenerationParams  # noqa: E402
from jingshe.engine.native import NativeBackend  # noqa: E402
from jingshe.engine.template import render_and_count  # noqa: E402

PHASES = (
    "lock_ms",
    "tokenize_ms",
    "request_create_ms",
    "baseline_detokenize_ms",
    "input_prepare_ms",
    "input_set_ms",
    "prefill_infer_ms",
    "decode_infer_ms",
    "output_ms",
    "sample_ms",
    "detokenize_ms",
    "callback_ms",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="OpenVINO IR model directory")
    parser.add_argument("--device", default="NPU", help="explicit OpenVINO device (default: NPU)")
    parser.add_argument("--prompt", default="你好，请用一句话介绍你自己。")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args()
    if args.runs < 1 or args.max_tokens < 1:
        parser.error("--runs and --max-tokens must be positive")

    load_started = time.perf_counter()
    backend = NativeBackend()
    model = backend.load(
        ModelConfig(model=args.model, alias="profile", backend="native", device=args.device, max_context=8192)
    )
    load_ms = (time.perf_counter() - load_started) * 1000.0
    runs: list[dict] = []
    try:
        rendered = render_and_count(model, [{"role": "user", "content": args.prompt}], enable_thinking=False)
        for run in range(args.runs):
            params = GenerationParams(
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                min_p=args.min_p,
                seed=args.seed,
            )
            wall_started = time.perf_counter()
            stream = model.stream_detailed(rendered.text, params)
            events = list(stream)
            outer_ms = (time.perf_counter() - wall_started) * 1000.0
            result = stream.result
            profile = dict(result.profile)
            accounted = sum(profile.get(name, 0.0) for name in PHASES)
            runs.append(
                {
                    "run": run + 1,
                    "ok": result.ok,
                    "finish_reason": result.finish_reason,
                    "text": "".join(event.text for event in events),
                    "event_count": len(events),
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "ttft_ms": result.ttft_ms,
                    "prefill_ms": result.prefill_ms,
                    "decode_ms": result.decode_ms,
                    "outer_ms": outer_ms,
                    "profile": profile,
                    "unaccounted_in_profile_ms": profile.get("wall_ms", 0.0) - accounted,
                }
            )
    finally:
        model.close()

    report = {
        "model": args.model,
        "device": args.device,
        "load_ms": load_ms,
        "params": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "min_p": args.min_p,
            "seed": args.seed,
        },
        "runs": runs,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0 if all(run["ok"] for run in runs) else 1

    print(f"model={args.model} device={args.device} load_ms={load_ms:.1f}")
    for run in runs:
        print(
            f"\nrun={run['run']} ok={run['ok']} finish={run['finish_reason']} "
            f"prompt_tokens={run['prompt_tokens']} completion_tokens={run['completion_tokens']} "
            f"wall_ms={run['profile'].get('wall_ms', 0.0):.1f} outer_ms={run['outer_ms']:.1f} "
            f"ttft_ms={run['ttft_ms']:.1f}"
        )
        print(f"text={run['text']}")
        wall = run["profile"].get("wall_ms", 0.0)
        for name in PHASES:
            value = run["profile"].get(name, 0.0)
            share = 100.0 * value / wall if wall else 0.0
            print(f"  {name:<24} {value:12.3f} ms  {share:6.2f}%")
        print(f"  {'unaccounted':<24} {run['unaccounted_in_profile_ms']:12.3f} ms")
        decode_calls = run["completion_tokens"] - 1
        if decode_calls > 0:
            print(f"  decode_infer_ms/call      {run['profile'].get('decode_infer_ms', 0.0) / decode_calls:12.3f}")
    return 0 if all(run["ok"] for run in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
