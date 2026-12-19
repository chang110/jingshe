"""Command line entry point: `jingshe doctor | serve | version`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .config import ServiceConfig, load_config
from .engine import Engine


def _check(config: ServiceConfig) -> int:
    """Print one line per backend and configured model, naming any fix needed."""
    engine = Engine(config)
    status = 0
    for name in sorted({m.backend for m in config.models}) or ["openvino", "mock"]:
        ok, reason = engine.backend(name).available()
        print(f"[{'ok' if ok else 'fail'}] backend {name}: {reason}")
        status |= 0 if ok else 1
    for model in config.models:
        try:
            engine.get(model.name)
            print(f"[ok] model {model.name}: loaded on {model.device}")
        except Exception as exc:
            print(f"[fail] model {model.name}: {exc}")
            status |= 1
    if not config.models:
        print("[warn] no models configured; add one to the config file")
    return status


def _serve(config: ServiceConfig) -> int:
    import uvicorn

    from .server import create_app

    logging.basicConfig(level=getattr(logging, config.log_level.upper()), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = create_app(config)
    uvicorn.run(app, host=config.server.host, port=config.server.port, log_level=config.log_level)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jingshe", description="NPU inference service")
    parser.add_argument("--config", "-c", type=Path, default=Path("jingshe_config.json"), help="config file path")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("doctor", help="check runtime, devices, and models")
    sub.add_parser("serve", help="run the OpenAI-compatible server")
    sub.add_parser("version", help="print the version")
    args = parser.parse_args(argv)

    if args.command == "version":
        print(__version__)
        return 0

    if not args.config.exists():
        print(f"[fail] config not found: {args.config} (copy jingshe_config.example.json)", file=sys.stderr)
        return 2
    try:
        config = load_config(args.config)
    except (ValueError, OSError) as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        return 2

    if args.command == "doctor":
        return _check(config)
    if args.command == "serve":
        return _serve(config)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())