"""Command line: ``demand-forecast-ops generate`` and ``demand-forecast-ops demo``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import ExperimentConfig, quick_config, run_experiment
from .synthetic import GeneratorConfig, generate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="demand-forecast-ops")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a synthetic store x SKU sales CSV")
    gen.add_argument("--out", default="sales.csv")
    gen.add_argument("--stores", type=int, default=6)
    gen.add_argument("--skus", type=int, default=24)
    gen.add_argument("--days", type=int, default=1095)
    gen.add_argument("--seed", type=int, default=42)

    demo = sub.add_parser("demo", help="run the full backtest, inventory and drift study")
    demo.add_argument("--out", default="docs")
    demo.add_argument("--cache", default=None, help="folder to cache the backtest between runs")
    demo.add_argument("--quick", action="store_true", help="small, fast configuration")

    args = parser.parse_args(argv)
    if args.command == "generate":
        cfg = GeneratorConfig(args.stores, args.skus, args.days, seed=args.seed)
        data = generate(cfg)
        data.to_frame().to_csv(args.out, index=False)
        print(f"wrote {len(data.to_frame()):,} rows to {args.out}")
        return 0
    exp = quick_config() if args.quick else ExperimentConfig()
    res = run_experiment(exp, out_dir=Path(args.out), cache_dir=args.cache)
    best = res["selected_forecast"]
    print(f"selected {best['model']} + {best['reconciliation']}; wrote results to {args.out}/")
    print(json.dumps(res["inventory"]["matched"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
