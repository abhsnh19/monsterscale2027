"""python -m harness.cli <command> [--profile smoke|main|real]"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import build as build_mod
from . import datagen, report, sizing, sweep
from .infra import load_config
from .preflight import preflight


def main() -> int:
    ap = argparse.ArgumentParser(prog="harness")
    ap.add_argument("command", choices=["selftest", "preflight", "build", "recall", "sweep", "coldstart", "iopscap", "sizing", "report"])
    ap.add_argument("--profile", default="smoke")
    ap.add_argument("--ratios", type=float, nargs="*", help="override sweep ratios (sweep only)")
    ap.add_argument("--quick", action="store_true", help="short runs, one ef/clients combo: harness check only")
    ap.add_argument("--skews", nargs="*", help="override sweep skews, e.g. zipf1.1")
    ap.add_argument("--ef", type=int, nargs="*", help="override sweep ef_search values")
    ap.add_argument("--clients", type=int, nargs="*", help="override sweep client counts")
    a = ap.parse_args()
    cfg = load_config()
    for key, val in (("skews", a.skews), ("ef_search", a.ef), ("clients", a.clients)):
        if val:
            cfg["sweep"][key] = val
    if a.quick:
        cfg["sweep"].update(warmup_s=5, measure_s=15, ef_search=[40], clients=[8])
        cfg["coldstart"].update(duration_s=30)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    if a.command == "selftest":
        return 0 if datagen.selftest() else 1
    if a.command == "preflight":
        return 0 if preflight(cfg) else 1
    if a.command == "build":
        build_mod.build(cfg, a.profile)
    elif a.command == "recall":
        sweep.run_recall(cfg, a.profile)
    elif a.command == "sweep":
        sweep.run_sweep(cfg, a.profile, a.ratios)
    elif a.command == "coldstart":
        sweep.run_coldstart(cfg, a.profile)
    elif a.command == "iopscap":
        sweep.run_iopscap(cfg, a.profile)
    elif a.command == "sizing":
        sizing.run_sizing(cfg)
    elif a.command == "report":
        print(report.headline(a.profile).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
