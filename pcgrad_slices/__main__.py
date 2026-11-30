"""Offline replay of the exchange bundle: reduction, negotiation, claims.

Run with ``python3 -m pcgrad_slices`` from the repository root (or pass
``--input`` for another bundle).  The output is a compact JSON-style summary
per event, intended for eyeballing what the trainer would receive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bundle import load_bundle
from .ledger import Ledger
from .trainer import compare, run_step


def _fmt(values):
    return {str(k): round(v, 10) for k, v in sorted(values.items())}


def summarise(bundle, event_id: str) -> dict:
    step = run_step(bundle, Ledger(bundle), event_id)
    return {
        "event": event_id,
        "layout": step.layout,
        "versions": step.versions,
        "claims": dict(step.claims),
        "before": {target: _fmt(values) for target, values in step.before.items()},
        "conflict": {
            "dot": round(step.conflict.dot, 10),
            "norm_route": round(step.conflict.norm_a, 10),
            "norm_rating": round(step.conflict.norm_b, 10),
            "threshold": step.conflict.threshold,
            "conflicted": step.conflict.conflicted,
        },
        "after": _fmt(step.after),
        "unknown": {target: sorted(cells) for target, cells in step.unknown.items()},
        "receipts": {name: r.delivery for name, r in step.receipts.items()},
        "workspace": {
            "active_cells": step.workspace.active_cells,
            "values": step.workspace.values,
            "limit": step.workspace.limit,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pcgrad_slices")
    parser.add_argument("--input", default="inputs/exchange.json", type=Path)
    parser.add_argument("--event", action="append", dest="events")
    args = parser.parse_args(argv)

    bundle = load_bundle(args.input)
    ids = args.events or list(bundle.events)
    report = {"parameter_id": bundle.parameter_id, "events": [summarise(bundle, i) for i in ids]}

    steps = {event_id: run_step(bundle, Ledger(bundle), event_id) for event_id in ids}
    if len(ids) >= 2:
        change = compare(steps[ids[0]], steps[ids[-1]])
        report["change"] = {
            "changed_cells": sorted(change["changed_cells"]),
            "unknown_before": {t: sorted(c) for t, c in change["unknown_before"].items()},
            "unknown_after": {t: sorted(c) for t, c in change["unknown_after"].items()},
        }
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
