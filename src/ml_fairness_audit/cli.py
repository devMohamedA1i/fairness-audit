"""CLI for ml-fairness-audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import fairness_audit, passes_thresholds


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-fairness-audit", description="Audit group fairness metrics."
    )
    p.add_argument("data", nargs="?", default="-", type=Path)
    p.add_argument("--group", default="group")
    p.add_argument("--true", dest="true_field", default="y_true")
    p.add_argument("--pred", dest="pred_field", default="y_pred")
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        text = sys.stdin.read() if str(args.data) == "-" else args.data.read_text(encoding="utf-8")
        raw_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        records = [
            {
                "group": r[args.group],
                "y_true": int(r[args.true_field]),
                "y_pred": int(r[args.pred_field]),
            }
            for r in raw_rows
        ]
        report = fairness_audit(records, group_field="group")
        report["passes"] = passes_thresholds(report)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"parity_diff={report['demographic_parity_difference']} "
                f"impact={report['disparate_impact_ratio']} "
                f"odds_diff={report['equalized_odds_difference']} "
                f"passes={report['passes']}"
            )
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
