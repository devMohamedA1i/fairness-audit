"""Group fairness metrics: parity, equalized odds, disparate impact."""

from __future__ import annotations

from collections import defaultdict


def _slice_stats(records, group_field):
    groups = defaultdict(list)
    for record in records or []:
        groups[str(record.get(group_field, ""))].append(record)
    stats = {}
    for group, rows in groups.items():
        tp = sum(1 for r in rows if r.get("y_pred") == 1 and r.get("y_true") == 1)
        fp = sum(1 for r in rows if r.get("y_pred") == 1 and r.get("y_true") == 0)
        fn = sum(1 for r in rows if r.get("y_pred") == 0 and r.get("y_true") == 1)
        tn = sum(1 for r in rows if r.get("y_pred") == 0 and r.get("y_true") == 0)
        positives = tp + fn
        negatives = fp + tn
        stats[group] = {
            "n": len(rows),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "positive_rate": (tp + fp) / len(rows) if rows else 0.0,
            "tpr": tp / positives if positives else 0.0,
            "fpr": fp / negatives if negatives else 0.0,
            "accuracy": (tp + tn) / len(rows) if rows else 0.0,
        }
    return stats


def fairness_audit(records, group_field="group"):
    stats = _slice_stats(records, group_field)
    if not stats:
        return {
            "groups": {},
            "demographic_parity_difference": 0.0,
            "disparate_impact_ratio": 1.0,
            "equalized_odds_difference": 0.0,
            "equal_opportunity_difference": 0.0,
        }
    rates = [s["positive_rate"] for s in stats.values()]
    tprs = [s["tpr"] for s in stats.values()]
    fprs = [s["fpr"] for s in stats.values()]
    min_rate, max_rate = min(rates), max(rates)
    return {
        "groups": {
            g: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}
            for g, s in sorted(stats.items())
        },
        "demographic_parity_difference": round(max_rate - min_rate, 6),
        "disparate_impact_ratio": round(min_rate / max_rate, 6) if max_rate > 0 else 1.0,
        "equalized_odds_difference": round(max(max(tprs) - min(tprs), max(fprs) - min(fprs)), 6),
        "equal_opportunity_difference": round(max(tprs) - min(tprs), 6),
        "reference_group": max(stats, key=lambda g: stats[g]["positive_rate"]),
    }


def passes_thresholds(report, max_parity_diff=0.1, min_impact_ratio=0.8, max_odds_diff=0.1):
    return (
        report["demographic_parity_difference"] <= max_parity_diff
        and report["disparate_impact_ratio"] >= min_impact_ratio
        and report["equalized_odds_difference"] <= max_odds_diff
    )
