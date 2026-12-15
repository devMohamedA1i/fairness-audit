import json

from ml_fairness_audit import fairness_audit, passes_thresholds
from ml_fairness_audit.cli import main


def biased_records():
    rows = []
    # group a: mostly approved, accurate; group b: rarely approved
    for _ in range(8):
        rows.append({"group": "a", "y_true": 1, "y_pred": 1})
    for _ in range(4):
        rows.append({"group": "a", "y_true": 0, "y_pred": 0})
    for _ in range(3):
        rows.append({"group": "b", "y_true": 1, "y_pred": 1})
    for _ in range(9):
        rows.append({"group": "b", "y_true": 0, "y_pred": 0})
    return rows


def test_parity_detected():
    report = fairness_audit(biased_records())
    assert report["demographic_parity_difference"] > 0.3
    assert report["disparate_impact_ratio"] < 0.8
    assert passes_thresholds(report) is False


def test_fair_when_equal():
    rows = []
    for group in ("a", "b"):
        rows += [{"group": group, "y_true": 1, "y_pred": 1}] * 5
        rows += [{"group": group, "y_true": 0, "y_pred": 0}] * 5
    report = fairness_audit(rows)
    assert report["demographic_parity_difference"] == 0.0
    assert passes_thresholds(report) is True


def test_cli(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in biased_records()))
    assert main([str(data), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["groups"]["a"]["n"] == 12
