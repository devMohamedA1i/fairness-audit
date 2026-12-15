# ml-fairness-audit

Computes demographic parity, equalized odds, equal opportunity, and disparate impact across protected-group slices. A Python package for classical ML, feature engineering, and model evaluation that runs locally, with a test suite designed to pass completely offline.

## Problem

Overall accuracy can hide group-level harm. This audit computes standard fairness metrics per slice and checks them against common thresholds (parity ≤0.1, impact ≥0.8).

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Audit a predictions file:

```bash
ml-fairness-audit predictions.jsonl --json
```

3. Custom field names:

```bash
ml-fairness-audit predictions.jsonl --group region --true label --pred predicted
```

## Architecture

Per-group confusion counts yield positive rates, TPR, and FPR. Parity difference is max−min positive rate; disparate impact is min/max ratio; equalized odds takes the worse of TPR and FPR gaps across groups.

## Usage

```python
from ml_fairness_audit import fairness_audit

report = fairness_audit(records)
print(report["disparate_impact_ratio"])
```

CLI flags: positional `data` (or `-`), `--group`, `--true`, `--pred`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
