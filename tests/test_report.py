import json
from pathlib import Path


def test_saved_experiment():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/synthetic_metrics_full.json").read_text())
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert sum(report["split_sizes"].values()) == report["n_rows"]
    for name, metrics in report["models"].items():
        (tn, fp), (fn, tp) = metrics["confusion_matrix"]
        assert tn + fp + fn + tp == report["split_sizes"]["test"]
        row = f"| {name} | {metrics['pr_auc']:.3f} | {tp} / {tp + fn} | {fp} |"
        assert row in readme
