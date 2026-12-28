"""Compare calibration budgets on the existing MVTec AD test split."""

import json

from download import ROOT, subset
from inspect_batch import calibration_threshold, check_split, score_files
from inspect_parts import encoder, features, read


def compare_budgets(calibration, predictions, budgets=(0, 1, 2)):
    rows = []
    for budget in budgets:
        cutoff = calibration_threshold(calibration, budget)
        counts = {}
        for label, score in predictions:
            flagged, total = counts.setdefault(label, [0, 0])
            counts[label] = [flagged + int(score > cutoff), total + 1]
        rows.append(
            {
                "budget": budget,
                "threshold": cutoff,
                "calibration_alerts": sum(int(x > cutoff) for x in calibration),
                "alerts": counts,
            }
        )
    return rows


def evaluate(model, category):
    samples = subset(category)
    paths = [ROOT / row["filepath"] for row in samples]
    refs, calibration, test = paths[:4], paths[4:24], paths[24:]
    check_split(refs, calibration, test)
    bank = features(model, [read(p) for p in refs])[0].flatten(0, 1)
    scores = [value for _, value in score_files(model, bank, calibration)]
    labels = [row["defect"]["label"] for row in samples[24:]]
    predictions = [
        (label, value)
        for label, (_, value) in zip(
            labels, score_files(model, bank, test), strict=True
        )
    ]
    return compare_budgets(scores, predictions)


if __name__ == "__main__":
    model = encoder()
    print(
        json.dumps({k: evaluate(model, k) for k in ("bottle", "transistor")}, indent=2)
    )
