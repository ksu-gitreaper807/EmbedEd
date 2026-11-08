"""Validate a completed human sheet against frozen AI labels, without overwrites.

python -m scripts.score_human_ai_calibration --labels PATH --out NEW_DIRECTORY
Outputs raw agreement, Cohen kappa, uncertainty and pair-level disagreements.
No inferred labels, training, adjudication or historical study updates.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "report/human_ai_calibration_2026-11-07"
LABELS = ("clone", "not_clone", "unsure")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_labels(path, ids=None):
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    keys = [r["id"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate IDs")
    if ids is not None and set(keys) != set(ids):
        raise ValueError("Human IDs do not exactly match the frozen sample")
    for row in rows:
        row["label"] = row.get("label", "").strip()
        if row["label"] not in LABELS:
            raise ValueError(f"{row['id']}: missing or invalid label (clone, not_clone, unsure)")
    return {r["id"]: r for r in rows}


def agreement(pairs):
    n = len(pairs)
    if not n:
        return {"n": 0, "agreement": None, "cohen_kappa": None}
    observed = sum(a == b for a, b in pairs) / n
    a, b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(a[k] * b[k] for k in LABELS) / n**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {"n": n, "agree_n": sum(x == y for x, y in pairs),
            "agreement": observed, "cohen_kappa": kappa,
            "kappa_note": "Undefined if both label distributions are constant and identical" if kappa is None else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prior-ai-exposure", action="store_true",
                    help="Record that the human saw AI/historical labels before finishing")
    args = ap.parse_args()
    private = PACK / "private_do_not_open_until_done"
    freeze = json.loads((private / "ai_freeze.json").read_text())
    for name, expected in freeze["sha256"].items():
        if sha(PACK / name) != expected:
            raise ValueError(f"Frozen audit input changed: {name}")
    ai = read_labels(private / "ai_labels.csv")
    human = read_labels(args.labels, ai)
    pairs = [(human[i]["label"], ai[i]["label"]) for i in ai]
    result = {
        "status": "human_ai_comparison_complete", "human_reviewers": 1, "ai_reviewers": 1,
        "human_prior_ai_exposure": args.prior_ai_exposure,
        "three_category": agreement(pairs),
        "binary_neither_unsure": agreement([(a, b) for a, b in pairs if "unsure" not in (a, b)]),
        "human_counts": dict(Counter(a for a, _ in pairs)),
        "ai_counts": dict(Counter(b for _, b in pairs)),
        "confusion_rows_human_columns_ai": {a: {b: pairs.count((a, b)) for b in LABELS} for a in LABELS},
        "human_sha256": sha(args.labels), "ai_freeze_sha256": sha(private / "ai_freeze.json"),
        "limitations": "Small stratified calibration; not population contamination or four-human agreement. "
                       "Human labels are independent judgments, not automatically ground truth. "
                       "If answers were viewed before completion, agreement is not blinded.",
        "disagreements": [{"id": i, "human": human[i], "ai": ai[i]} for i in ai
                          if human[i]["label"] != ai[i]["label"]]}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    # Preserve the exact submitted bytes, rather than rewriting the human sheet.
    (args.out / "human_labels_submitted.csv").write_bytes(args.labels.read_bytes())
    print(json.dumps({k: result[k] for k in ("status", "three_category", "binary_neither_unsure")}, indent=2))


if __name__ == "__main__":
    main()
