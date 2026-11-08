"""Create a separate blinded human/AI calibration sample without reading labels.

Existing audit sheets and frozen judgments are never modified. The human ZIP
contains only the instructions, code pairs and blank response sheet.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/phase4_exports/2026-10-23/hf_snapshot_e3144bea/artifacts"
DEST = ROOT / "report/human_ai_calibration_2026-11-07"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_text(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def main():
    if DEST.exists():
        raise SystemExit(f"Refusing to overwrite existing calibration: {DEST}")
    seed = 20261107
    rng = random.Random(seed)
    candidates = {f"C{i}": [] for i in range(2, 7)}
    inputs = {}
    for folder in ("audit", "audit_c4", "audit_c5", "audit_c6"):
        md_path = SOURCE / folder / "audit_pairs.md"
        key_path = SOURCE / folder / "audit_key.csv"
        blocks = dict(re.findall(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)",
                                 md_path.read_text(), re.M | re.S))
        inputs[str(md_path.relative_to(ROOT))] = sha(md_path)
        inputs[str(key_path.relative_to(ROOT))] = sha(key_path)
        for row in csv.DictReader(key_path.open()):
            code = re.findall(r"```java\n(.*?)\n```", blocks[row["id"]], re.S)
            assert len(code) == 2
            candidates[row["condition"]].append({**row, "source_folder": folder,
                                                 "a": code[0], "b": code[1]})
    picked, unique = [], set()
    for cond, pool in candidates.items():
        rng.shuffle(pool)
        n = 0
        for row in pool:
            signature = hashlib.sha256("\0".join(sorted([row["a"], row["b"]])).encode()).hexdigest()
            if signature in unique:
                continue
            unique.add(signature)
            picked.append(row)
            n += 1
            if n == 6:
                break
        assert n == 6, cond
    rng.shuffle(picked)
    tag = hashlib.sha256(json.dumps([(p["a"], p["b"]) for p in picked]).encode()).hexdigest()[:8]
    DEST.mkdir()
    (DEST / "human").mkdir()
    (DEST / "private_do_not_open_until_done").mkdir()
    pairs, key = ["# Blinded code-pair review", ""], []
    for i, row in enumerate(picked, 1):
        pair_id = f"H{tag}-{i:02d}"
        pairs += [f"## {pair_id}", "", "### A", "", "```java", row["a"], "```", "",
                  "### B", "", "```java", row["b"], "```", ""]
        key.append({"id": pair_id, "source_folder": row["source_folder"],
                    "source_id": row["id"], "condition": row["condition"],
                    "anchor": row["anchor"], "negative": row["negative"],
                    "a_sha256": hashlib.sha256(row["a"].encode()).hexdigest(),
                    "b_sha256": hashlib.sha256(row["b"].encode()).hexdigest()})
    human = DEST / "human"
    (human / "pairs.md").write_text("\n".join(pairs))
    (human / "labels.csv").write_text(csv_text(
        [{"id": r["id"], "label": "", "note": ""} for r in key], ["id", "label", "note"]))
    (human / "README.md").write_text(
        "# Independent human review: 30 pairs\n\n"
        "Read pairs.md and fill labels.csv. Do not view the AI answer key, source IDs, "
        "mining conditions or historical labels until you finish all 30. Do not ask an AI "
        "to label your human response sheet. Java is text only; do not execute it.\n\n"
        "Judge the main functionality of the two complete snippets:\n\n"
        "- clone: the same main operation at comparable scope, even with different syntax. "
        "Renaming, implementation choices and auxiliary safeguards alone need not change the label.\n"
        "- not_clone: different main operations, or only a small shared subroutine inside "
        "a substantially different overall task. Shared APIs or token overlap are insufficient.\n"
        "- unsure: missing context, wrapper behaviour, domain assumptions or an ambiguous "
        "functional boundary prevents a defensible call. Mark it after about a minute; "
        "do not guess. Record the reason.\n\n"
        "This is a functional-clone judgment, not a proof of identical outputs for all "
        "inputs. Note material differences and assumptions in your explanation.\n\n"
        "Use exactly clone, not_clone or unsure. Leave IDs and row order unchanged. "
        "Add a brief note, especially for uncertainty or substantial behavioural differences. "
        "Save a copy before comparison; disclose any prior exposure to answers. One human "
        "reviewer provides human–AI agreement, not four-human inter-rater reliability.\n")
    private = DEST / "private_do_not_open_until_done"
    (private / "sample_key.csv").write_text(csv_text(key, list(key[0])))
    protocol = {
        "protocol": "HUMAN-AI-CALIBRATION-2026-11-07", "status": "human_labels_pending",
        "purpose": "Human–AI calibration on a subset of previously audited mined negatives",
        "sampling_seed": seed, "n": 30, "per_condition": {c: 6 for c in candidates},
        "source": "Pinned HF snapshot e3144bea7732c20ab2803782282282be4fede7b4",
        "sample_unit": "6 pairs per prior condition sheet, no duplicate unordered text pair",
        "not_population_prevalence_sample": True,
        "ai_limitations": "One study-aware AI reviewer, condition/source labels hidden during "
                          "pair review. Earlier study context is known, so not fully blind or "
                          "independent of previous model family. No source judgment file read "
                          "during preparation. Code comments are untrusted source content.",
        "human_protocol": "One human labels before viewing AI or historical labels; record exposure",
        "analysis": ["Three-category agreement and Cohen kappa, unsure retained as a category",
                     "Secondary binary agreement among pairs neither reviewer marks unsure, denominator reported",
                     "Pairwise disagreements for later adjudication, original labels retained",
                     "No population contamination claim from this small stratified calibration"],
        "input_sha256": inputs,
        "human_sha256": {p.name: sha(p) for p in sorted(human.iterdir())},
        "key_sha256": sha(private / "sample_key.csv")}
    (private / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    with zipfile.ZipFile(DEST / "human_blinded_pack.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(human.iterdir()):
            archive.write(p, p.name)
    print(f"Prepared {len(key)} blinded pairs at {DEST}")
    print(f"Pair sheet: {len((human / 'pairs.md').read_text().split())} words")


if __name__ == "__main__":
    main()
