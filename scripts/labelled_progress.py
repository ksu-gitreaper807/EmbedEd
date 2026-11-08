"""Read-only live console for the three-condition seed-13 Colab pilot.

python3 -m scripts.labelled_progress --watch
python3 -m scripts.labelled_progress              # one snapshot
Ctrl+C stops the console only; it does not stop training or release the VM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path("/content/embeded_labelled_seed13")
MARKER = "EMBEDED_PROGRESS_JSON="
NAMES = {"C1": "L-random", "C2": "L-BM25", "C3": "L-semantic"}
STEP = re.compile(r"(C[123]) seed=(\d+) epoch \d+ step (\d+)/(\d+) "
                  r"loss ([\d.eE+-]+) mean ([\d.eE+-]+) ([\d.]+) triples/s")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def collect(root=ROOT, seeds=(13,), run_dir="embeded/artifacts/labelled_only_v1",
            log_name="seed13_campaign.log", receipt_name="launch_receipt.json"):
    """Bounded file/proc reads only. Never imports or changes training state."""
    root = Path(root)
    run_root = root / run_dir
    status = read_json(run_root / "campaign_status.json") or {}
    launch = read_json(root / receipt_name) or {}
    pid = launch.get("pid")
    proc = Path(f"/proc/{pid}/stat")
    try:
        alive = proc.read_text().split(")", 1)[1].split()[0] != "Z" if pid else False
    except OSError:
        alive = False
    tail, age = "", None
    log = root / log_name
    try:
        with log.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            tail = f.read().decode("utf-8", errors="replace")
        age = max(0, round(time.time() - log.stat().st_mtime))
    except OSError:
        pass
    steps = {}
    for m in STEP.finditer(tail):
        if int(m[2]) in seeds:
            steps[(m[1], int(m[2]))] = {"step": int(m[3]), "total": int(m[4]),
                            "loss": float(m[5]), "mean_loss": float(m[6]),
                            # Historical logger says triples/s but counts optimizer steps.
                            "steps_per_second": float(m[7])}
    current = status.get("current") or {}
    runs = []
    for seed, slot, name in ((s, c, n) for s in seeds for c, n in NAMES.items()):
        folder = run_root / "runs" / f"{slot}_{seed}"
        train = read_json(folder / "metrics.json")
        evaluation = read_json(folder / "eval_metrics.json")
        phase = ("complete" if evaluation else "evaluating" if train else
                 "training" if (slot, seed) in steps else
                 "starting" if slot == current.get("slot") and seed == current.get("seed", 13) else "queued")
        progress = steps.get((slot, seed), {})
        if train:
            progress = {**progress, "step": train.get("steps", 4000), "total": 4000}
        runs.append({"condition": name, "slot": slot, "seed": seed, "phase": phase,
                     "progress": progress, "f1": evaluation.get("test_f1") if evaluation else None,
                     "precision": evaluation.get("test_precision") if evaluation else None,
                     "recall": evaluation.get("test_recall") if evaluation else None})
    return {"checked_utc": datetime.now(timezone.utc).isoformat(), "campaign": status.get("status", "unavailable"),
            "process_alive": alive, "gpu": (launch.get("runtime") or {}).get("gpu", "unknown"),
            "log_age_seconds": age, "error_type": status.get("error_type"), "runs": runs}


def fetch(session, seeds=(13,), run_dir="embeded/artifacts/labelled_only_v1",
          log_name="seed13_campaign.log", receipt_name="launch_receipt.json"):
    cmd = ["colab", "exec", "--session", session, "--file", str(Path(__file__).resolve()),
           "--env", "EMBEDED_PROGRESS_REMOTE=1", "--timeout", "30"]
    config = {"seeds": list(seeds), "run_dir": run_dir,
              "log_name": log_name, "receipt_name": receipt_name}
    cmd += ["--env", "EMBEDED_PROGRESS_CONFIG=" + json.dumps(config)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER):])
    # Do not echo arbitrary CLI output: connection errors may contain proxy credentials.
    raise RuntimeError("No valid Colab snapshot received; training was not changed")


def render(snapshot, session):
    stamp = snapshot["checked_utc"][:19].replace("T", " ") + " UTC"
    seeds = ", ".join(str(s) for s in sorted({r["seed"] for r in snapshot["runs"]}))
    lines = [f"EmbedEd | labelled-only pilot | seeds {seeds}", f"Session: {session}  GPU: {snapshot['gpu']}",
             f"Checked: {stamp}  Campaign: {snapshot['campaign']}", "",
             f"{'Condition':<14} {'Phase':<13} {'Progress':<30} {'Loss':>8} {'Test F1':>9}", "-" * 80]
    for run in snapshot["runs"]:
        p = run["progress"]
        if "step" in p:
            frac = min(1, p["step"] / max(1, p["total"]))
            bar = "#" * int(frac * 12) + "-" * (12 - int(frac * 12))
            progress = f"[{bar}] {p['step']:4}/{p['total']} {frac:5.1%}"
        else:
            progress = "--"
        loss = f"{p['loss']:.4f}" if "loss" in p else "--"
        f1 = f"{run['f1']:.4f}" if run["f1"] is not None else "pending"
        label = f"{run['condition']} s{run['seed']}"
        lines.append(f"{label:<16} {run['phase']:<13} {progress:<30} {loss:>8} {f1:>9}")
    lines += ["", "F1 appears after validation-threshold selection and test evaluation.",
              f"Last log write: {snapshot['log_age_seconds']}s ago. "
              f"Campaign process: {'alive' if snapshot['process_alive'] else 'not running'}."]
    if snapshot["campaign"] == "failed":
        lines.append(f"ERROR: campaign failed ({snapshot['error_type']}); inspect logs. No automatic restart.")
    elif not snapshot["process_alive"] and snapshot["campaign"] != "complete":
        lines.append("WARNING: process is stopped or the runtime is unavailable. Training was not restarted.")
    lines += ["", "Read-only monitor. Ctrl+C closes this console, NOT training."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="embeded-labelled-seed13")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", choices=[13, 14, 15], default=[13])
    ap.add_argument("--run-dir", default="embeded/artifacts/labelled_only_v1")
    ap.add_argument("--log-name", default="seed13_campaign.log")
    ap.add_argument("--receipt-name", default="launch_receipt.json")
    args = ap.parse_args()
    if args.interval < 10:
        ap.error("Refresh interval must be at least 10 seconds")
    try:
        while True:
            try:
                snapshot = fetch(args.session, args.seeds, args.run_dir, args.log_name, args.receipt_name)
                if args.watch and sys.stdout.isatty():
                    print("\033[2J\033[H", end="")
                print(render(snapshot, args.session), flush=True)
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                print(f"Status unavailable ({type(exc).__name__}). Training was not changed.", flush=True)
                if not args.watch:
                    return 1
                time.sleep(args.interval)
                continue
            if not args.watch or snapshot["campaign"] in ("complete", "failed") or not snapshot["process_alive"]:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nConsole closed. Colab training is unchanged.")
        return 0


if __name__ == "__main__":
    if os.environ.get("EMBEDED_PROGRESS_REMOTE") == "1":
        config = json.loads(os.environ.get("EMBEDED_PROGRESS_CONFIG", "{}"))
        print(MARKER + json.dumps(collect(**config), separators=(",", ":")), flush=True)
    else:
        raise SystemExit(main())
