"""Run selected seeds of the isolated labelled-only campaign on a selected GPU.

Downloads only the pinned base model, not historical trained checkpoints.
Writes progress locally to the experiment directory; no HF/Drive publication.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from demo.prepare_compare import BASE, BASE_REVISION, BASE_FILES
from embeded.labelled_only import digest, verify, require_hardness_gate, NAMES


def prepare_base(dest):
    from huggingface_hub import hf_hub_download
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{BASE}/revision/{BASE_REVISION}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as response:
        info = json.load(response)
    if info["sha"] != BASE_REVISION:
        raise ValueError("Wrong base revision")
    hashes = {}
    for name in BASE_FILES:
        row = next(r for r in info["siblings"] if r["rfilename"] == name)
        p = Path(hf_hub_download(BASE, name, revision=BASE_REVISION,
                                local_dir=dest / "base", token=False))
        if p.stat().st_size != row["size"]:
            raise ValueError("Base file size mismatch")
        h = digest(p)
        if row.get("lfs"):
            if h != row["lfs"]["sha256"]:
                raise ValueError("Base LFS hash mismatch")
        else:
            blob = hashlib.sha1(f"blob {p.stat().st_size}\0".encode() + p.read_bytes()).hexdigest()
            if blob != row["blobId"]:
                raise ValueError("Base Git blob mismatch")
        hashes["base/" + name] = h
        print("Verified base file", name, flush=True)
    manifest = {"purpose": "labelled-only training base assets, not a Phase 6 inference inventory",
                "base_model": BASE, "base_revision": BASE_REVISION, "sha256": hashes}
    (dest / "inference_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--base-assets", type=Path, required=True)
    ap.add_argument("--prepare-base", action="store_true")
    ap.add_argument("--seeds", type=int, choices=[13, 14, 15], nargs="+", default=[13, 14, 15])
    args = ap.parse_args()
    root = args.root.resolve()
    verify(root)
    seeds = sorted(set(args.seeds))
    for seed in seeds:
        for condition in NAMES:
            require_hardness_gate(root, condition, seed)
    status_path = root / "campaign_status.json"
    if status_path.exists():
        raise SystemExit("Campaign status already exists; preserve it rather than silently rerun")
    status = {"experiment": "labelled-only-v1", "status": "preparing", "completed": [],
              "planned": [{"slot": c, "public_name": NAMES[c], "seed": seed}
                          for seed in seeds for c in NAMES],
              "owner_decision_sha256": digest(root / "owner_decision_seed13.json")
                    if (root / "owner_decision_seed13.json").exists() else None,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def save():
        status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        part = status_path.with_suffix(".json.part")
        part.write_text(json.dumps(status, indent=2) + "\n")
        part.replace(status_path)

    save()
    try:
        if args.prepare_base:
            prepare_base(args.base_assets)
        for run in status["planned"]:
            c, seed = run["slot"], run["seed"]
            status.update(status="running", current=run)
            save()
            subprocess.run([sys.executable, "-m", "embeded.labelled_only", "train",
                            "--root", str(root), "--base-assets", str(args.base_assets.resolve()),
                            "--condition", c, "--seed", str(seed)], check=True)
            metrics_path = root / "runs" / f"{c}_{seed}" / "eval_metrics.json"
            metrics = json.loads(metrics_path.read_text())
            status["completed"].append({**run, "test_f1": metrics["test_f1"],
                                        "metrics_sha256": digest(metrics_path)})
            save()
        status.update(status="complete", current=None)
        save()
    except Exception as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:1000])
        save()
        raise


if __name__ == "__main__":
    main()
