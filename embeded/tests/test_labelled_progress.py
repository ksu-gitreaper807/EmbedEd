import json
from pathlib import Path

from scripts.labelled_progress import collect, render


def setup_root(tmp_path):
    run_root = tmp_path / "embeded/artifacts/labelled_only_v1"
    run_root.mkdir(parents=True)
    (tmp_path / "launch_receipt.json").write_text(json.dumps({"pid": 999999999, "runtime": {"gpu": "T4"}}))
    (run_root / "campaign_status.json").write_text(json.dumps({"status": "running", "current": {"slot": "C1"}}))
    return run_root


def test_training_progress_is_read_from_latest_log(tmp_path):
    setup_root(tmp_path)
    (tmp_path / "seed13_campaign.log").write_text(
        "C1 seed=13 epoch 0 step 25/4000 loss 0.1 mean 0.2 1.7 triples/s\n"
        "C1 seed=13 epoch 0 step 50/4000 loss 0.0 mean 0.1 1.8 triples/s\n")
    snapshot = collect(tmp_path)
    assert snapshot["runs"][0]["progress"]["step"] == 50
    assert snapshot["runs"][0]["phase"] == "training"
    assert snapshot["runs"][1]["phase"] == "queued"
    assert snapshot["runs"][0]["f1"] is None
    assert "50/4000" in render(snapshot, "test")


def test_evaluation_and_completed_f1_are_distinct(tmp_path):
    root = setup_root(tmp_path)
    run = root / "runs/C1_13"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"steps": 4000}))
    assert collect(tmp_path)["runs"][0]["phase"] == "evaluating"
    (run / "eval_metrics.json").write_text(json.dumps({"test_f1": .75, "test_precision": .8, "test_recall": .7}))
    s = collect(tmp_path)
    assert s["runs"][0]["phase"] == "complete"
    assert s["runs"][0]["f1"] == .75
    assert "0.7500" in render(s, "test")


def test_missing_runtime_and_partial_json_are_not_claimed_running(tmp_path):
    root = setup_root(tmp_path)
    (root / "campaign_status.json").write_text('{"partial":')
    s = collect(tmp_path)
    assert s["campaign"] == "unavailable"
    assert s["process_alive"] is False
    assert "WARNING" in render(s, "test")


def test_extension_separates_seeds_and_preserves_original(tmp_path):
    original = setup_root(tmp_path)
    extension = tmp_path / "extension"
    extension.mkdir()
    (extension / "campaign_status.json").write_text(json.dumps({
        "status": "running", "current": {"slot": "C1", "seed": 15}}))
    (tmp_path / "extension.log").write_text(
        "C1 seed=14 epoch 0 step 4000/4000 loss 0.0 mean 0.1 1.7 triples/s\n"
        "C1 seed=15 epoch 0 step 25/4000 loss 0.2 mean 0.3 1.7 triples/s\n")
    run = extension / "runs/C1_14"
    run.mkdir(parents=True)
    (run / "eval_metrics.json").write_text(json.dumps({"test_f1": .9}))
    s = collect(tmp_path, seeds=(14, 15), run_dir="extension", log_name="extension.log")
    assert len(s["runs"]) == 6
    assert s["runs"][0]["phase"] == "complete"
    assert s["runs"][0]["f1"] == .9
    assert s["runs"][3]["progress"]["step"] == 25
    assert s["runs"][3]["seed"] == 15
    assert s["runs"][4]["phase"] == "queued"
    assert "s15" in render(s, "test")
    assert json.loads((original / "campaign_status.json").read_text())["status"] == "running"
