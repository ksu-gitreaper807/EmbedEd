"""Mirror only the exact checkpoint weights required by the paper replay."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import fcntl
import json

from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError

from scripts.replay_paper_campaign import EXTRA_SEEDS, OUT, REV, digest, save
from scripts.run_paper_extra_seeds import HF_REPO, jobs as training_jobs

PREFIX = 'paper_backups/replay_v1'
REGISTRY = OUT / 'hf_checkpoints.json'


def inventory():
    plan = json.loads((OUT / 'plan.json').read_text())
    campaign = json.loads((EXTRA_SEEDS / 'campaign_status.json').read_text())
    completed = {row['id']: row for row in campaign['completed']}
    jobs = {row['id']: row for row in training_jobs()}
    if campaign['status'] != 'complete' or set(completed) != set(jobs):
        raise ValueError('Priority training inventory is incomplete')
    sources = {}
    historical = {}
    by_job = {}
    for job in plan['jobs']:
        if job.get('base') or job['id'] in jobs:
            continue
        key = job['id']
        if job.get('hf_checkpoint'):
            sha = job['checkpoint_sha256']
            historical[job['hf_checkpoint']] = sha
        else:
            folder = Path(job['reference'])
            manifest = json.loads((folder / 'backup_manifest.json').read_text())
            sha = manifest['files']['checkpoint.pt']['sha256']
            if job.get('checkpoint_sha256') not in (None, sha):
                raise ValueError('Historical checkpoint mismatch: ' + key)
            sources.setdefault(sha, folder / 'checkpoint.pt')
        by_job[key] = sha
    for key, job in jobs.items():
        folder = EXTRA_SEEDS / 'results' / key / f"{job['slot']}_{job['seed']}"
        manifest = folder / 'backup_manifest.json'
        if digest(manifest) != completed[key]['manifest_sha256']:
            raise ValueError('Priority checkpoint manifest mismatch: ' + key)
        sha = json.loads(manifest.read_text())['files']['checkpoint.pt']['sha256']
        by_job[key] = sha
        if (folder / 'checkpoint.pt').is_file():
            sources.setdefault(sha, folder / 'checkpoint.pt')
    return by_job, historical, sources


def record(info, revision):
    return {'repo': HF_REPO, 'revision': revision, 'path': info.path,
            'sha256': info.lfs.sha256, 'bytes': info.size}


def publish(api, sha, source):
    if digest(source) != sha:
        raise ValueError('Local weight hash does not match the frozen manifest')
    path = f'{PREFIX}/{sha}/checkpoint.pt'
    result = api.upload_file(path_or_fileobj=str(source), path_in_repo=path,
                             repo_id=HF_REPO, repo_type='dataset',
                             commit_message=f'Mirror replay checkpoint {sha[:12]}')
    info, = HfApi(token=False).get_paths_info(
        HF_REPO, [path], repo_type='dataset', revision=result.oid)
    if info.size != source.stat().st_size or not info.lfs or info.lfs.sha256 != sha:
        raise ValueError('Uploaded checkpoint failed verification')
    return record(info, result.oid)


def run(check_only=False):
    status = OUT / 'hf_upload_status.json'
    by_job, historical, sources = inventory()
    api = HfApi(token=False)
    head = api.repo_info(HF_REPO, repo_type='dataset').sha
    verified = {}
    for entry in api.get_paths_info(HF_REPO, list(historical), repo_type='dataset', revision=REV):
        if not entry.lfs or entry.lfs.sha256 != historical[entry.path]:
            raise ValueError('Historical Hugging Face checkpoint hash mismatch')
        verified[entry.lfs.sha256] = record(entry, REV)
    try:
        for entry in api.list_repo_tree(HF_REPO, 'paper_backups', repo_type='dataset',
                                        revision=head, recursive=True):
            if entry.path.endswith('/checkpoint.pt') and entry.lfs:
                verified.setdefault(entry.lfs.sha256, record(entry, head))
    except EntryNotFoundError:
        pass
    required = set(by_job.values())
    missing = required - verified.keys()
    if missing - sources.keys():
        raise ValueError('Some required weights are missing locally and on Hugging Face')
    remote_bytes = sum(verified[sha]['bytes'] for sha in required & verified.keys())
    upload_bytes = sum(sources[sha].stat().st_size for sha in missing)
    summary = {'jobs': len(by_job), 'unique': len(required), 'existing': len(required)-len(missing),
               'existing_bytes': remote_bytes, 'to_upload': len(missing), 'upload_bytes': upload_bytes,
               'total_bytes': remote_bytes + upload_bytes}
    print(json.dumps(summary), flush=True)
    if check_only:
        return
    failures = {}

    def persist(state):
        save(REGISTRY, {key: verified[sha] for key, sha in by_job.items() if sha in verified})
        save(status, {**summary, 'status': state, 'verified': len(required & verified.keys()),
                      'failures': failures})

    persist('uploading')
    print(f'{len(missing)} distinct checkpoints to upload ({upload_bytes / 2**30:.1f} GiB)', flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        tasks = {executor.submit(publish, HfApi(), sha, sources[sha]): sha for sha in sorted(missing)}
        for future in as_completed(tasks):
            sha = tasks[future]
            try:
                verified[sha] = future.result()
                print(f'Verified {sha[:12]} ({len(required & verified.keys())}/{len(required)})', flush=True)
            except Exception as exc:
                failures[sha] = type(exc).__name__
                print(f'Upload failed for {sha[:12]}: {type(exc).__name__}', flush=True)
            persist('uploading')
    persist('needs_attention' if failures else 'complete')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify and count without uploading')
    args = parser.parse_args()
    if args.check:
        run(check_only=True)
        raise SystemExit(0)
    with (OUT / 'hf_upload.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
