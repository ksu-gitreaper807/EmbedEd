"""Read-only terminal monitor for the training and replay campaigns."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parents[1] / 'embeded/artifacts'
sys.path.insert(0, str(root.parents[1]))
from scripts.run_paper_extra_seeds import GPU_RETRY_SECONDS, usage

LOCAL = ZoneInfo('Asia/Kolkata')
jobs = [
    ('Priority · contamination + Java250 · seeds 14/15', 'paper_extra_seeds_v1/campaign_status.json', 30),
    ('Semantic meaning-filter replacement · seed 13', 'meaning_filter_semantic13_recovery_v2/campaign_status.json', 2),
    ('Prediction replay · saved checkpoints', 'paper_replay_v1/status.json', 122),
]


def checkpoint_status(campaign, state, run_id):
    if not run_id:
        return
    if campaign.name == 'meaning_filter_semantic13_recovery_v2':
        folder = campaign / 'results' / run_id / 'runs' / 'C1_13'
    elif campaign.name == 'paper_extra_seeds_v1':
        folders = list((campaign / 'results' / run_id).glob('C[123]_*'))
        if not folders:
            return
        folder = folders[0]
    else:
        return
    try:
        manifest = json.loads((folder / 'backup_manifest.json').read_text())
        entry = manifest['files']['checkpoint.pt']
        total = entry['bytes']
        checkpoint = folder / 'checkpoint.pt'
        if (folder / 'hf_backup_verified.json').is_file() and not checkpoint.is_file():
            print('    Checkpoint: verified on Hugging Face · local download deferred')
            return
        if state.get('status') == 'verifying_hf_checkpoint':
            print('    Checkpoint: verifying size and SHA-256 on Hugging Face')
            return
        if checkpoint.is_file():
            copied = min(total, checkpoint.stat().st_size)
        else:
            copied = 0
            for chunk in entry.get('chunks', []):
                try:
                    if (folder / chunk['path']).stat().st_size == chunk['bytes']:
                        copied += chunk['bytes']
                except FileNotFoundError:
                    continue
        if (folder / 'local_backup_verified.json').is_file():
            label = 'backup verified'
        elif state['status'] == 'needs_attention':
            label = 'transfer interrupted · partial backup saved'
        elif copied == total:
            label = 'downloaded · verifying backup'
        else:
            label = 'downloading'
        print(f'  Checkpoint: {copied / 2**20:.1f} / {total / 2**20:.1f} MiB'
              f' ({100 * copied / total:.1f}%) · {label}')
        remote = state.get('remote') or {}
        score = state.get('test_f1', remote.get('test_f1', remote.get('job', {}).get('test_f1')))
        if score is not None:
            print(f'  Current test F1: {score:.4f}')
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return


def allocation_status(lane, now):
    status = lane['status']
    assigned = (lane.get('assigned_gpu') or {}).get('name') if lane.get('session') else None
    fields = [f"Assigned: {assigned or 'none'}"]
    if status == 'requesting_gpu' and lane.get('requested_gpu'):
        fields.append(f"trying {lane['requested_gpu']}")
    if lane.get('last_refused_gpu'):
        fields.append(f"last declined: {lane['last_refused_gpu']}")
    retry = lane.get('next_retry_utc')
    if retry:
        retry_at = datetime.fromisoformat(retry).astimezone(LOCAL)
        remaining = max(0, int((retry_at - now).total_seconds()))
        minutes, seconds = divmod(remaining, 60)
        stamp = retry_at.strftime('%d %b %H:%M:%S %Z')
        fields.append(f'next try: {stamp} ({minutes}m {seconds:02d}s)')
    elif status == 'requesting_gpu':
        next_gpu = {'A100': 'L4', 'L4': 'T4'}.get(lane.get('requested_gpu'))
        if next_gpu == lane.get('gpu') and assigned:
            fields.append(f'if declined: keep current {next_gpu}')
        elif next_gpu:
            fields.append(f'if declined: try {next_gpu}')
        elif assigned:
            fields.append('if declined: keep current GPU')
        else:
            fields.append(f'if declined: retry in {GPU_RETRY_SECONDS // 60}m')
    elif status == 'complete':
        fields.append('queue complete')
    elif 'A100' in (assigned or ''):
        fields.append('keep A100 after verification')
    elif assigned and status != 'needs_attention':
        fields.append('next A100 try: after checkpoint verification')
    else:
        fields.append('next try: unscheduled')
    return ' · '.join(fields)


usage_pool = ThreadPoolExecutor(max_workers=1)
usage_request = None
last_usage = None
last_usage_time = None
next_usage_poll = 0
usage_error = False

while True:
    now = datetime.now(LOCAL)
    if usage_request is not None and usage_request.done():
        try:
            last_usage = usage_request.result()
            last_usage_time = now
            usage_error = False
        except Exception:
            usage_error = True
        usage_request = None
    if usage_request is None and time.monotonic() >= next_usage_poll:
        usage_request = usage_pool.submit(usage)
        next_usage_poll = time.monotonic() + 60
    print('\033[H\033[2JEmbedEd · Colab progress', now.strftime('%H:%M:%S %Z'), flush=True)
    if last_usage is None:
        print('  Compute units: ' + ('balance unavailable · retrying' if usage_error else 'checking balance…'))
    else:
        stamp = last_usage_time.strftime('%H:%M:%S %Z')
        freshness = ' · refresh failed' if usage_error else ''
        print(f"  Compute units: {last_usage['balance']:.2f} left · {last_usage['rate']:.2f}/hour"
              f" · checked {stamp}{freshness}")
    for title, path, count in jobs:
        print('\n' + title)
        try:
            state = json.loads((root / path).read_text())
        except (OSError, ValueError):
            print('  Preparing campaign')
            continue
        current = state.get('current')
        if isinstance(current, dict):
            current = current.get('id') or current.get('condition')
        completed = state.get('completed', [])
        print(f"  {state['status'].replace('_', ' ')} | {len(completed)}/{state.get('total', count)} verified | {state.get('gpu', '')}")
        if state.get('lanes'):
            print('  GPU request order: A100 40 GB → L4 → T4')
            for lane in state['lanes']:
                progress = lane.get('remote', {}).get('progress')
                step = f" · step {progress['step']}/{progress['total']}" if progress else ''
                print(f"  GPU {lane['lane']}: {lane['status'].replace('_', ' ')} · "
                      f"{len(lane['completed'])}/{lane.get('total', 10)} verified · "
                      f"{lane.get('current') or 'waiting'}{step}")
                print('    ' + allocation_status(lane, now))
                checkpoint_status((root / path).parent, lane, lane.get('current'))
            continue
        if current:
            print('  Current:', current)
        progress = state.get('remote', {}).get('progress')
        if progress:
            print(f"  Step {progress['step']}/{progress['total']} | loss {progress['loss']:.4f}")
        checkpoint_status((root / path).parent, state, current)
        if completed and isinstance(completed[-1], dict):
            row = completed[-1]
            print(f"  Last backup: {row.get('id', row.get('condition'))} | test F1 {row.get('test_f1')}")
        if state.get('error_type'):
            print('  Attention:', state['error_type'])
    print('\nRead-only. Closing this window leaves the Colab jobs running.', flush=True)
    time.sleep(5)
