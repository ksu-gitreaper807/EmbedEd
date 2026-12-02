"""Read-only, weights-to-predictions replay on Colab; never trains or retunes.

Preparation freezes inputs/references. A single T4 is allocated only after the
Semantic recovery is fully backed up and released. Each replay output is copied
and SHA verified before the next checkpoint is uploaded. Original files survive.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'embeded/artifacts/paper_replay_v1'
REMOTE = Path('/content/embeded_paper_replay')
RECOVERY = ROOT / 'embeded/artifacts/meaning_filter_semantic13_recovery_v2'
EXTRA_SEEDS = ROOT / 'embeded/artifacts/paper_extra_seeds_v1'
REV = 'e3144bea7732c20ab2803782282282be4fede7b4'
BASE_REV = '2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d'
MARKER = 'EMBEDED_PAPER_REPLAY='


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + '.part')
    part.write_text(json.dumps(value, indent=2) + '\n'); part.replace(path)


def compare_scores(scores, labels, old_scores, old_labels, threshold):
    import numpy as np
    if (scores.shape != old_scores.shape or not np.array_equal(labels, old_labels)
            or not np.isfinite(scores).all() or not np.isfinite(old_scores).all()
            or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Pair order/labels/finite-score check failed')
    new, old = scores >= threshold, old_scores >= threshold
    def metrics(pred):
        tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        return {'tp': tp, 'fp': fp, 'fn': fn, 'f1': 2*tp/max(1, 2*tp+fp+fn)}
    return {'n': len(labels), 'score_max_abs_difference': float(np.max(np.abs(scores-old_scores))),
            'scores_bitwise_equal': bool(np.array_equal(scores, old_scores)),
            'changed_decisions': int((new != old).sum()), 'replayed': metrics(new), 'reference': metrics(old)}


def prepare():
    from huggingface_hub import HfApi, hf_hub_download
    import pandas as pd
    from embeded.generalize import pair_frag_rows_of
    art = ROOT / 'embeded/artifacts'
    snap = ROOT / 'artifacts/phase4_exports/2026-10-23/hf_snapshot_e3144bea/artifacts'
    if (OUT/'plan.json').exists():
        raise ValueError('Frozen replay plan exists; preserve it')
    OUT.mkdir(parents=True, exist_ok=True)
    names = HfApi().list_repo_files('Kusshal/Embed', repo_type='dataset', revision=REV)
    wanted = [f'artifacts/runs/{prefix}C{c}_{seed}/checkpoint.pt'
              for prefix in ('', 'sprime_') for c in range(1, 7) for seed in (13,14,15)]
    info = HfApi().get_paths_info('Kusshal/Embed', wanted, repo_type='dataset', revision=REV)
    hf_hashes = {r.path: r.lfs.sha256 for r in info if r.lfs}
    if set(hf_hashes) != set(wanted): raise ValueError('Missing pinned historical weights')
    inputs = {}
    for dataset, folder in [('bcb', art/'filter_sweep_v1/shared'),
                            ('java250', art/'java250_semantic13_recovery_v1/inputs')]:
        inputs[dataset] = {name: str(folder/name) for name in ('fragments.jsonl','pairs_valid.tsv','pairs_test.tsv')}
    pickle_name = next(n for n in names if n.endswith('/datasets/bcb_v2_sampled_bf/data_bcb_v2_sampled_bf.pickle'))
    pickle_path = hf_hub_download('Kusshal/Embed',pickle_name,repo_type='dataset',revision=REV)
    split = json.loads((snap/'sprime_split.json').read_text())
    if hashlib.md5(Path(pickle_path).read_bytes()).hexdigest() != split['source_md5']:
        raise ValueError('Historical s-prime source MD5 differs')
    fragments = {json.loads(line)['text']:json.loads(line)['idx'] for line in (snap/'sprime_fragments.jsonl').read_text().splitlines()}
    pairs = pair_frag_rows_of(pd.read_pickle(pickle_path), fragments)
    sprime = OUT/'inputs/sprime'; sprime.mkdir(parents=True,exist_ok=True)
    for label, key in [('valid','valid'),('test','unseen')]:
        (sprime/f'pairs_{label}.tsv').write_text(''.join('\t'.join(map(str,pairs[i]))+'\n' for i in split['rows'][key]))
    inputs['sprime'] = {'fragments.jsonl':str(snap/'sprime_fragments.jsonl'),
                        **{f'pairs_{s}.tsv':str(sprime/f'pairs_{s}.tsv') for s in ('valid','test')}}
    jobs = []
    def add(key, family, dataset, folder, *, hf=None, base=False):
        folder = Path(folder); ck = folder/'checkpoint.pt'
        if base: sha = None
        elif hf: sha = hf_hashes[hf]
        else:
            manifest = json.loads((folder/'backup_manifest.json').read_text())
            sha = manifest['files']['checkpoint.pt']['sha256']
            if not ck.exists() or digest(ck) != sha: raise ValueError('Unverified checkpoint '+key)
            for name in ('predictions.npz','eval_metrics.json'):
                if digest(folder/name) != manifest['files'][name]['sha256']:raise ValueError('Changed reference '+key)
        jobs.append({'id':key,'family':family,'dataset':dataset,'checkpoint':None if base else str(ck),
                     'checkpoint_sha256':sha,'hf_checkpoint':hf,'base':base,'reference':str(folder)})
    # Every primary historical seed, including separately trained s-prime models.
    for dataset,prefix in [('bcb',''),('sprime','sprime_')]:
        baseline = 'sprime_transfer_C0_13' if prefix else 'C0_13'
        add(prefix+'C0_13','original' if not prefix else 'sprime',dataset,snap/'runs'/baseline,base=True)
        for seed in (13,14,15):
            for c in range(1,7):
                name=f'{prefix}C{c}_{seed}'
                add(name,'original' if not prefix else 'sprime',dataset,snap/'runs'/name,
                    hf=f'artifacts/runs/{name}/checkpoint.pt')
    for seed in (13,14,15):
        for c in (1,2,3):
            dirname = ('labelled_semantic13_recovery_v1' if c==3 else 'labelled_seed13_recovery_v1') if seed==13 else 'labelled_recovery_v1'
            add(f'labelled_C{c}_{seed}','labelled','bcb',art/dirname/'runs'/f'C{c}_{seed}')
    for cfg in json.loads((art/'filter_sweep_v1/protocol.json').read_text())['configs']:
        add('grid_'+cfg['id'],'filter_grid','bcb',art/'filter_sweep_v1/results'/cfg['id']/'runs'/f"{cfg['slot']}_13")
    for cfg in json.loads((art/'contamination_methods_v2/protocol.json').read_text())['plan']:
        add(cfg['id'],'contamination','bcb',art/'contamination_methods_v2/results'/cfg['id']/'runs/C1_13')
    java=art/'java250_semantic13_recovery_v1'
    add('java_C0','java250','java250',java/'reference',base=True)
    for c in (1,2,3):add(f'java_C{c}','java250','java250',java/'runs'/f'C{c}_13')
    add('meaning_bm25','meaning_filter','bcb',art/'meaning_filter_v1/results/bm25_c1filter_seed13/runs/C1_13')
    # The replacement is admitted only after the recovery's full backup verifies.
    jobs.append({'id':'meaning_semantic','family':'meaning_filter','dataset':'bcb','pending_recovery':True,
                 'reference':str(RECOVERY/'results/semantic_c1filter_seed13/runs/C1_13')})
    save(OUT/'plan.json',{'jobs':jobs,'inputs':inputs,'input_sha256':{p:digest(p) for v in inputs.values() for p in v.values()},
         'base_revision':BASE_REV,'historical_revision':REV,'threshold':'Saved full-precision metric threshold; no retuning',
         'training':'Only existing seeds replayed. No new seeds14/15; no training in replay.',
         'inference':'Colab GPU selected from live balance: A100 above50 units, otherwise T4; fp16/autocast, ordered batches64/max512. Hardware and numerical differences reported, never hidden.'})
    print('Frozen',len(jobs),'weight replays across',len({j['family'] for j in jobs}),'families',flush=True)


def bundle(plan):
    result=OUT/'source.zip'
    entries={}
    for p in (ROOT/'embeded').rglob('*.py'):
        if 'tests' not in p.parts:entries[str(p.relative_to(ROOT))]=p.read_bytes()
    entries['scripts/__init__.py']=b''
    entries['scripts/replay_paper_campaign.py']=Path(__file__).read_bytes()
    for dataset, paths in plan['inputs'].items():
        for name,path in paths.items():
            if digest(path)!=plan['input_sha256'][path]:raise ValueError('Frozen replay input changed')
            entries[f'inputs/{dataset}/{name}']=Path(path).read_bytes()
    for job in plan['jobs']:
        for name in ('eval_metrics.json','predictions.npz'):
            path=Path(job['reference'])/name
            if digest(path)!=plan['reference_sha256'][str(path)]:raise ValueError('Frozen reference changed')
            entries[f"references/{job['id']}/{name}"]=path.read_bytes()
    entries['plan.json']=json.dumps(plan).encode()
    hashes={n:hashlib.sha256(b).hexdigest() for n,b in entries.items()}
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in entries.items():z.writestr(n,b)
        z.writestr('source_sha256.json',json.dumps(hashes))
    return result


def remote_worker(key):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download,hf_hub_download
    from embeded.encoder import load_encoder,encode_texts
    from embeded.evaluate import pair_cosines
    plan=json.loads((REMOTE/'plan.json').read_text());job=next(j for j in plan['jobs'] if j['id']==key)
    folder=REMOTE/'results'/key;folder.mkdir(parents=True,exist_ok=True)
    state=folder/'status.json'
    try:
        if not torch.cuda.is_available() or plan['gpu'] not in torch.cuda.get_device_name():raise ValueError('Wrong replay GPU')
        save(state,{'status':'loading','pid':os.getpid()})
        base=snapshot_download('microsoft/graphcodebert-base',revision=BASE_REV,
            allow_patterns=['config.json','pytorch_model.bin','merges.txt','vocab.json','tokenizer_config.json','special_tokens_map.json'])
        tok,model,_=load_encoder(base,'cuda'); fingerprint='base'
        if not job.get('base'):
            weight=hf_hub_download('Kusshal/Embed',job['hf_checkpoint'],repo_type='dataset',revision=REV) if job.get('hf_checkpoint') else str(REMOTE/'checkpoint.pt')
            if digest(weight)!=job['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
            ck=torch.load(weight,map_location='cpu',weights_only=False,mmap=True)
            model.load_state_dict(ck['model'],strict=True);fingerprint=ck['fingerprint'];del ck
        model.eval();torch.manual_seed(13)
        data=REMOTE/'inputs'/job['dataset']
        frags={r['idx']:r['text'] for r in (json.loads(s) for s in (data/'fragments.jsonl').read_text().splitlines())}
        pairs={s:[tuple(map(int,line.split())) for line in (data/f'pairs_{s}.tsv').read_text().splitlines() if line.strip()] for s in ('valid','test')}
        ids=sorted({i for rows in pairs.values() for a,b,_ in rows for i in (a,b)})
        save(state,{'status':'encoding','pid':os.getpid(),'fragments':len(ids)})
        vectors=encode_texts(model,tok,[frags[i] for i in ids],max_len=512,device='cuda',amp_dtype='float16',batch_size=64,progress_every=256)
        lookup=dict(zip(ids,vectors));reference=REMOTE/'references'/key
        metrics=json.loads((reference/'eval_metrics.json').read_text());threshold=float(metrics['threshold'])
        comparisons={};pred={}
        with np.load(reference/'predictions.npz',allow_pickle=False) as old:
            for split in ('valid','test'):
                scores=pair_cosines(lookup,pairs[split]).astype(np.float32)
                labels=np.array([r[2] for r in pairs[split]],dtype=np.int8)
                comparisons[split]=compare_scores(scores,labels,old[split+'_scores'],old[split+'_labels'],threshold)
                pred[split+'_scores']=scores;pred[split+'_labels']=labels
        np.savez_compressed(folder/'predictions.npz',threshold=np.float64(threshold),**pred)
        save(folder/'comparison.json',{'job':job,'threshold':threshold,'threshold_retuned':False,'fingerprint':fingerprint,
             'comparisons':comparisons,'recorded_test_f1':metrics.get('test_f1',metrics.get('f1_unseen')),
             'runtime':{'torch':torch.__version__,'numpy':np.__version__,'gpu':torch.cuda.get_device_name(),'precision':'float16','batch':64},
             'interpretation':'Exact matches and numerical/decision differences are distinct. Source scores and paper metrics were not overwritten.'})
        manifest={n:digest(folder/n) for n in ('comparison.json','predictions.npz')}
        save(state,{'status':'complete','pid':os.getpid(),'sha256':manifest})
    except BaseException as exc:
        save(state,{'status':'failed','error_type':type(exc).__name__});raise


def remote_packet():
    req=json.loads(os.environ['EMBEDED_REPLAY_REQUEST']);action=req['action']
    if action=='setup':
        archive=Path('/content/embeded_paper_replay.zip')
        if digest(archive)!=req['sha256']:raise ValueError('Wrong source bundle')
        if REMOTE.exists():raise ValueError('Preserve existing replay runtime')
        with zipfile.ZipFile(archive) as z:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()):raise ValueError('Unsafe archive')
            z.extractall(REMOTE)
        for name,sha in json.loads((REMOTE/'source_sha256.json').read_text()).items():
            if digest(REMOTE/name)!=sha:raise ValueError('Source mismatch')
        subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.46.3'],check=True)
        result={'ready':True}
    else:
        plan=json.loads((REMOTE/'plan.json').read_text());key=req['id']
        if key not in {j['id'] for j in plan['jobs']}:raise ValueError('Foreign job')
        folder=REMOTE/'results'/key;state=folder/'status.json'
        if action=='start':
            if state.exists():result=json.loads(state.read_text())
            else:
                folder.mkdir(parents=True,exist_ok=True)
                env=os.environ.copy();env.pop('EMBEDED_REPLAY_REQUEST',None)
                with (folder/'worker.log').open('ab') as log:
                    proc=subprocess.Popen([sys.executable,'-u','-m','scripts.replay_paper_campaign','--remote-worker',key],cwd=REMOTE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                save(state,{'status':'starting','pid':proc.pid});result={'started':True,'pid':proc.pid}
        elif action=='snapshot':result=json.loads(state.read_text())
        else:raise ValueError('Unknown action')
    print(MARKER+json.dumps(result),flush=True)


def control():
    import fcntl
    from scripts.labelled_recovery import cli,download
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'status':'queued_after_priority_training','completed':[],'pid':os.getpid()}
    def write(**kw):state.update(kw,checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));save(OUT/'status.json',state)
    write()
    try:
        priority_state = EXTRA_SEEDS/'campaign_status.json'
        while priority_state.exists():
            priority = json.loads(priority_state.read_text())
            if priority.get('status') == 'complete' and priority.get('runtime_released'):
                break
            write(priority_status=priority['status'], total=92 + priority['total'])
            time.sleep(30)
        while True:
            recovery=json.loads((RECOVERY/'campaign_status.json').read_text())
            if recovery['status']=='complete' and recovery.get('runtime_released'):break
            if recovery['status']=='needs_attention':raise RuntimeError('Semantic recovery needs attention; no extra GPU allocated')
            write(recovery_status=recovery['status']);time.sleep(30)
        if not (OUT/'plan.json').exists():prepare()
        plan=json.loads((OUT/'plan.json').read_text())
        plan.setdefault('reference_sha256', {})
        known = {job['id'] for job in plan['jobs']}
        if priority_state.exists():
            from scripts.run_paper_extra_seeds import jobs as training_jobs
            verified = {row['id']: row for row in priority['completed']}
            if set(verified) != {job['id'] for job in training_jobs()}:
                raise ValueError('Incomplete priority training inventory')
            for job in training_jobs():
                key = job['id']
                if key in known:
                    continue
                folder = EXTRA_SEEDS/'results'/key/f"{job['slot']}_{job['seed']}"
                manifest_hash = digest(folder/'backup_manifest.json')
                if manifest_hash != verified[key]['manifest_sha256']:
                    raise ValueError('Priority backup manifest changed')
                manifest = json.loads((folder/'backup_manifest.json').read_text())['files']
                for name in ('checkpoint.pt', 'predictions.npz', 'eval_metrics.json'):
                    sha = digest(folder/name)
                    if sha != manifest[name]['sha256']:
                        raise ValueError('Priority replay input changed')
                    if name != 'checkpoint.pt':
                        plan['reference_sha256'][str(folder/name)] = sha
                plan['jobs'].append({'id': key, 'family': job['family'],
                    'dataset': 'java250' if job['family']=='java250' else 'bcb',
                    'checkpoint': str(folder/'checkpoint.pt'), 'checkpoint_sha256': manifest['checkpoint.pt']['sha256'],
                    'hf_checkpoint': None, 'base': False, 'reference': str(folder)})
            plan['training']='Replay includes the verified contamination and Java250 seed14/15 extensions.'
        write(total=len(plan['jobs']))
        for job in plan['jobs']:
            if job.pop('pending_recovery',False):
                folder=Path(job['reference']);manifest=json.loads((folder/'backup_manifest.json').read_text())
                for name in ('checkpoint.pt','predictions.npz','eval_metrics.json'):
                    if digest(folder/name)!=manifest['files'][name]['sha256']:raise ValueError('Recovered model hash mismatch')
                job.update(checkpoint=str(folder/'checkpoint.pt'),checkpoint_sha256=manifest['files']['checkpoint.pt']['sha256'],hf_checkpoint=None,base=False)
                for name in ('predictions.npz','eval_metrics.json'):
                    plan['reference_sha256'][str(folder/name)]=digest(folder/name)
        if 'No active sessions found on server.' not in cli(['sessions'],timeout=45):raise ValueError('Another runtime active')
        import re
        usage=cli(['usage'],timeout=45)
        balance=re.search(r'Current balance:\s*([\d.]+)\s*compute units',usage)
        if not balance:raise ValueError('Cannot verify compute-unit balance')
        balance=float(balance.group(1));gpu='A100' if balance>50 else 'T4'
        plan.update(gpu=gpu,compute_units_before_allocation=balance)
        save(OUT/'plan.json',plan);source=bundle(plan)
        session='embeded-paper-replay-v1';write(status='allocating',session=session,total=len(plan['jobs']))
        response=cli(['new','--session',session,'--gpu',gpu],timeout=540)
        if 'Session READY.' not in response:raise RuntimeError('Allocation not confirmed')
        cli(['upload','--session',session,str(source),'/content/embeded_paper_replay.zip'],timeout=600)
        def packet(action,key=None,**kw):
            req={'action':action,**kw}
            if key:req['id']=key
            text=cli(['exec','--session',session,'--file',str(Path(__file__).resolve()),'--env','EMBEDED_REPLAY_REQUEST='+json.dumps(req),'--timeout','300' if action=='setup' else '30'],timeout=330 if action=='setup' else 60)
            for line in reversed(text.splitlines()):
                if line.startswith(MARKER):return json.loads(line[len(MARKER):])
            raise RuntimeError('No valid replay response')
        packet('setup',sha256=digest(source))
        for job in plan['jobs']:
            key=job['id'];write(status='uploading_checkpoint',current=key)
            if not job.get('base') and not job.get('hf_checkpoint'):
                if digest(job['checkpoint'])!=job['checkpoint_sha256']:raise ValueError('Checkpoint changed')
                cli(['upload','--session',session,job['checkpoint'],str(REMOTE/'checkpoint.pt')],timeout=600)
            packet('start',key);write(status='replaying',current=key)
            while True:
                snapshot=packet('snapshot',key);write(remote=snapshot)
                if snapshot['status']=='failed':raise RuntimeError('Replay worker failed; source results preserved')
                if snapshot['status']=='complete':break
                time.sleep(30)
            folder=OUT/'results'/key;folder.mkdir(parents=True,exist_ok=True)
            for name,sha in snapshot['sha256'].items():download(session,str(REMOTE/'results'/key/name),folder/name,sha)
            save(folder/'backup_verified.json',snapshot['sha256'])
            state['completed'].append(key);write(status='between_models')
        write(status='releasing_runtime');cli(['stop','--session',session],timeout=90)
        write(status='complete',runtime_released=True,current=None)
    except BaseException as exc:
        write(status='needs_attention',error_type=type(exc).__name__);raise


if __name__=='__main__':
    if os.environ.get('EMBEDED_REPLAY_REQUEST'):remote_packet()
    else:
        ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--control',action='store_true');ap.add_argument('--remote-worker');a=ap.parse_args()
        if a.remote_worker:remote_worker(a.remote_worker)
        elif a.prepare:prepare()
        elif a.control:control()
        else:ap.error('Select --prepare or --control')
