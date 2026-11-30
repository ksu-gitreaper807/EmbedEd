"""Read-only console for C1 teacher preparation and the two filtered runs."""
import json
import os
from pathlib import Path
import time
import argparse


def read(path):
    try: return json.loads(path.read_text())
    except (OSError,ValueError): return {}


def main():
    repo=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=repo/'embeded/artifacts/meaning_filter_v1')
    root=parser.parse_args().root.resolve()
    while True:
        os.system('clear')
        print('EmbedEd | C1 meaning filter | BM25 + Semantic | seed 13')
        state=read(root/'campaign_status.json')
        if state:
            print('Status:',state['status'],'| Current:',state.get('current'))
            print('Training:',state.get('remote',{}).get('progress'))
            print('Verified backups:',len(state.get('completed',[])),'/ 2')
            for row in state.get('completed',[]): print(row['id'],'test F1:',row['test_f1'])
            cfg=state.get('current')
            if cfg:
                folder=root/'results'/cfg['id']/'runs/C1_13'
                entry=read(folder/'backup_manifest.json').get('files',{}).get('checkpoint.pt',{})
                if entry:
                    path=folder/'checkpoint.pt'
                    n=path.stat().st_size if path.exists() else sum(c['bytes'] for c in entry.get('chunks',[]) if (folder/c['path']).exists())
                    print('Checkpoint transfer: %.1f / %.1f MiB'%(n/1024**2,entry['bytes']/1024**2))
            done=state['status'] in ('complete','needs_attention')
        else:
            prep=read(repo/'tmp/meaning_filter_preparation.json')
            teacher=read(repo/'embeded/artifacts/meaning_teacher_v1/status.json')
            print('Preparation:',prep.get('status','starting'))
            print('Teacher inference:',teacher.get('status','starting'))
            print('Teacher weights uploaded:',teacher.get('uploaded_parts',0),'/',teacher.get('total_parts',15),'parts')
            print('Fragments encoded:',teacher.get('remote',{}).get('encoded'))
            print('New model training begins after validation calibration and input freeze.')
            done=prep.get('status')=='needs_attention'
        print('\nRead-only monitor. Closing this console does NOT stop the controller.')
        if done: return
        time.sleep(15)


if __name__=='__main__': main()
