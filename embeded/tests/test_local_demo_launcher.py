"""Local launch lifecycle only; no model download, GPU allocation or inference."""
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def launcher_at(root):
    script = root / 'scripts/run_demo_local.sh'
    script.parent.mkdir(parents=True)
    script.write_text((ROOT / 'scripts/run_demo_local.sh').read_text())
    return script


def test_local_launcher_refuses_missing_environment_without_downloading(tmp_path):
    script = launcher_at(tmp_path)
    result = subprocess.run(['bash', str(script)], capture_output=True, text=True)
    assert result.returncode == 1
    assert 'Missing local environment' in result.stderr
    assert not (tmp_path / 'embeded').exists()


def test_local_launcher_is_offline_and_forwards_arguments(tmp_path):
    script = launcher_at(tmp_path)
    interpreter = tmp_path / '.venv/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(
        f'#!{sys.executable}\n'
        'import json, os, sys\n'
        'print(json.dumps(dict(argv=sys.argv[1:], cwd=os.getcwd(), '
        'offline=os.environ["HF_HUB_OFFLINE"], '
        'transformers_offline=os.environ["TRANSFORMERS_OFFLINE"], '
        'cuda=os.environ.get("CUDA_VISIBLE_DEVICES"))))\n')
    interpreter.chmod(0o755)
    assets = tmp_path / 'embeded/artifacts/phase6_local_assets'
    assets.mkdir(parents=True)
    (assets / 'inference_manifest.json').write_text('{}')
    result = subprocess.run(['bash', str(script), '--port', '7861'],
                            cwd=tmp_path.parent, capture_output=True, text=True,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data['argv'] == ['-m', 'demo.compare', '--assets', str(assets), '--port', '7861']
    assert data['cwd'] == str(tmp_path)
    assert data['offline'] == data['transformers_offline'] == '1'
    assert data['cuda'] == ''
