# Phase 6 - Seven-model webpage

The app compares **two editable Java pairs** using C0-C6, one preselected
seed-13 run per condition. C0 is untuned. The previous `demo.app` remains
unchanged; this app reuses its underlying `embeded.encoder`, checkpoint loader
and `embeded.evaluate.pair_cosines` rather than duplicating the inference math.

## Launch on Colab

1. Open `notebooks/Phase6_Colab.ipynb` in Colab; choose a T4 runtime.
2. Run the source cell and upload `output/phase6/EmbedEd_Phase6_source.zip`.
   No Git push or stale remote checkout is needed.
3. Run preparation, verification, and serving cells. The private webpage appears
   inside the notebook. It is not an always-on public URL.
4. When finished, stop the server and disconnect/delete the runtime. A recycled
   runtime needs the source ZIP and fixed assets rehydrated; do not invent results.

The source ZIP contains no credentials, model weights, raw datasets or caches.
Preparation downloads 39 publicly readable files, about 3.51 GB, to a separate
Colab directory and verifies every file. A different destination identity fails
closed. Checkpoints are trusted project artifacts, not arbitrary uploaded pickle
files; do not substitute untrusted checkpoints.

## Local NVIDIA GPU setup

Run from the repository root on Linux with a working NVIDIA driver and `uv`.
The Python environment and assets are ignored by Git. Do not replace an
existing unrelated `.venv`; reuse this project's local environment or choose
a separate directory. This local-only requirements file must not replace the
Colab notebook's dependency instructions or GPU-matched preinstalled PyTorch.

```sh
uv venv --python 3.12 .venv
UV_HTTP_TIMEOUT=3600 UV_CONCURRENT_DOWNLOADS=4 uv pip install --python .venv/bin/python \
  --index https://pypi.org/simple \
  --default-index https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-first-match -r demo/requirements-local.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
.venv/bin/python -m demo.prepare_compare --dest embeded/artifacts/phase6_local_assets
```

Preparation downloads and verifies the fixed 39-file, 3.51 GB asset set.
Public pinned model inputs require no token. CUDA/Python dependencies consume
additional disk space and bandwidth. Preparation needs the internet; normal
inference after preparation does not. Never point the loader at arbitrary
untrusted checkpoint files.

## Start, stop and verify locally

```sh
bash scripts/run_demo_local.sh
```

Open `http://127.0.0.1:7860`. The launcher is offline, binds only to loopback,
and automatically uses CUDA when available. It never downloads, trains or
publishes anything. To select another port, append `--port 7861`. Stop with
Ctrl+C in the server terminal; closing the browser alone does not stop the
server or release its GPU allocation. Run the same command to restart it.

For CPU fallback, use `CUDA_VISIBLE_DEVICES='' bash scripts/run_demo_local.sh`.
CPU uses float32; CUDA uses float16 autocast. Small numerical differences,
especially near saturated thresholds, can change a decision across hardware
or precision modes. Local results are separate from the frozen study results.

Verify the live backend against the existing inference path before starting
the interactive server, avoiding two model processes competing for GPU RAM:

```sh
.venv/bin/python -m demo.verify_compare \
  --assets embeded/artifacts/phase6_local_assets \
  --out embeded/artifacts/phase6_local_verification --device cuda
```

This checks all 14 example scores/decisions, HTTP safety and truncation. It
uses only checked-in illustrative examples, not private user-entered snippets.
The local proof is separate from `artifacts/releases/phase6/` and does not
overwrite historical Colab evidence or release ZIPs.

With NumPy installed, `python -m demo.compare --port 7866` still serves an
explicitly unavailable-runtime UI preview. It never invents scores.

### Verified workstation run

On 26 October 2026 the local RTX A1000 Laptop GPU (4 GB) passed all 14
original-path parity checks, HTTP safety checks and truncation checks. A warm
browser comparison took 5.4 seconds; four long snippets completed within the
GPU budget. Both CPU and CUDA paths were verified; C2 can change a decision
between precisions because its score is almost exactly at the threshold.
See `report/phase6_local/README.md` for measurements, warnings and evidence.
These observations do not replace or modify the historical Colab evidence.

## Identity and precision

Dataset revision: `e3144bea7732c20ab2803782282282be4fede7b4`.
Base revision: `2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d`.
The old training config did not pin the base revision; the demo's explicit pin
is disclosed, not a retroactive proof of the old download. Checkpoint hashes,
fingerprints, full saved NPZ thresholds and source revisions are visible on the page.

The shared token-only encoder uses masked mean pooling, normalized float32
vectors, a 512-token cap, fp16 autocast on CUDA / fp32 on CPU, and the existing
dot-product/NumPy inclusive threshold predicate. No threshold rounding, mean
thresholds, ensembling or calibration. Near-one values and input truncation are
flagged. The two examples are illustrative and unlabeled; their outputs say
nothing about benchmark superiority or semantic equivalence.

One encoder resides on the GPU. Its untuned weights are kept on CPU for C0;
six trained state dictionaries are swapped sequentially. First-request latency
includes initialization; GPU peak memory measures the comparison after loading
the base model. Model load and request latency are exposed as measurements,
not promises of simultaneous seven-model residency.

## Safety and privacy

Java is never compiled or executed. The app doesn't log request bodies/snippets
or persist user comparisons. Four snippets, at most 20,000 characters each;
100 KB request cap; one comparison at a time; 15-second socket read timeout;
custom same-origin request header; no public CORS or arbitrary file serving.
The frontend clears stale results when input changes or inference fails. A
client timeout does not cancel ongoing inference: check Colab before retrying.

Private Colab access still depends on the owner's notebook/account access.
Do not paste confidential code. No public tunnel, deployment, user account
system, database or third-party inference API is included. Production hosting
or broader access is a separate decision.

## Evidence

`output/phase6/live_verification.json` records real T4 HTTP inference on the four
checked-in snippets, all 14 offline-path parity checks, safety HTTP checks,
truncation, cold latency and GPU memory. It contains no user-entered code.
`output/phase6/closure.json` records the actual completion gates. Phase 5 results,
audits and release ZIP remain historical and are not changed by this demo.
