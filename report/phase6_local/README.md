# Local-mode verification — 26 October 2026

This evidence is separate from the frozen study results and the historical
Phase 5/6 release ZIPs. Only the checked-in, illustrative Java examples were
used. No user-entered code, credentials or model weights are included here.

- `inference_manifest.json`: the same pinned 39 inference assets, all verified
  locally against the historical SHA-256 manifest before serving.
- `cpu_verification.json`: real seven-condition CPU HTTP inference, all 14
  scores/decisions matched the original inference path exactly; invalid-input,
  same-origin-header, concurrency and long-input truncation checks passed.
- `cpu-live.png`: actual live browser rendering of local CPU results, not a replay.
- `gpu_verification.json`: real RTX A1000 HTTP inference, all 14 scores and
  decisions exactly matched the original local GPU inference path; safety and
  truncation checks passed.
- `gpu-live.png`: actual live browser result on CUDA, not a replay.
- `max_length_verification.json`: all four snippets exceeded 512 tokens and
  were truncated correctly; all seven conditions completed on the 4 GB GPU.
- `environment.json`: installed package versions, relevant source hashes and
  the full-suite result with CUDA PyTorch installed (tests forced to CPU).
- `runtime.json`: local server identity and stop/restart commands at handoff.

The CPU verification's first comparison took 13.1867 seconds. The separate
interactive browser comparison took 9.9 seconds; these are observations on
this workstation, not performance guarantees.

The GPU environment is Python 3.12 with PyTorch 2.11.0+cu128 and CUDA runtime
12.8 on NVIDIA RTX A1000 Laptop GPU (4 GB). The GPU verification's first
comparison took 11.3878 seconds; the first browser request took 8.5 seconds
and a subsequent warm browser comparison took 5.4 seconds. The latter uses
673.5 MB peak PyTorch allocation. Four long snippets took 6.2053 seconds and
717.6 MB peak PyTorch allocation. Driver/context/reserved memory is additional;
these figures are not whole-system VRAM usage or promises for every input.
There were 237 passing tests, no skips, and 14 upstream Matplotlib/pyparsing
deprecation warnings in the final environment.

## Precision-sensitive decision

C2's first example demonstrates why scores must not be rounded or silently
adjusted across devices. Its frozen threshold is `0.9999998807907104`.
The historical T4 score equals that threshold and predicts clone. Local CPU
float32 produced `0.9999997615814209`, about 1.19e-7 lower, and predicts not
clone. The inclusive comparison is unchanged and each local path matches its
own original inference entry point. No threshold was retuned and no benchmark
claim is being inferred from these two illustrative pairs.

The local RTX A1000 returned the same decisions as the historical T4 for
the two examples, but scores are not bit-identical across those GPUs. The
local GPU C2 first score was `0.9999999403953552`. Tiny float32 dot-product
roundoff can also produce values slightly above 1 (C2 second score
`1.0000001192092896`); the actual score and inclusive threshold comparison
are preserved, not clipped or rounded before classification.

## Lifecycle

The user-facing endpoint is private loopback `http://127.0.0.1:7860`.
Normal use after asset preparation does not need Colab or internet access.
See `demo/PHASE6_README.md` and `scripts/run_demo_local.sh` for local setup,
restart and stop instructions. Closing the browser does not stop the server.
GPU validation and environment details belong in this separate local record,
never in the original Colab receipts. The server was intentionally left running
for the owner; no public hosting, OS service, Git push or HF upload was performed.
