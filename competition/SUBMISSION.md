# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): none (no row measures weight loading; see How to reproduce)
- Best-use tracks: modal
- Team lead: @Rust-soham
- Branch of the public fork that holds the final code: opt-mistral
- Writeup: https://huggingface.co/spaces/Rustxsd/halo-ep-weight-loading

## What changed and why

Three changes to the expert-parallel lazy loader in `halo/model_loading/`, none tied to one model family.
First, every rank builds its meta shell at once when the build only reads files, instead of waiting for rank 0.
Second, the meta shell is built from the config, replaying the record `from_pretrained(device_map="meta")` leaves
(weight conversions, fresh parameters, ties, buffers on meta) without its per-key load pass, which walks every
checkpoint key on every rank; a CPU test checks the shell against `from_pretrained`'s on 40 tiny families.
Third, on one node each rank reads a byte-balanced share of the replicated (non-expert) tensors and broadcasts it,
so the node reads them once instead of once per rank. The loaded weights are byte-identical to the base's.

## Result

Model load time (Halo's `global_load_duration_sec`), Mistral Small 4 119B at `a11f36be` dequantized to bf16 with
Halo's `convert_mistral4_bf16.py`, ep_size=8 on 8x H200, checkpoint on local disk with a warm page cache, base and
head launches interleaved, median of 3 each:

- Mistral Small 4 119B (bf16), ep8, 8x H200: 11.067 s on the base, 7.875 s with the change.

Every parameter and buffer hashes the same on all 8 ranks (767 tensors each) on both sides.

## How to reproduce

```bash
python scripts/benchmarks/ep_load/compare.py --base 70cd62be9e925056afac9b8fa005bb72573079f8 --model mistralai/Mistral-Small-4-119B-2603 --revision a11f36bebf709121056b1dbcc943d1c6afbe494d --model_path "$REF_MISTRAL4_BF16" --nproc 8 --repeats 3
```

8 GPUs, measured on H200, about 10 minutes for the launches. `REF_MISTRAL4_BF16` names the bf16 conversion of the
FP8 release, made once as the reference kit's setup shows (`scripts/before_training/convert_mistral4_bf16.py`). The script builds both
trees from git, runs a warm-up and interleaved loads, prints a `result:` block and fails if the weights differ.

## What it builds on

Nothing beyond Halo itself.

## Limits

Replicated-read sharing applies to single-node EP lazy loads; multi-node EP and pipeline parallelism read every
replicated tensor on every rank as before. The config-built shell falls back to `from_pretrained` for remote code,
quantized checkpoints and load kwargs it cannot replay. A cold-disk load was not timed. This model's load is mostly
reads of each rank's expert slices, near the host's read bandwidth, so the gain is smaller than on smaller-expert models.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Rust-soham, 2026-12-06
