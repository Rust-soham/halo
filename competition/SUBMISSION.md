# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): none (no row measures weight loading; see How to reproduce)
- Best-use tracks: modal
- Team lead: @Rust-soham
- Branch of the public fork that holds the final code: work
- Writeup: https://huggingface.co/spaces/Rustxsd/halo-ep-weight-loading

## What changed and why

Four changes to the expert-parallel lazy loader in `halo/model_loading/`, none tied to one model family.
First, every rank builds its meta shell at once when the build only reads files, instead of waiting for rank 0.
Second, the meta shell is built from the config, replaying the record `from_pretrained(device_map="meta")` leaves
(weight conversions, fresh parameters, ties, buffers on meta) without its per-key load pass, which on Nemotron walks
thousands of expert keys on every rank; a CPU test checks the shell against `from_pretrained`'s on 40 tiny families.
Third, on one node each rank reads a byte-balanced share of the replicated (non-expert) tensors and broadcasts it,
so the node reads them once instead of once per rank. Fourth, after the stream the garbage collector runs on the
young generations only: the full pass walked every object the process holds, about 0.4 s per rank on Nemotron, and
released no GPU memory. The loaded weights are byte-identical to the base's, and peak GPU memory is unchanged.

## Result

Model load time (Halo's `global_load_duration_sec`), Nemotron 3.5 Lightning at `a9904d24`, ep_size=8 on 8x H200,
bf16, checkpoint on local disk with a warm page cache, base and head launches interleaved, median of 3 each:

- Nemotron 3.5 Lightning, ep8, 8x H200: 8.79 s on the base, 2.826 s with the change.

Every parameter and buffer hashes the same on all 8 ranks (401 tensors each) on both sides.

## How to reproduce

```bash
python scripts/benchmarks/ep_load/compare.py --base 70cd62be9e925056afac9b8fa005bb72573079f8 --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --nproc 8 --repeats 3
```

8 GPUs, measured on H200, about 9 minutes for the launches after the checkpoint download. The script builds both
trees from git, runs a warm-up and interleaved loads, prints a `result:` block and fails if the weights differ.

## What it builds on

Nothing beyond Halo itself.

## Limits

Replicated-read sharing applies to single-node EP lazy loads; multi-node EP and pipeline parallelism read every
replicated tensor on every rank as before. The config-built shell falls back to `from_pretrained` for remote code,
quantized checkpoints and load kwargs it cannot replay. A cold-disk load was not timed. Once reads dominate the
gain shrinks: a model whose load is mostly expert-slice reads gains less.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Rust-soham, 2026-12-06
