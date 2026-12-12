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
bf16, `run.command` from clean trees of the base commit and of this branch in the public Halo 1.3.0 image, warm
page cache after one warm-up launch, one load per launch, base and head launches interleaved, median of 3 each:

- Nemotron 3.5 Lightning, ep8, 8x H200: 10.792 s on the base, 3.759 s with the change.

Weight identity: `scripts/benchmarks/ep_load/compare.py`, an A/B harness in this branch, runs the same load with a
barrier before it and hashes every parameter and buffer on all 8 ranks (401 tensors each): identical on both
sides, at 8.79 s on the base and 2.826 s with the change.

## How to reproduce

```bash
torchrun --standalone --nproc_per_node=8 --no-python python3 -c "import logging,os,torch,torch.distributed as dist,halo;from halo.distributed.parallelism_config import ParallelismConfig;from halo.model_loading.parallel.loader import load_distributed_model;logging.basicConfig(level=logging.INFO,format='%(message)s');logging.getLogger('halo').setLevel(logging.INFO);print('halo imported from',halo.__file__,flush=True);from huggingface_hub import snapshot_download;path=snapshot_download('nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',revision='a9904d24bcc1d289a1950fa9d2b978c47cf903b9');torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl');torch.manual_seed(42);load_distributed_model(path,ParallelismConfig(ep_size=8),dtype=torch.bfloat16,trust_remote_code=False);dist.destroy_process_group()"
```

8 GPUs, measured on H200, about 1 minute per launch. The same command runs on the base commit. It downloads the public checkpoint (about 63 GB) on its first launch.
Each launch loads the model once through Halo's `load_distributed_model` and prints Halo's
`model load timing ... global_load_duration_sec` line.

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
