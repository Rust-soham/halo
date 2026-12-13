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
Halo's `convert_mistral4_bf16.py`, ep_size=8 on 8x H200, `run.command` from clean trees of the base commit and of
this branch in the public Halo 1.3.0 image, warm page cache after one warm-up launch, one load per launch, base
and head launches interleaved, median of 3 each:

- Mistral Small 4 119B (bf16), ep8, 8x H200: 11.818 s on the base, 9.809 s with the change.

Weight identity: `scripts/benchmarks/ep_load/compare.py`, an A/B harness in this branch, runs the same load and
hashes every parameter and buffer on all 8 ranks (767 tensors each): identical on both
sides, at 11.067 s on the base and 7.875 s with the change.

## How to reproduce

```bash
torchrun --standalone --nproc_per_node=8 --no-python python3 -c "import logging,os,sys,torch,torch.distributed as dist,halo;from halo.distributed.parallelism_config import ParallelismConfig;from halo.model_loading.parallel.loader import load_distributed_model;logging.basicConfig(level=logging.INFO,format='%(message)s');logging.getLogger('halo').setLevel(logging.INFO);print('halo imported from',halo.__file__,flush=True);path=os.path.abspath(os.environ.get('REF_MISTRAL4_BF16') or os.path.join(os.environ.get('HALO_DATA_ROOT',''),'reference/models/Mistral-Small-4-119B-BF16'));os.path.isdir(path) or sys.exit('No bf16 Mistral Small 4 at '+path+': convert it with scripts/before_training/convert_mistral4_bf16.py and set REF_MISTRAL4_BF16 to its directory');torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl');torch.manual_seed(42);load_distributed_model(path,ParallelismConfig(ep_size=8),dtype=torch.bfloat16,trust_remote_code=False);dist.destroy_process_group()"
```

8 GPUs, measured on H200, about 1 minute per launch. The same command runs on the base commit. It reads the bf16 conversion of the FP8 release from the directory `REF_MISTRAL4_BF16` names, or, if that is unset, from `$HALO_DATA_ROOT/reference/models/Mistral-Small-4-119B-BF16`, made once as the
reference kit's setup shows (`scripts/before_training/convert_mistral4_bf16.py`).
Each launch loads the model once through Halo's `load_distributed_model` and prints Halo's
`model load timing ... global_load_duration_sec` line.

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
