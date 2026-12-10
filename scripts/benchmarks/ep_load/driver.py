"""One torchrun launch of the expert-parallel model load for ``compare.py``: loads ``$MODEL_PATH`` through
``load_distributed_model`` and, with ``$HASH_OUT`` set, writes each rank's per-tensor sha256 to
``$HASH_OUT.rank<r>.json``. It uses only APIs both sides of the comparison have."""

import hashlib
import json
import logging
import os

import torch
import torch.distributed as dist

import halo
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model

logger = logging.getLogger(__name__)

SEED = 42


def hash_tensors(model: torch.nn.Module) -> dict[str, list]:
    """Each parameter and buffer's local shard as ``[dtype, shape, sha256]``, keyed by name."""
    hashes = {}
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
        raw = local.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        hashes[name] = [str(local.dtype), list(local.shape), hashlib.sha256(raw).hexdigest()]
    return hashes


def main() -> None:
    if not halo.__file__.startswith(os.environ["HALO_SRC"] + "/"):
        raise RuntimeError(f"imported the wrong Halo: {halo.__file__}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Halo's package logger sits above INFO by default, and the load time is an INFO line.
    logging.getLogger("halo").setLevel(logging.INFO)
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    parallelism = ParallelismConfig(ep_size=dist.get_world_size())
    model, _ = load_distributed_model(
        os.environ["MODEL_PATH"], parallelism, dtype=torch.bfloat16, trust_remote_code=False
    )
    if rank == 0:
        print(f"EP_LOAD_GPU {torch.cuda.get_device_name(0)}", flush=True)
    if os.environ.get("HASH_OUT"):
        with open(f"{os.environ['HASH_OUT']}.rank{rank}.json", "w", encoding="utf-8") as f:
            json.dump(hash_tensors(model), f)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
