"""Node ranks read disjoint, byte-balanced shares of the replicated plans and broadcast each tensor from its reader."""

import hashlib
import logging
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.lazy_safetensors.materialization import (
    SafetensorsWeightLoader,
    WeightPlan,
    assign_tensor_to_model,
    planned_plan_bytes,
    verify_loaded_shape,
)
from halo.models.introspection.param_roles import fp32_pinned_names
from halo.runtime.collectives import combine_across_ranks, nccl_safe_broadcast

logger = logging.getLogger(__name__)


def assign_replicated_owners(
    model: nn.Module,
    plans: list[WeightPlan],
    world: int,
    *,
    dtype: torch.dtype | None = None,
    keep_fp32: frozenset[str] = frozenset(),
) -> list[int]:
    """Owner rank per plan, balancing bytes: largest first to the least-loaded rank (lowest rank on a tie); the same
    on every rank, since it reads only the meta shell."""
    sizes = planned_plan_bytes(model, plans, dtype, keep_fp32)
    loads = [0] * world
    owners = [0] * len(plans)
    for index in sorted(range(len(plans)), key=lambda i: (-sizes[i], i)):
        owner = min(range(world), key=lambda rank: (loads[rank], rank))
        owners[index] = owner
        loads[owner] += sizes[index]
    return owners


def load_replicated_across_ranks(
    model: nn.Module,
    plans: list[WeightPlan],
    *,
    model_path: str,
    weight_map: dict[str, str],
    device: str,
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    run: Callable[[Callable[[], object]], object],
) -> None:
    """COLLECTIVE over the default group: load every ``REPLICATE`` plan in ``plans`` on every rank, each read by one
    owner and broadcast. Every rank must call it with the same plans, even one whose ``run`` guard already failed. A
    rank-local failure (its own read, a peer owner's, an assign) is recorded through ``run``, never raised; plans that
    differ across ranks raise on every rank."""
    rank, world = dist.get_rank(), dist.get_world_size()
    owners = assign_replicated_owners(model, plans, world, dtype=dtype, keep_fp32=keep_fp32)
    mine = [index for index, owner in enumerate(owners) if owner == rank]
    read_bytes = sum(planned_plan_bytes(model, [plans[i] for i in mine], dtype, keep_fp32))
    loader = SafetensorsWeightLoader(model_path, weight_map, device=device)
    pinned = fp32_pinned_names(model, include_buffers=True)

    def read_mine() -> dict[int, torch.Tensor]:
        try:
            # Contiguous, since the broadcast views an NCCL-unsupported dtype as bytes.
            return {i: loader.prepare(model, plans[i], dtype, keep_fp32, pinned).contiguous() for i in mine}
        finally:
            loader.close()

    owned = run(read_mine)
    digest = hashlib.sha256("\n".join(plan.model_key for plan in plans).encode()).hexdigest()
    layout = None if owned is None else {i: (tuple(t.shape), t.dtype) for i, t in owned.items()}
    every = combine_across_ranks((digest, layout), list, what="replicated weight layouts")
    if len({peer_digest for peer_digest, _ in every}) != 1:
        raise RuntimeError(
            f"Ranks planned different replicated weights (this rank's first keys: "
            f"{[plan.model_key for plan in plans[:KEY_PREVIEW_COUNT]]}), so the owner of each would broadcast "
            f"to peers expecting another tensor. Every rank must plan the same checkpoint, config and parallelism."
        )

    received: dict[int, torch.Tensor] = {}
    for index in range(len(plans)):
        peer_layout = every[owners[index]][1]
        if peer_layout is None:
            continue
        shape, tensor_dtype = peer_layout[index]
        tensor = owned[index] if owners[index] == rank else torch.empty(shape, dtype=tensor_dtype, device=device)
        nccl_safe_broadcast(tensor, src=owners[index])
        received[index] = tensor
    failed = sorted({owners[index] for index in range(len(plans)) if every[owners[index]][1] is None})

    def assign_all() -> None:
        if failed:
            raise RuntimeError(
                f"replicated weights owned by rank(s) {failed} were not read; their own log holds the reason"
            )
        for index, tensor in received.items():
            verify_loaded_shape(model, plans[index].model_key, f"checkpoint key(s) {plans[index].disk_keys}", tensor)
            assign_tensor_to_model(model, plans[index].model_key, tensor)

    run(assign_all)
    logger.info(
        f"[Rank {rank}] Replicated weights: read {len(mine)} of {len(plans)} plans ({read_bytes / 2**30:.2f} GiB), "
        f"received the rest by broadcast"
    )
