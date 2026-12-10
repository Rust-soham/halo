"""On one node the EP lazy load has each rank read a byte-balanced share of the replicated plans and broadcast it: the
shares partition the plans, every rank ends byte-identical to a plain load, and a failure on any rank (a peer owner's
read, a guard already failed, plans that disagree) reaches every rank without a hang."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

import halo.model_loading.parallel.ep as ep_lazy_loader
from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.parallel.replicated_reads import assign_replicated_owners, load_replicated_across_ranks
from halo.runtime.consensus import DeferredRankFailure
from tests.common.gloo import run_gloo_ranks

RANKS = 3
RUN_DTYPE = torch.bfloat16
MASTERS = frozenset({"master"})
# Disk dtype, shape and meta-shell kind of each replicated tensor: a bf16 and an fp32 parameter, an int64 buffer, a
# parameter kept fp32 as a master and two more parameters so every rank owns at least one plan.
LAYOUT = {
    "wide": (torch.float32, (8, 6), "param"),
    "bf16": (torch.bfloat16, (4, 5), "param"),
    "fp32": (torch.float32, (3, 5), "param"),
    "index": (torch.int64, (7,), "buffer"),
    "master": (torch.bfloat16, (4, 4), "param"),
    "tail": (torch.float32, (2, 3), "param"),
}
FAILING_RANK = 1


class _Shell(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.device("meta"):
            for name, (_, shape, kind) in LAYOUT.items():
                if kind == "param":
                    setattr(self, name, nn.Parameter(torch.empty(shape, dtype=RUN_DTYPE)))
                else:
                    self.register_buffer(name, torch.empty(shape, dtype=torch.int64))


def _plans() -> list[WeightPlan]:
    return [WeightPlan(WeightAction.REPLICATE, "model.safetensors", name, name) for name in LAYOUT]


def _write_checkpoint(directory: Path) -> dict[str, str]:
    generator = torch.Generator().manual_seed(0)
    tensors = {}
    for name, (dtype, shape, _) in LAYOUT.items():
        tensors[name] = (
            torch.randint(-5, 5, shape, generator=generator)
            if dtype == torch.int64
            else torch.randn(shape, generator=generator).to(dtype)
        )
    save_file(tensors, str(directory / "model.safetensors"))
    return resolve_checkpoint_weights(str(directory)).weight_map


def _worker(rank: int, checkpoint: str, out_dir: str, scenario: str) -> None:
    weight_map = resolve_checkpoint_weights(checkpoint).weight_map
    reference = _Shell()
    SafetensorsWeightLoader(checkpoint, weight_map, device="cpu").load_into_model(
        reference, _plans(), dtype=RUN_DTYPE, keep_fp32=MASTERS
    )

    prepared: list[str] = []
    real_prepare = SafetensorsWeightLoader.prepare

    def recording_prepare(self, model, plan, *args):
        if scenario == "owner_fails" and rank == FAILING_RANK:
            raise OSError("stale NFS file handle")
        prepared.append(plan.model_key)
        return real_prepare(self, model, plan, *args)

    SafetensorsWeightLoader.prepare = recording_prepare

    model = _Shell()
    plans = _plans()
    if scenario == "digest_mismatch" and rank == FAILING_RANK:
        plans[-1] = WeightPlan(WeightAction.REPLICATE, "model.safetensors", "tail", "other_key")
    guard = DeferredRankFailure("replicated load test")
    if scenario == "guard_failed" and rank == FAILING_RANK:
        guard.run(lambda: 1 / 0)

    outcome = {"prepared": prepared, "raised": None, "digest_raised": None}
    try:
        load_replicated_across_ranks(
            model,
            plans,
            model_path=checkpoint,
            weight_map=weight_map,
            device="cpu",
            dtype=RUN_DTYPE,
            keep_fp32=MASTERS,
            run=guard.run,
        )
        guard.reject()
    except RuntimeError as failure:
        outcome["raised"] = str(failure)
    if outcome["raised"] is None:
        state, expected = model.state_dict(), reference.state_dict()
        outcome["identical"] = {
            key: state[key].dtype == expected[key].dtype and torch.equal(state[key], expected[key]) for key in expected
        }
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(outcome))


def _run(tmp_path, scenario: str) -> list[dict]:
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    _write_checkpoint(checkpoint)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    run_gloo_ranks(_worker, RANKS, str(checkpoint), str(out_dir), scenario)
    return [json.loads((out_dir / f"rank{rank}.json").read_text()) for rank in range(RANKS)]


@pytest.mark.parametrize(
    ("sizes", "world", "expected_loads"),
    [([8, 4, 4, 2, 2], 2, [10, 10]), ([4, 4, 4], 3, [4, 4, 4]), ([6, 1], 3, [6, 1, 0])],
)
def test_owners_balance_bytes(sizes, world, expected_loads):
    model = nn.Module()
    for index, size in enumerate(sizes):
        setattr(model, f"w{index}", nn.Parameter(torch.empty(size, dtype=torch.uint8, device="meta"), False))
    plans = [WeightPlan(WeightAction.REPLICATE, "f", f"w{i}", f"w{i}") for i in range(len(sizes))]

    owners = assign_replicated_owners(model, plans, world)

    assert owners == assign_replicated_owners(model, plans, world)
    loads = [sum(size for size, owner in zip(sizes, owners, strict=True) if owner == rank) for rank in range(world)]
    assert loads == expected_loads


def test_a_tie_goes_to_the_lowest_rank():
    model = nn.Module()
    for name in ("a", "b"):
        setattr(model, name, nn.Parameter(torch.empty(4, dtype=torch.uint8, device="meta"), False))
    plans = [WeightPlan(WeightAction.REPLICATE, "f", name, name) for name in ("a", "b")]

    assert assign_replicated_owners(model, plans, 3) == [0, 1]


def test_every_rank_ends_byte_identical_to_a_plain_load_and_reads_only_its_share(tmp_path):
    records = _run(tmp_path, "healthy")

    for rank, record in enumerate(records):
        assert record["raised"] is None, record["raised"]
        assert record["identical"] == dict.fromkeys(LAYOUT, True), f"rank {rank}"
    prepared = [name for record in records for name in record["prepared"]]
    assert sorted(prepared) == sorted(LAYOUT), "every plan is read exactly once across the ranks"
    owners = assign_replicated_owners(_Shell(), _plans(), RANKS, dtype=RUN_DTYPE, keep_fp32=MASTERS)
    for rank, record in enumerate(records):
        assert record["prepared"] == [name for name, owner in zip(LAYOUT, owners, strict=True) if owner == rank]
        assert 0 < len(record["prepared"]) < len(LAYOUT)


def test_a_peer_owners_failed_read_raises_on_every_rank(tmp_path):
    records = _run(tmp_path, "owner_fails")

    for rank, record in enumerate(records):
        assert record["raised"] is not None, f"rank {rank} went on with a replicated tensor never read"
        assert f"owned by rank(s) [{FAILING_RANK}] were not read" in record["raised"]


def test_a_rank_whose_guard_already_failed_still_joins_and_every_rank_raises(tmp_path):
    records = _run(tmp_path, "guard_failed")

    for rank, record in enumerate(records):
        assert record["raised"] is not None, f"rank {rank}"
        assert f"owned by rank(s) [{FAILING_RANK}] were not read" in record["raised"]


def test_ranks_planning_different_replicated_weights_all_raise(tmp_path):
    records = _run(tmp_path, "digest_mismatch")

    for rank, record in enumerate(records):
        assert record["raised"] is not None and "different replicated weights" in record["raised"], f"rank {rank}"


@pytest.mark.parametrize(("multi_rank", "nodes", "expected"), [(True, 1, True), (True, 2, False), (False, 1, False)])
def test_ep_shares_replicated_reads_only_for_a_multi_rank_single_node_run(monkeypatch, multi_rank, nodes, expected):
    calls: list[dict] = []
    base = SimpleNamespace(model=nn.Module(), plans=[], weight_map={}, expert_layout=None)
    monkeypatch.setattr(ep_lazy_loader, "lazy_load_prologue", lambda *args, **kwargs: base)
    monkeypatch.setattr(ep_lazy_loader, "_check_fused_experts_mapped", lambda _base: None)
    monkeypatch.setattr(ep_lazy_loader, "load_planned_weights", lambda *args, **kwargs: calls.append(kwargs) or False)
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *args, **kwargs: model)
    monkeypatch.setattr(ep_lazy_loader, "finalize_loaded_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(ep_lazy_loader, "is_multi_rank_run", lambda: multi_rank)
    monkeypatch.setattr(ep_lazy_loader, "get_num_nodes", lambda: nodes)

    ep_lazy_loader.load_ep_model_lazy("/unused", SimpleNamespace(), SimpleNamespace(), dtype=torch.bfloat16)

    assert [call["share_replicated_reads"] for call in calls] == [expected]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
