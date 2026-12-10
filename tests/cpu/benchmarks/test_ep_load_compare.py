"""The pure parts of the expert-parallel load benchmark: the log parser, the launch order, the weight-hash comparison
and the rendered result block."""

import pytest
import yaml

from scripts.benchmarks.ep_load.compare import hash_mismatches, launch_order, parse_load_seconds, render_result_block

TENSOR = ["torch.bfloat16", [2, 3], "a" * 64]


def test_last_load_time_wins():
    log = "global_load_duration_sec=9.5\nnoise\nglobal_load_duration_sec=12.25 more\n"
    assert parse_load_seconds(log) == 12.25


def test_log_without_load_time_raises():
    with pytest.raises(ValueError, match="global_load_duration_sec"):
        parse_load_seconds("nothing here\n")


def test_launch_order_alternates():
    assert [launch_order(r) for r in range(4)] == [
        ("base", "head"),
        ("head", "base"),
        ("base", "head"),
        ("head", "base"),
    ]


def test_identical_hashes_have_no_mismatch():
    side = [{"w": TENSOR}, {"w": TENSOR}]
    assert hash_mismatches({"base": side, "head": [dict(m) for m in side]}) == []


def test_one_differing_tensor_is_named():
    other = ["torch.bfloat16", [2, 3], "b" * 64]
    found = hash_mismatches({"base": [{"w": TENSOR}, {"w": TENSOR}], "head": [{"w": TENSOR}, {"w": other}]})
    assert found == ["rank 1: w"]


def test_missing_rank_is_a_mismatch():
    assert hash_mismatches({"base": [{"w": TENSOR}, {"w": TENSOR}], "head": [{"w": TENSOR}]}) == ["rank count 2 != 1"]


def test_missing_tensor_is_a_mismatch():
    assert hash_mismatches({"base": [{"w": TENSOR, "v": TENSOR}], "head": [{"w": TENSOR}]}) == ["rank 0: v"]


def test_result_block_numbers_stay_numbers():
    text = render_result_block(
        model="org/Model-A", revision="abc", nproc=8, gpu="NVIDIA H200", base_s=10.0, head_s=7.456, repeats=3
    )
    result = yaml.safe_load(text)["result"]
    assert (result["baseline"], result["value"], result["repeats"], result["seed"]) == (10.0, 7.46, 3, 42)
    assert result["points"] == [{"label": "Model-A ep8", "baseline": 10.0, "value": 7.46}]
    assert "org/Model-A@abc" in result["conditions"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
