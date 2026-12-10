"""A/B benchmark of Halo's expert-parallel model load: ``--base`` commit against HEAD, launches interleaved in one job,
then a per-tensor hash proof that both load identical weights. Run inside the Halo container from your checkout:
``python scripts/benchmarks/ep_load/compare.py --base <commit> --model <hub id> --revision <commit> [--nproc 8]``."""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[3]
DRIVER = Path(__file__).resolve().with_name("driver.py")
SIDES = ("base", "head")
LOAD_TIME = re.compile(r"global_load_duration_sec=([\d.]+)")
GPU_LINE = re.compile(r"^EP_LOAD_GPU (.+)$", re.MULTILINE)
SEED = 42


def parse_load_seconds(log_text: str) -> float:
    """The last ``global_load_duration_sec`` in a launch log; raises ``ValueError`` when there is none."""
    matches = LOAD_TIME.findall(log_text)
    if not matches:
        raise ValueError("no global_load_duration_sec line in the log")
    return float(matches[-1])


def launch_order(round_index: int) -> tuple[str, str]:
    """Base first on even rounds, head first on odd ones."""
    return SIDES if round_index % 2 == 0 else SIDES[::-1]


def hash_mismatches(by_side: dict[str, list[dict]]) -> list[str]:
    """Every difference between the sides' per-rank hash maps; empty when they are identical."""
    base, head = by_side["base"], by_side["head"]
    if len(base) != len(head):
        return [f"rank count {len(base)} != {len(head)}"]
    found = []
    for rank, (b, h) in enumerate(zip(base, head, strict=True)):
        found += [f"rank {rank}: {name}" for name in sorted(b.keys() | h.keys()) if b.get(name) != h.get(name)]
    return found


def render_result_block(
    *, model: str, revision: str, nproc: int, gpu: str, base_s: float, head_s: float, repeats: int
):
    """The manifest ``result:`` section as text; the numbers stay unquoted."""
    label = f"{model.split('/')[-1]} ep{nproc}"
    return "\n".join(
        [
            "result:",
            '  metric: "model load time (global_load_duration_sec)"',
            '  unit: "s"',
            f"  baseline: {base_s:.2f}",
            f"  value: {head_s:.2f}",
            f"  repeats: {repeats}",
            f"  seed: {SEED}",
            f'  conditions: "{model}@{revision}, ep_size={nproc}, {nproc}x {gpu}, bf16, warm page cache"',
            "  points:",
            f'    - {{label: "{label}", baseline: {base_s:.2f}, value: {head_s:.2f}}}',
        ]
    )


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], check=True, capture_output=True, text=True).stdout


def export_tree(commit: str, dest: Path) -> None:
    """Extract ``git archive <commit>`` into ``dest``, reusing a tree already made from that commit."""
    stamp = dest / ".commit"
    if stamp.exists() and stamp.read_text() == commit:
        return
    subprocess.run(["rm", "-rf", str(dest)], check=True)
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(REPO_ROOT), "archive", commit], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    stamp.write_text(commit)


def launch(side: str, tree: Path, model_path: Path, nproc: int, out: Path, log: Path, hash_out: Path | None = None):
    """One torchrun load of ``model_path`` from ``tree``; exits with the log's tail on failure."""
    env = dict(os.environ, MODEL_PATH=str(model_path), PYTHONPATH=str(tree), HALO_SRC=str(tree), HF_HUB_OFFLINE="1")
    if hash_out:
        env["HASH_OUT"] = str(hash_out)
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={nproc}", str(DRIVER)]
    with log.open("w") as f:
        returncode = subprocess.run(cmd, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text()
    if returncode:
        sys.exit(f"{side} launch failed (rc={returncode}); log {log}:\n{text[-4000:]}")
    return text


def timed_launch(side, tree, model_path, nproc, out, name) -> tuple[float, str]:
    log = out / "logs" / f"{name}.log"
    text = launch(side, tree, model_path, nproc, out, log)
    try:
        return parse_load_seconds(text), text
    except ValueError as error:
        sys.exit(f"{side} launch: {error}; log {log}:\n{text[-4000:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="40-hex commit to compare HEAD against")
    parser.add_argument("--model", required=True, help="hub id")
    parser.add_argument("--revision", required=True, help="hub commit of the model")
    parser.add_argument("--model_path", type=Path, help="local copy of the model instead of the hub snapshot")
    parser.add_argument("--nproc", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "halo-ep-load-bench")
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.base):
        sys.exit("--base must be a full 40-hex commit")
    if git("status", "--porcelain", "--", "halo").strip():
        sys.exit("halo/ has uncommitted changes: head must be a commit")
    head = git("rev-parse", "HEAD").strip()
    if args.model_path is not None:
        if not args.model_path.is_dir():
            sys.exit(f"--model_path {args.model_path} is not a directory")
        model_path = args.model_path
    else:
        model_path = Path(snapshot_download(args.model, revision=args.revision))
    out = args.out.resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    trees = {"base": out / "trees" / "base", "head": out / "trees" / "head"}
    export_tree(args.base, trees["base"])
    export_tree(head, trees["head"])

    timed_launch("base", trees["base"], model_path, args.nproc, out, "warmup")
    launches = []
    for round_index in range(args.repeats):
        for side in launch_order(round_index):
            seconds, _ = timed_launch(side, trees[side], model_path, args.nproc, out, f"{side}-{round_index}")
            launches.append({"side": side, "round": round_index, "global_load_s": seconds})
            print(f"[ep_load] {side} round {round_index}: {seconds:.2f}s", flush=True)

    hashes, gpu = {}, "unknown"
    for side in SIDES:
        prefix = out / f"weights-{side}"
        text = launch(side, trees[side], model_path, args.nproc, out, out / "logs" / f"hash-{side}.log", prefix)
        hashes[side] = [json.loads(Path(f"{prefix}.rank{r}.json").read_text()) for r in range(args.nproc)]
        found = GPU_LINE.search(text)
        gpu = found.group(1) if found else gpu
    mismatches = hash_mismatches(hashes)

    median = {side: statistics.median(x["global_load_s"] for x in launches if x["side"] == side) for side in SIDES}
    result = {
        "base_commit": args.base,
        "head_commit": head,
        "model": args.model,
        "revision": args.revision,
        "model_path": str(model_path),
        "nproc": args.nproc,
        "gpu_name": gpu,
        "launches": launches,
        "median_base_s": median["base"],
        "median_head_s": median["head"],
        "ratio_head_over_base": median["head"] / median["base"],
        "hash_identical": not mismatches,
        "tensors_per_rank": [len(h) for h in hashes["head"]],
    }
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(
        render_result_block(
            model=args.model,
            revision=args.revision,
            nproc=args.nproc,
            gpu=gpu,
            base_s=median["base"],
            head_s=median["head"],
            repeats=args.repeats,
        )
    )
    summary = {k: result[k] for k in ("median_base_s", "median_head_s", "ratio_head_over_base", "hash_identical")}
    print("EP_LOAD_RESULT " + json.dumps(summary, separators=(",", ":")), flush=True)
    if mismatches:
        sys.exit(f"loaded weights differ between base and head: {mismatches[:20]}")


if __name__ == "__main__":
    main()
