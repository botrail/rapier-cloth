"""Replay the nominal two-gripper towel task through three Rapier cloth backends."""
import argparse
import json
from pathlib import Path
import subprocess


def read_run(path):
    trace = []
    summary = None
    with path.open() as stream:
        config = json.loads(next(stream))
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "step":
                # Compare achieved end-effector poses and which vertices are held.
                poses = [v for pose in row["grippers"] for k in ("translation", "rotation") for v in pose[k]]
                trace.append((poses, row["held_particles"]))
            else:
                summary = row
    if summary is None:
        raise RuntimeError(f"missing terminal record in {path}")
    return config, trace, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for JSONL trajectories and comparison.json")
    parser.add_argument("--case", default="nominal")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    binary = "robot_towel_implicit"
    build = subprocess.run(["cargo", "build", "--locked", "--release", "--no-default-features",
                            "--features", "f64,implicit,nedo", "--example", binary, "--message-format=json"],
                           cwd=root, check=True, stdout=subprocess.PIPE, text=True)
    exe = next(m["executable"] for m in map(json.loads, build.stdout.splitlines())
               if m.get("executable") and m["target"]["name"] == binary)
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    reference = None
    for solver in ("implicit", "xpbd", "nedo"):
        path = output / f"{solver}.jsonl"
        result = subprocess.run([exe, "--solver", solver, "--case", args.case, "--output", str(path)],
                                cwd=root, check=False)
        cfg, trace, summary = read_run(path)
        if cfg["solver"] != solver or summary["kind"] not in ("failure", "completed"):
            raise RuntimeError(f"unexpected terminal record from {solver}")
        if summary["kind"] == "completed" and (len(trace) != cfg["commands"] or
                (result.returncode == 0) != summary["quality_passed"]):
            raise RuntimeError(f"inconsistent completion status from {solver}")
        task = {k: cfg[k] for k in ("case", "x", "faces", "grasp", "h", "thickness", "commands")}
        if reference is not None:
            original, prior = reference
            if task != original:
                raise RuntimeError(f"{solver} used a different fixture")
            for i, ((pose, held), (expected, grasp)) in enumerate(zip(trace, prior), 1):
                if held != grasp or max(abs(a - b) for a, b in zip(pose, expected)) > 1e-9:
                    raise RuntimeError(f"{solver} diverged from the gripper commands at frame {i}")
        if reference is None or len(trace) > len(reference[1]):
            reference = task, trace
        reports[solver] = dict(summary, substeps=cfg["substeps"], accepted_frames=len(trace),
                               exit_code=result.returncode)
    out = dict(case=args.case, comparison="same mesh, grasp schedule and 10 Hz command poses",
               runs=reports)
    (output / "comparison.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps(out, indent=2, allow_nan=False))
    # Quality misses remain visible in the comparison. An incomplete physical
    # trajectory yields a failing comparison after preserving every solver's data.
    return int(any(r["kind"] != "completed" for r in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
