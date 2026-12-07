"""Export the pinned NeDO weights and CPU FP32 forward-pass fixtures."""

import argparse
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

REVISION = "ef77a7c9738d705e24c7d5644e4ef968ea6f485a"
CHECKPOINT = "checkpoints/2026-12-05.pt"
SHA256 = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"
CRATE = Path(__file__).resolve().parents[1]


def checked_checkpoint(checkout):
    revision = subprocess.check_output(
        ["git", "-C", checkout, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"expected upstream revision {REVISION}, got {revision}")
    subprocess.run(
        ["git", "-C", checkout, "diff", "--quiet", "HEAD", "--",
         "nedo"], check=True
    )
    path = checkout / CHECKPOINT
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("checkpoint SHA-256 mismatch")
    return torch.load(path, weights_only=True, map_location="cpu")


def load_reference(checkout):
    checkpoint = checked_checkpoint(checkout)
    # The upstream package initializers import Warp and Triton. Only load the
    # original PyTorch network and its History type for the CPU reference.
    for name, directory in [("nedo", "nedo"), ("nedo.nn", "nedo/nn")]:
        module = types.ModuleType(name)
        module.__path__ = [str(checkout / directory)]
        sys.modules[name] = module
    from nedo.nn.network import LearnedOptimizer, MeshGraph

    network = LearnedOptimizer(**checkpoint["config"]["network"]).float().eval()
    network.load_state_dict(checkpoint["network"], strict=True)
    return network, MeshGraph


def build_fixtures(network, graph_type):
    # Vertex 6 is isolated before adding the solver's self loops.
    edges = [[0, 2], [1, 2], [2, 3], [3, 0], [3, 4], [5, 3], [1, 0]]
    n = 7
    forward = torch.tensor(edges).T
    loops = torch.arange(n).expand(2, -1)
    graph = graph_type.build(torch.cat([forward, forward.flip(0), loops], dim=1), n)
    gradient = ((torch.arange(3 * n).float() - 8) / 13).reshape(1, n, 3)
    pins = torch.tensor([True, False, False, False, True, False, False])
    initial = network.initial_history(gradient)
    fixtures = []

    def record(name, grad, pinned, history):
        update, after = network(gradient=grad, history=history, pinned=pinned, graph=graph)
        fixtures.append(dict(
            name=name, gradient=grad[0].tolist(), pinned=pinned.tolist(),
            last_gradient=history.last_gradient[0].tolist(),
            last_update=history.last_update[0].tolist(),
            log_scale=history.log_scale.flatten().tolist(),
            expected_update=update[0].tolist(), expected_log_scale=after.log_scale.flatten().tolist(),
            expected_gradient=after.last_gradient[0].tolist(),
        ))
        return after

    previous = record("mixed_pins", gradient, pins, initial)
    # A caller can accept a shortened displacement and change which vertices are pinned.
    previous.last_update *= 0.25
    previous.last_update[:, pins] = 0
    record("accepted_history", gradient.flip([1]), ~pins, previous)
    previous.log_scale += torch.tensor([0.3, -0.7, 0.9])
    record("axis_scales", torch.sin(gradient * 17), torch.zeros_like(pins), previous)
    record("zero_gradient", torch.zeros_like(gradient), pins, initial)
    record("all_pinned", gradient, torch.ones_like(pins), previous)
    record("large_gradient", gradient * 1e30, pins, initial)
    return dict(revision=REVISION, edges=edges, cases=fixtures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="pinned upstream git checkout")
    parser.add_argument("--output", type=Path, default=CRATE, help="crate-shaped output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    network, graph_type = load_reference(args.checkout.resolve())
    with torch.inference_mode():
        weights = args.output / "assets" / "nedo-f32.safetensors"
        fixtures = args.output / "tests" / "fixtures" / "forward.json"
        weights.parent.mkdir(parents=True, exist_ok=True)
        fixtures.parent.mkdir(parents=True, exist_ok=True)
        save_file(network.state_dict(), str(weights))
        fixtures.write_text(json.dumps(build_fixtures(network, graph_type), indent=2,
                                       allow_nan=False) + "\n", encoding="utf-8")

        mlp = network.blocks[0].mlp
        mlp[0] = torch.nn.Linear(96, 192)
        mlp[2] = torch.nn.Linear(192, 96)
        network.load_state_dict(load_file(CRATE / "assets" / "nedo-f32-compact.safetensors"))
        # The mixed-pins case starts from the same history for both networks.
        case = build_fixtures(network, graph_type)["cases"][0]
        compact = {key: case[key] for key in ("name", "expected_update", "expected_log_scale")}
        fixtures.with_name("compact-forward.json").write_text(
            json.dumps(compact, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
