"""Generate contact-free reference states with the official Warp CUDA solver."""

import argparse
import json
import sys
from pathlib import Path

import torch

from export_reference import CRATE, REVISION, checked_checkpoint


def export(checkout):
    checkpoint = checked_checkpoint(checkout)
    sys.path.insert(0, str(checkout))
    import warp as wp
    from nedo import (
        Control,
        LearnedOptimizer,
        Material,
        ModelBuilder,
        PhysicsConfig,
        Solver,
        State,
    )
    from nedo.config import SolverConfig

    # Use the same FP32 network as the Rust predictor. The default upstream
    # fast path packs network weights into FP16 and captures a CUDA graph.
    class Fp32Solver(Solver):
        def inference_network(self):
            return self.network

        def finish(self, state, **kwargs):
            # Keep the predictor that the upstream solver used for this step.
            self.accepted_inertial = state.inertial
            super().finish(state, **kwargs)

    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    net = LearnedOptimizer(**checkpoint["config"]["network"]).to(device).eval()
    net.load_state_dict(checkpoint["network"])
    rest = torch.tensor(
        [[0.05 * x + 0.007 * y, 0.0, 0.05 * y] for y in range(3) for x in range(4)],
        device=device,
    )
    faces = []
    for y in range(2):
        for x in range(3):
            i = 4 * y + x
            faces.extend([[i, i + 4, i + 5], [i, i + 5, i + 1]])
    triangles = torch.tensor(faces, device=device)
    index = torch.arange(len(rest), device=device)
    pinned = index % 4 == 0
    physics = PhysicsConfig(
        dt=1 / 300,
        damping_rate=1.5,
        body_contact_stiffness=0,
        cloth_contact_stiffness=0,
    )
    material = Material()
    model = ModelBuilder(rest, triangles, pinned=pinned).build(material, physics)
    empty = torch.empty((0, 3), device=device)
    control = Control(empty, empty, pin_targets=rest[pinned])
    velocity = torch.stack(
        (0.02 * (index % 3), -0.015 * (index % 4), 0.01 * (index % 2)), dim=1
    )
    velocity[pinned] = 0

    def evaluate(solver, x, inertial):
        g = solver.energy.gradient(x, inertial, inertial, None, cloth_pairs=None)
        _, terms = solver.energy.evaluate(x, inertial, inertial, None, cloth_pairs=None)
        return g, {
            name: terms[name].item()
            for name in ("inertia", "gravity", "stretching", "bending")
        }

    probe = rest.clone()
    probe[:, 0] += 0.006 * (index % 3)
    probe[:, 1] += 0.012 * ((index * 5) % 3)
    probe[:, 2] -= 0.003 * (index % 4)
    rollouts = []
    for iterations in (5, 30):
        config = SolverConfig(
            iterations=iterations, dat=False, cuda_graph=False, predictor_gravity=False
        )
        solver = Fp32Solver(model, net, triangles[:0], config=config)
        if not rollouts:
            probe_gradient, probe_terms = evaluate(solver, probe, rest)
        state = State(positions=rest.clone(), velocity=velocity.clone())
        samples = []
        for _ in range(12):
            solver.step(state, control, compute_energy=False)
            g, terms = evaluate(solver, state.positions, solver.accepted_inertial)
            rms = g[~pinned].square().sum(dim=1).mean().sqrt().item()
            samples.append(
                dict(
                    inertial=solver.accepted_inertial.tolist(),
                    positions=state.positions.tolist(),
                    velocities=state.velocity.tolist(),
                    residual_rms=rms,
                    energy=terms,
                )
            )
        rollouts.append(dict(iterations=iterations, frames=samples))
    return dict(
        revision=REVISION,
        warp=wp.__version__,
        torch=torch.__version__,
        rest=rest.tolist(),
        faces=faces,
        pinned=pinned.tolist(),
        initial_velocities=velocity.tolist(),
        dt=physics.dt,
        gravity=physics.gravity,
        damping_rate=physics.damping_rate,
        material={
            k: getattr(material, k) for k in ("density", "tri_ke", "tri_ka", "edge_ke")
        },
        probe=dict(
            positions=probe.tolist(),
            gradient=probe_gradient.tolist(),
            energy=probe_terms,
        ),
        rollouts=rollouts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=CRATE / "tests" / "fixtures" / "contact_free.json",
    )
    args = parser.parse_args()
    with torch.inference_mode():
        fixture = export(args.checkout.resolve())
    args.output.write_text(
        json.dumps(fixture, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
