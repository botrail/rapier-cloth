"""Export CUDA trajectories against a fixed box top and triangulated sphere."""

import argparse
import json
import sys
from pathlib import Path

import torch

from export_reference import CRATE, REVISION, checked_checkpoint


def export(checkout):
    checkpoint = checked_checkpoint(checkout)
    sys.path.insert(0, str(checkout))
    import trimesh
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
    from nedo.state import ContactPlanes

    class Fp32Solver(Solver):
        def inference_network(self):
            return self.network

        def finish(self, state, **kwargs):
            self.accepted_inertial = state.inertial
            self.planes = state.body_contact.planes()
            super().finish(state, **kwargs)

    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    net = LearnedOptimizer(**checkpoint["config"]["network"]).to(device).eval()
    net.load_state_dict(checkpoint["network"])
    rest = torch.tensor(
        [
            [0.025 * (x - 1) + 0.004, 0.004, 0.025 * (z - 1) + 0.001]
            for z in range(3)
            for x in range(3)
        ],
        device=device,
    )
    faces = torch.tensor(
        [
            [i, j, k]
            for a in (0, 1, 3, 4)
            for i, j, k in ((a, a + 3, a + 4), (a, a + 4, a + 1))
        ],
        device=device,
    )
    velocity = (
        torch.tensor([0.18, -0.20, 0.015], device=device).expand_as(rest).contiguous()
    )
    center, radius = [0.0, -0.12, 0.0], 0.12
    floor = trimesh.creation.box(extents=[0.4, 0.1, 0.4])
    floor.apply_translation([0.0, -0.05, 0.0])
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=radius)
    sphere.apply_translation(center)
    physics = PhysicsConfig(body_contact_stiffness=250.0, cloth_contact_stiffness=0)
    cases = []
    probes = []

    def analytic_plane(name, previous):
        if name.startswith("sphere"):
            normal = torch.nn.functional.normalize(
                previous - previous.new_tensor(center), dim=1
            )
            point = previous.new_tensor(center) + radius * normal
        else:
            normal = torch.zeros_like(previous)
            normal[:, 1] = 1
            point = previous.clone()
            point[:, 1] = 0
        return point, normal

    def contact_terms(solver, name, previous, candidate):
        point, normal = analytic_plane(name, previous)
        planes = ContactPlanes(
            point[:, None].contiguous(),
            torch.zeros_like(point[:, None]),
            normal[:, None].contiguous(),
        )
        _, energies = solver.energy.evaluate(
            candidate, candidate, previous, planes, cloth_pairs=None
        )
        full = solver.energy.gradient(
            candidate, candidate, previous, planes, cloth_pairs=None
        )
        free = solver.energy.gradient(
            candidate, candidate, previous, None, cloth_pairs=None
        )
        return dict(
            gradient=(full - free).tolist(),
            normal_energy=energies["body_contact"].item(),
            friction_work=energies["body_friction"].item(),
        )

    for name, mesh, friction, iterations in [
        ("floor_free", floor, 0.0, 30),
        ("floor_friction", floor, 0.6, 30),
        ("floor_friction", floor, 0.6, 90),
        ("sphere_friction", sphere, 0.6, 30),
    ]:
        config = SolverConfig(
            iterations=iterations, dat=False, cuda_graph=False, predictor_gravity=False
        )
        material = Material(friction=friction)
        model = ModelBuilder(rest, faces).build(material, physics)
        solver = Fp32Solver(
            model, net, torch.tensor(mesh.faces.copy(), device=device), config=config
        )
        body = torch.tensor(mesh.vertices.copy(), dtype=torch.float32, device=device)
        control = Control(body_current=body, body_next=body)
        state = State(positions=rest.clone(), velocity=velocity.clone())
        frames = []
        for _ in range(18):
            previous = state.positions.clone()
            terms = solver.step(state, control, compute_energy=True)
            g = solver.energy.gradient(
                state.positions,
                solver.accepted_inertial,
                previous,
                solver.planes,
                cloth_pairs=None,
            )
            frames.append(
                dict(
                    positions=state.positions.tolist(),
                    velocities=state.velocity.tolist(),
                    normal_energy=terms["body_contact"],
                    friction_work=terms["body_friction"],
                    analytic_contact=contact_terms(
                        solver, name, previous, state.positions
                    ),
                    residual_rms=g.square().sum(dim=1).mean().sqrt().item(),
                )
            )
        cases.append(
            dict(name=name, friction=friction, iterations=iterations, frames=frames)
        )
        if friction == 0 or iterations != 30:
            continue
        # Query independent analytic tangent planes, then call the official
        # CUDA energy kernels on exactly those inputs to isolate the force law.
        # Exercise inactive, normal-only and both tangential smoothing branches.
        start = rest.clone()
        start[:, 1] = 0.001
        point, n = analytic_plane(name, start)
        start = point + 0.001 * n
        _, n = analytic_plane(name, start)
        tangent = torch.nn.functional.normalize(
            torch.cross(
                n, torch.tensor([0.0, 0.0, 1.0], device=device).expand_as(n), dim=1
            ),
            dim=1,
        )
        displacements = start.new_tensor(
            [0.0, 0.00001, 0.0002, 0.0, -0.00002, 0.0005, 0.0, 0.00003, -0.0004]
        )
        normal_offsets = start.new_tensor(
            [0.0015, 0.0, 0.0, -0.0002, 0.0, 0.0, 0.002, 0.0, 0.0]
        )
        x = start + displacements[:, None] * tangent + normal_offsets[:, None] * n
        probes.append(
            dict(
                name=name,
                previous=start.tolist(),
                candidate=x.tolist(),
                **contact_terms(solver, name, start, x),
            )
        )
    return dict(
        revision=REVISION,
        warp=wp.__version__,
        torch=torch.__version__,
        trimesh=trimesh.__version__,
        sphere_subdivisions=6,
        rest=rest.tolist(),
        faces=faces.tolist(),
        velocities=velocity.tolist(),
        dt=physics.dt,
        activation_radius=physics.body_contact_radius,
        stiffness=physics.body_contact_stiffness,
        friction_eps=physics.friction_eps,
        sphere_center=center,
        sphere_radius=radius,
        cases=cases,
        probes=probes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=CRATE / "tests" / "fixtures" / "fixed_contact.json",
    )
    args = parser.parse_args()
    with torch.inference_mode():
        fixture = export(args.checkout.resolve())
    args.output.write_text(
        json.dumps(fixture, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
