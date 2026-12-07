"""Export the pinned NeDO CUDA solver's folded-strip contact and DAT references."""
import argparse
import json
import statistics
import time
from dataclasses import replace
import sys
from pathlib import Path

import torch

from export_reference import CRATE, REVISION, checked_checkpoint


def export(checkout, timings=False):
    checkpoint = checked_checkpoint(checkout)
    sys.path.insert(0, str(checkout))
    import warp as wp
    from nedo import Control, LearnedOptimizer, Material, ModelBuilder, PhysicsConfig, Solver, State
    from nedo.config import SolverConfig
    from nedo.state import ContactPairs, ContactSnapshot

    class Fp32Solver(Solver):
        def inference_network(self):
            return self.network

    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    net = LearnedOptimizer(**checkpoint["config"]["network"]).to(device).eval()
    net.load_state_dict(checkpoint["network"])
    # One connected strip with a hairpin bend. Offset the free end in X and Z
    # so its vertices land inside faces and its edges cross the lower edges.
    rows, cols = 3, 7
    rest, initial, faces, velocities, pins = [], [], [], [], []
    for row in range(rows):
        for col in range(cols):
            x = 0.02 * col
            z = 0.02 * row + 0.0007 * col
            rest.append([x, 0, z])
            initial.append([x if col <= 3 else 0.12 - x + 0.0023,
                            0 if col < 3 else (0.0019 if col == 3 else 0.0037),
                            z + (0.0013 if col > 3 else 0)])
            velocities.append([0.08, -1.8, 0.02] if col > 3 else [0, 0, 0])
            pins.append(col < 3)
            i = row * cols + col
            if row + 1 < rows and col + 1 < cols:
                faces.extend([[i, i + cols, i + cols + 1], [i, i + cols + 1, i + 1]])

    x, v, r = (torch.tensor(p, dtype=torch.float32, device=device) for p in (initial, velocities, rest))
    triangles = torch.tensor(faces, device=device)
    pinned = torch.tensor(pins, device=device)
    physics = PhysicsConfig(gravity=0, cloth_contact_stiffness=150)
    mat = Material(edge_ke=1e-5, cloth_friction=0.45)
    model = ModelBuilder(r, triangles, pinned=pinned).build(mat, physics)
    # Avoid pairs exactly on the strict detection boundary at 20 mm spacing.
    cfg = SolverConfig(iterations=12, dat=True, cuda_graph=False, query_radius=0.023)
    solver = Fp32Solver(model, net, triangles[:0], config=cfg)
    ctrl = Control(x[:0], x[:0], pin_targets=x[pinned])
    if timings:
        # Time one warm first step, including contact detection and final
        # energies/residual. A fresh physical state starts every repetition.
        def residual(solver, state):
            g = solver.energy.gradient(state.candidate, state.inertial, state.positions,
                                       None, cloth_pairs=state.collision_snapshot.contacts)
            return g[~pinned].square().sum(dim=1).mean().sqrt().item()

        def first_step(solver, state, iterations, find_target):
            solver.prepare(state, ctrl)
            for i in range(1, iterations + 1):
                result = solver.iterate(state, ctrl, compute_energy=(i == iterations))
                solver.accept(state, result)
                if find_target and residual(solver, state) <= 0.001:
                    return i
            rms = residual(solver, state)
            solver.finish(state)
            return None if find_target else rms

        for dat in (False, True):
            solver = Fp32Solver(model, net, triangles[:0], config=replace(cfg, dat=dat))
            def fresh():
                return State(positions=x.clone(), velocity=v.clone())
            count = first_step(solver, fresh(), 96, True)
            if count is None:
                print(f"DAT={dat}: 1 mN target not reached in 96 iterations")
                continue
            first_step(solver, fresh(), count, False)
            samples = []
            for _ in range(15):
                state = fresh()
                torch.cuda.synchronize()
                start = time.perf_counter()
                rms = first_step(solver, state, count, False)
                torch.cuda.synchronize()
                samples.append((time.perf_counter() - start) * 1000)
            print(f"DAT={dat}: {count} iterations, {rms:.5e} N, median {statistics.median(samples):.3f} ms")
        return None
    snap = solver.detect(x)
    vt, ft, ea, eb = snap.contacts.tensors()
    probes = []
    candidate = x.clone()
    free_end = v[:, 1] < 0
    candidate[free_end] += x.new_tensor([0.00041, -0.0025, -0.00025])
    proposed = x + physics.dt * v
    for name, pairs in [
        ("vt", ContactPairs(vt, ft, ea[:0], eb[:0])),
        ("ee", ContactPairs(vt[:0], ft[:0], ea, eb)),
    ]:
        selected = ContactSnapshot(x, pairs)
        proj = solver.dat.project(selected, proposed, x)
        _, terms = solver.energy.evaluate(candidate, candidate, x, None, cloth_pairs=pairs)
        full = solver.energy.gradient(candidate, candidate, x, None, cloth_pairs=pairs)
        base = solver.energy.gradient(candidate, candidate, x, None, cloth_pairs=None)
        probes.append(dict(kind=name, gradient=(full - base).tolist(),
                           energy=terms["cloth_contact"].item(), work=terms["cloth_friction"].item(),
                           projected=proj.positions.tolist(), refresh=bool(proj.needs_refresh[0])))
    translated = solver.dat.project(snap, x + x.new_tensor([0, 0.04, 0]), x)
    state = State(positions=x.clone(), velocity=v.clone())
    frames = []
    for _ in range(5):
        terms = solver.step(state, ctrl, compute_energy=True)
        frames.append(dict(positions=state.positions.tolist(), velocities=state.velocity.tolist(),
                           energy=terms["cloth_contact"], work=terms["cloth_friction"]))
    return dict(revision=REVISION, warp=wp.__version__, torch=torch.__version__,
                rest=rest, faces=faces, initial=x.tolist(), velocities=v.tolist(), pinned=pins,
                dt=physics.dt, iterations=cfg.iterations, query_radius=cfg.query_radius,
                vt=sorted(zip(vt.tolist(), ft.tolist())),
                ee=sorted(sorted(pair) for pair in zip(ea.tolist(), eb.tolist())),
                candidate=candidate.tolist(), proposed=proposed.tolist(), probes=probes,
                translated=translated.positions.tolist(), refresh=bool(translated.needs_refresh[0]),
                frames=frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--output", type=Path, default=CRATE / "tests/fixtures/self_contact.json")
    parser.add_argument("--timings", action="store_true", help="measure warm CUDA time to 1 mN without writing a fixture")
    args = parser.parse_args()
    with torch.inference_mode():
        data = export(args.checkout.resolve(), args.timings)
    if data is not None:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
