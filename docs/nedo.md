# NeDO in a Rapier cloth world

Enable the workspace feature `nedo` together with either `f32` or `f64`.
It selects the pretrained CPU optimizer for individual triangle cloths. A
world can contain XPBD, NeDO and, with `implicit` enabled, implicit cloths.
The NeDO network, history and physical solve use FP32 in either host precision.
The workspace contains the Apache-2.0 `nedo-cpu` crate and its pretrained weights.

```rust,ignore
use rapier_cloth::{Cloth, ClothMaterial, GridBuilder, NedoSettings};

let mesh = GridBuilder::new(16, 16).size(0.5, 0.5).build()?;
let cloth = Cloth::new_nedo(mesh, ClothMaterial::default(), NedoSettings::default())?;
let handle = world.add_cloth(cloth);
world.step_substep(h, &scene)?;
let positions = world.cloth(handle)?.positions();
```

Import `rapier_cloth::NedoModel` and set
`NedoSettings { model: NedoModel::Compact, ..Default::default() }` to
use the 192-channel feed-forward layer on an individual cloth. The default
`NedoModel::Full` uses 384 channels. Both checkpoints use a 96-channel
graph state. The compact weights were calibrated on a 32 × 32 towel fold
and can yield different trajectories.

`ClothMaterial` supplies density, damping, rigid friction and particle radius.
`NedoSettings` specifies membrane and hinge coefficients, iteration count,
rigid-contact stiffness and cloth self-contact. Coefficients from the three
solvers have different physical meanings. `set_nedo_solver(Some(settings))`
rebuilds the model from the mesh rest geometry, retains the current positions
and velocities, and starts fresh optimizer history. `set_nedo_solver(None)` selects XPBD. Teleports reset history. World
checkpoints retain the selected backend and accepted optimizer history.

The adapter passes world gravity, particle forces and moving particle targets
into the solve. Hard grasps prescribe the end position and carry the particle's
velocity through release. Compliant particle attachments contribute a spring
gradient. Rapier supplies particle contact planes, combined friction and the
displacement of each contacted material point from the previous rigid pose.
The existing query filters, collider exclusions and motion budgets apply.
Self-contact and Divide and Truncate are configured through
`NedoSettings::self_contact`. Rigid contacts use a discrete penalty and can
penetrate under load. The current backend supports triangle meshes and
particle attachments. Stitches, barycentric attachments and the core
whole-triangle rigid CCD mode require a different backend.

Each accepted `StepReport::nedo` reports the free-vertex RMS residual, loaded
rigid and self-contact pairs, energy, friction work and DAT activity. A failed
cloth query or solve leaves the world's previously committed cloths intact.

## Operate the towel in the live viewer

From the workspace root, install the viewer dependencies and launch the CPU server and viewer.

```sh
npm --prefix demos/viewer ci
npm --prefix demos/viewer run live:nedo
```

Open [the paused NeDO Compact scene](http://127.0.0.1:5173/live.html?scene=nedo_towel&paused=1).
Select **Left**, press **Y +** to queue a 5 mm lift, then press **Step frame**.
The cloth and gripper move when the server returns the accepted step. Press
**Release left gripper** and **Step frame** to see the cloth respond while
the right hand keeps its grasp. **Reset** restores the selected script and
both grasps. **Resume** advances the current task continuously.

The scene uses the 32 × 32 towel and the width-192 FP32 checkpoint in an f64
Rapier world. Each frame advances 0.1 s in eight 0.0125 s substeps with 24
optimizer iterations per substep. The viewer shows the measured physics and
response times and the RMS residual from the final substep. The camera can
orbit during the solve. For another port, use `CLOTH_VIEWER_PORT` and
`CLOTH_SERVER_PORT`.

## Compare the two-gripper towel fold

From a source checkout, run the comparison with a new output directory.

```sh
python3 scripts/compare-nedo-towel.py /tmp/towel-comparison
```

The headless demo replays the retained 32 × 32 towel, both Rapier gripper
poses, the same 53 grasped vertices and the release at 4 s. All solvers receive
80 command frames over 8 s. A subdivided frame interpolates rigid translations
and rotations between the same command endpoints. The runner checks the
initial mesh, achieved gripper poses and held vertex IDs across solvers.
It writes the per-solver trajectories and `comparison.json`, including
accepted frame counts, fold error, maximum edge extension, floor penetration,
settling and simulation wall time. Physical time includes Rapier, cloth and
task checkpointing. Serialization and the final quality checks are excluded.

The established fold checks require planar RMS error at most 30 mm and peak
edge extension at most 3%. During the final half-second both grippers must be
released, RMS speed must stay below 1 mm/s, peak speed below 5 mm/s, and
drift from the start of the window below 1 mm. A trajectory that reaches the
last command records its measured results even if it misses a quality check.

To run the compact CPU model with eight substeps per command frame:

```sh
cargo run --release --locked --no-default-features --features f64,implicit,nedo \
  --example robot_towel_implicit -- --solver nedo --nedo-model compact --substeps 8 --output /tmp/nedo-compact.jsonl
```
