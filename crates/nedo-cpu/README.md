# nedo-cpu

Simulate a triangle cloth with gravity, fixed pins, stationary obstacles and self-contact on a CPU using the
pretrained Neural Deformable Optimizer. The crate also exposes one FP32 network
iteration for callers that supply their own gradients and constraints.

The pretrained weights ship with this crate. Rust inference requires no Python,
CUDA, external model download or system BLAS. From the workspace root:

```bash
cargo test --locked -p nedo-cpu
cargo bench --locked -p nedo-cpu --bench gnn
```

`LearnedOptimizer::pretrained()` loads the original 384-channel feed-forward
layer. Use `nedo_cpu::NedoModel::Compact.load()?` to run the 192-channel
variant through the same prediction and cloth stepping APIs. A workspace
allocates its intermediate buffer on first use and retains capacity for the
widest model it has evaluated.

## Simulate a cloth with one fixed edge

```bash
cargo run --locked --release -p nedo-cpu --example fixed_edge
cargo test --locked -p nedo-cpu --test contact_free -- --nocapture
```

The example prints the time, free corner height and final residual for each
step. Build a `ClothModel` from rest positions in metres, triangle indices and
a `ClothMaterial`. Every vertex must belong to a triangle, each edge to at most
two. Give `Cloth::new` initial positions, velocities and a fixed pin
mask. The default step uses 1/300 s, gravity along negative Y and 30 optimizer
iterations. Position and velocity are committed together with the accepted
iteration history. The reported residual is the RMS magnitude of the final
position gradient over free vertices, in newtons.

The incremental potential contains inertia, gravity, membrane shear and area
change, and signed-dihedral bending toward a flat hinge. The inertial predictor
supports exponential velocity damping. Use `Cloth::step` for free motion.
Existing callers can also construct the solver with the `ContactFreeCloth` alias.

## Land and slide on fixed obstacles

```bash
cargo run --release --locked -p nedo-cpu --example fixed_contact
cargo test --locked -p nedo-cpu --lib contact::tests -- --nocapture
```

The example runs the same falling sheet over a floor with friction coefficients
0 and 0.6, then over a sphere. It prints horizontal travel, active contact
pairs, energy, friction work and the final free-vertex residual for each step.

Pass a slice of `FixedObstacle::Floor { height }` and/or
`FixedObstacle::Sphere { center, radius }` to `Cloth::step_with_contacts`
along with `BodyContactSettings`. Each vertex contributes independently to
each obstacle. The floor extends below its horizontal top surface. The sphere
uses the outward radial normal (+Y at the exact center). Closest points and
normals are sampled at the beginning of each physical step and held for its
optimizer iterations.

Within the activation band, normal load grows quadratically with compression.
The default band is 2 mm. Tangential displacement is measured from the previous
physical position. The smoothed friction gradient reaches the Coulomb limit at
a slip distance of `friction_eps * dt`. As in NeDO, it uses the current normal
load and differentiates the tangential slip with that load held fixed.
`report.contact` contains normal penalty energy, friction work and the number
of loaded pairs. `report.cloth.residual_rms` includes the contact contributions.
A failed step leaves the accepted physical state and optimizer history intact.

These fixed-obstacle penalties use discrete vertex samples. Fast motion can
penetrate a fixed surface between samples.

### CUDA comparison

The fixture contains 18-step runs of a 3 × 3 sheet at 300 Hz. The official
solver queries the top of a closed box and an 81,920-triangle icosphere on
CUDA. Rust uses an infinite floor and an analytic sphere. Independent tests
evaluate the CUDA contact force law on analytic tangent planes at identical
candidate and previous positions, including both friction smoothing branches.
At all 72 recorded trajectory states the Rust and CUDA contact terms are also
evaluated using the same previous and candidate positions on analytic
obstacles. This isolates the force law from trajectory drift and tessellation.

The frictional landing is sensitive to iteration budget at impact. On the
reference floor at 30 iterations the peak free-vertex residual was 6.48 mN.
The fixture includes the same landing at 90 iterations for a tighter trajectory
comparison. The independent floor runs allow up to half the 2 mm contact
band in vertex position difference at 30 iterations and 0.05 mm at 90
iterations. Tests also bound velocity, residual and contact work, check the
frame of contact activation, and require frictionless horizontal travel
within 5% of initial speed times elapsed time. The shared-state force check
uses a 5 µN per-vertex limit at both iteration budgets. These bounds describe
this example.

The exporter uses the same pinned upstream checkout and GPU environment as the
contact-free exporter, including trimesh to build the obstacle meshes.

```bash
python crates/nedo-cpu/tools/export_fixed_contact.py /tmp/nedo-upstream
```

[Upstream contact law](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/energy/contact.py)
· [Body contact and friction gradients](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/energy/kernels.py)


## Fold a cloth with self-contact

```bash
cargo run --release --locked -p nedo-cpu --example folded_strip
cargo test --locked -p nedo-cpu --lib self_contact::tests -- --nocapture
```

The example starts with one connected, folded 21-vertex strip above its pinned lower layer.
The free end starts 3.7 mm above the lower layer and moves down at 1.8 m/s.
A 1/300 s predictor would move it 6 mm in one step. The program prints the
lowest free-end vertex height, active contact counts, friction work and DAT
activity for the same five steps with and without truncation. It also counts
intersecting triangle pairs without shared vertices at each saved state and
upper vertices that cross the pinned layer between successive states.
Maximum layer penetration measures the deepest point below that layer over
the overlapping triangle footprints. The example separately times the first
physical step to a free-vertex RMS residual of 1 mN, using the first iteration
count to meet the target and the median of 15 warm solves. Wall time excludes
mesh construction and geometry diagnostics.

Use `Cloth::step_with_self_contact` with a `SelfContactSettings` value. It also
accepts the fixed-obstacle slice and body law used by `step_with_contacts`.
Each snapshot queries vertex–triangle and unordered edge–edge pairs using a
coordinate sweep, bounding boxes and closest-feature distances. The two-ring
topology filter excludes pairs that share a vertex or have endpoints joined
by a mesh edge. At each iterate the closest points supply barycentric weights
for distributing the normal penalty and smoothed tangential friction to all
four vertices. `report.self_contact` gives the final active counts and energy
terms. `report.cloth.residual_rms` includes self-contact and fixed obstacles.

Divide and Truncate (DAT) projects both the inertial predictor and every
learned update. It certifies a separating plane at the current iterate, clips
each vertex against all relevant planes, and limits travel from the snapshot
to `dat_gamma * query_radius / 2`. Reaching this budget triggers a new pair
search. The optimizer history records the accepted displacement. By default
`dat_gamma` is `Some(0.85)` and the query radius is 20 mm.
`dat_gamma: None` selects the discrete penalty with a single pair search at
the inertial target. For sub-3.16 mm edges DAT also checks the geometric
segment when the force law treats that edge as a point. The solver assumes
initially separated, topologically eligible features. Intersections present
at initialization require separate mesh repair.

The CUDA fixture was generated using upstream's detector, DAT, contact energy
kernels and eager FP32 network. Tests compare the candidate sets, normal and
friction contributions, the projected positions for each pair type, snapshot
refresh, and five independently advanced physical steps. The counterexample
also checks that a free vertex crosses a pinned triangle with DAT disabled.
The exporter uses the GPU environment documented below.

```bash
python crates/nedo-cpu/tools/export_self_contact.py /tmp/nedo-upstream
python crates/nedo-cpu/tools/export_self_contact.py /tmp/nedo-upstream --timings
```

[Upstream DAT](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/collision/dat.py)
· [Separating planes](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/collision/separators.py)

## Predict a displacement

```rust
use nedo_cpu::{History, LearnedOptimizer, MeshGraph, Workspace};

fn main() -> Result<(), nedo_cpu::Error> {
    let graph = MeshGraph::from_edges(3, &[[0, 1], [1, 2], [2, 0]])?;
    let network = LearnedOptimizer::pretrained()?;
    let mut workspace = Workspace::new(&graph);
    let mut history = History::initial(3);
    let gradient = [[0.0; 3], [0.0, -0.1, 0.0], [0.0, -0.2, 0.0]];
    let pinned = [true, false, false];
    let proposal = network.predict(&graph, &gradient, &pinned, &history, &mut workspace)?;

    // An example with one fixed vertex and free motion at the others.
    history.last_update.copy_from_slice(proposal.update);
    history.last_update[0] = [0.0; 3];
    history.last_gradient.copy_from_slice(proposal.masked_gradient);
    history.log_scale = proposal.log_scale;
    Ok(())
}
```

Pass each undirected mesh edge once. The graph adds both directions and a self
loop at each vertex. Reuse the graph, weights and workspace across iterations.
The initial step scale is 0.0001 on each axis. When a solver limits an update,
store the displacement it actually accepted in `history.last_update`.

The benchmark times both models on synthetic triangular grids of
256, 1,024 and 3,000 vertices with a fixed top edge. Each result is the median
of 31 single-threaded predictions after 10 warmups. Mesh preparation, weight
loading and workspace creation happen before timing.

## Reference weights and fixtures

The Rust implementation adapts the published PyTorch network by Jingyu Zhou,
Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen. The converter reads
the official checkpoint, preserves its 113,574 FP32 parameters and exports
safetensors. The Rust tests use expected displacements, masked gradients and
per-axis log scales computed by the original CPU PyTorch forward pass.
[Upstream network](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/nn/network.py)
· [Checkpoint](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/checkpoints/2026-12-05.pt)
· [Apache License 2.0](LICENSE-APACHE)

| Artifact | SHA-256 |
| --- | --- |
| Upstream `2026-12-05.pt` | `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f` |
| Converted `nedo-f32.safetensors` | `59ba492be4e029bc1649cf35dd5523b9b33536f7535bc5347cce84aab13d0ad9` |
| Compact `nedo-f32-compact.safetensors` | `b7ecef853b699e563dc2ea5656637b30c0f550b9f195659e6425bcf5b4e69f1e` |

The compact checkpoint has 76,518 FP32 parameters. Pivoted QR selected 192
feed-forward channels from activations captured on the `friction_high` towel
fold. A regularized least-squares fit on 12,500 rows recalibrated the output
projection and bias. On 4,992 held-out rows from that trajectory, the relative
RMS error of the feed-forward branch output was 4.65%. All weights outside
the feed-forward branch come directly from the original checkpoint.

To regenerate the full weights and both forward fixtures, use a Python environment
with PyTorch 2.9.0, safetensors 0.6.2 and NumPy:

```bash
git clone https://github.com/zhojyu/nedo.git /tmp/nedo-upstream
git -C /tmp/nedo-upstream checkout ef77a7c9738d705e24c7d5644e4ef968ea6f485a
python crates/nedo-cpu/tools/export_reference.py /tmp/nedo-upstream
cargo test --locked -p nedo-cpu --test reference -- --nocapture
```

## Contact-free reference trajectory

The physical reference runs the upstream model builder, Warp CUDA energy and
gradient kernels, and the iterative solver with the eager FP32 PyTorch network.
It uses a 4 × 3 sheet, three fixed vertices, nonzero starting velocities,
damping of 1.5/s and 12 physical steps of 1/300 s. Separate runs use 5 and 30
iterations per step. The Rust checks compare every position, velocity, energy
component and free-vertex residual. Another check evaluates energy and gradients
at all 24 saved CUDA positions and inertial targets to isolate residual error
from drift between independently advanced trajectories. At five iterations the
reference itself retains a peak residual of 5.93 mN (rounded up). Across CPU
architectures, the independently advanced five-iteration trajectory can differ
by several millinewtons. A deformed static probe checks the full
gradient, and independent central differences isolate each energy contribution.

The fixture is included for CPU-only tests. To regenerate it, use the checkout
above, an NVIDIA GPU with CUDA 12, PyTorch, Warp 1.18.0 with CUDA 12 support,
Triton, SciPy, trimesh and PyYAML. The exporter records the Torch and Warp
versions alongside the reference data.

```bash
python crates/nedo-cpu/tools/export_cloth_reference.py /tmp/nedo-upstream
```

[Upstream energy kernels](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/energy/kernels.py)
· [Upstream solver](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/solver/solver.py)
